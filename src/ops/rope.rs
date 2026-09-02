//! Rotary position embeddings, table-driven.

/// Every angle the session can reach, built once. 2048 positions of a 64-dim
/// head is 512 KB, against two transcendental calls per element per token.
pub struct RopeTable {
    cos: Vec<f32>,
    sin: Vec<f32>,
    head_dim: usize,
}

impl RopeTable {
    /// `freq_base` is the file's `llama.rope.freq_base`, 10000 in all three
    /// models here. The angles are f64 because the fastest one reaches 2000
    /// radians by the end of a 2048-token context, and an f32 product there has
    /// already dropped four digits before `cos` sees it.
    pub fn new(max_pos: usize, head_dim: usize, freq_base: f32) -> Self {
        assert!(head_dim >= 2 && head_dim % 2 == 0, "head_dim must be even");
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for pos in 0..max_pos {
            for i in 0..half {
                let theta = pos as f64 * (freq_base as f64).powf(-2.0 * i as f64 / head_dim as f64);
                cos.push(theta.cos() as f32);
                sin.push(theta.sin() as f32);
            }
        }
        Self { cos, sin, head_dim }
    }

    pub fn max_pos(&self) -> usize {
        self.cos.len() / (self.head_dim / 2)
    }

    /// Rotate every head in `x` to `pos`, in place. `x` is one token's Q or K,
    /// `n_heads * head_dim` contiguous floats; the caller loops over tokens.
    pub fn apply(&self, x: &mut [f32], pos: usize) {
        assert_eq!(x.len() % self.head_dim, 0, "x must be whole heads");
        assert!(pos < self.max_pos(), "position {pos} outside the table");
        let half = self.head_dim / 2;
        let row = pos * half;
        for head in x.chunks_exact_mut(self.head_dim) {
            // Interleaved pairing: 2i rotates against 2i+1, not against
            // i + head_dim/2. LLM_ARCH_LLAMA selects GGML_ROPE_TYPE_NORM, and
            // convert_hf_to_gguf permutes wq/wk on the way in to suit it.
            // Half-split pairing on these weights reads as fluent garbage.
            for i in 0..half {
                let (c, s) = (self.cos[row + i], self.sin[row + i]);
                let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two heads of four, so the golden case also catches a head-stride slip.
    const X: [f32; 8] = [0.5, -1.25, 3.0, 0.75, -2.0, 0.25, 1.5, -0.5];

    /// The inverse rotation, spelled out rather than taken from `apply` with a
    /// flipped sine. Sharing the loop would let a wrong table row or a wrong
    /// pairing cancel itself out across the two directions.
    fn unrotate(table: &RopeTable, x: &mut [f32], pos: usize) {
        let half = table.head_dim / 2;
        for head in x.chunks_exact_mut(table.head_dim) {
            for i in 0..half {
                let (c, s) = (table.cos[pos * half + i], table.sin[pos * half + i]);
                let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = x0 * c + x1 * s;
                head[2 * i + 1] = x1 * c - x0 * s;
            }
        }
    }

    fn close(got: &[f32], want: &[f32]) {
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-6, "element {i}: got {g}, want {w}");
        }
    }

    #[test]
    fn matches_values_computed_in_python_from_the_formula() {
        let table = RopeTable::new(8, 4, 10000.0);
        let mut x = X;
        table.apply(&mut x, 1);
        close(
            &x,
            &[
                1.321_989_9,
                -0.254_642_4,
                2.992_35,
                0.779_962,
                -1.290_972_4,
                -1.547_866_4,
                1.504_924_9,
                -0.484_975_25,
            ],
        );

        let mut x = X;
        table.apply(&mut x, 7);
        close(
            &x,
            &[
                1.198_184_4,
                -0.613_884_5,
                2.940_195_9,
                0.957_991_8,
                -1.672_051_2,
                -1.125_497_6,
                1.531_297_9,
                -0.393_861_23,
            ],
        );
    }

    #[test]
    fn position_zero_leaves_every_element_alone() {
        let table = RopeTable::new(4, 6, 10000.0);
        let x0: Vec<f32> = (0..12).map(|i| i as f32 * 0.37 - 2.0).collect();
        let mut x = x0.clone();
        table.apply(&mut x, 0);
        assert_eq!(x, x0);
    }

    #[test]
    fn rotating_by_p_then_by_minus_p_returns_the_input() {
        let table = RopeTable::new(600, 64, 10000.0);
        let x0: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 19) as f32 / 7.0 - 1.3)
            .collect();
        for pos in [1, 37, 599] {
            let mut x = x0.clone();
            table.apply(&mut x, pos);
            assert!(x != x0, "position {pos} did nothing");
            unrotate(&table, &mut x, pos);
            close(&x, &x0);
        }
    }

    #[test]
    fn element_zero_pairs_with_one_not_with_head_dim_over_two() {
        let table = RopeTable::new(4, 8, 10000.0);
        let mut x = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        table.apply(&mut x, 3);
        // theta_0 = 1, so element 0 lands on cos(3) and its partner on sin(3).
        close(&x[..2], &[-0.989_992_5, 0.141_120_01]);
        // Under half-split pairing element 4 would hold sin(3) instead.
        assert_eq!(x[4], 0.0);
        // Last pair rides theta_3 = 1e-3, the slowest frequency in the head.
        close(&x[6..], &[-0.002_999_995_5, 0.999_995_5]);
    }
}
