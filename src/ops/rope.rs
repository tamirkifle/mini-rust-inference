//! Rotary position embeddings, table-driven.

/// Angles for every position the session can reach, built once. A 2048-context
/// 64-dim head is 64K floats of table against two transcendental calls per
/// element per token if it were recomputed inline.
pub struct RopeTable {
    cos: Vec<f32>,
    sin: Vec<f32>,
    head_dim: usize,
}

impl RopeTable {
    /// `freq_base` is the file's `llama.rope.freq_base`, 10000 in all three
    /// models here. Angles are accumulated in f64: at position 2000 the
    /// lowest-frequency angle is 2000 radians, where an f32 product has already
    /// lost the last four digits before `cos` sees it.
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

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn max_pos(&self) -> usize {
        self.cos.len() / (self.head_dim / 2)
    }

    /// Rotate every head in `x` to `pos`, in place. `x` is one token's Q or K,
    /// `n_heads * head_dim` contiguous floats; the caller loops over tokens.
    pub fn apply(&self, x: &mut [f32], pos: usize) {
        self.rotate(x, pos, 1.0);
    }

    fn rotate(&self, x: &mut [f32], pos: usize, sin_sign: f32) {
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
                let (c, s) = (self.cos[row + i], sin_sign * self.sin[row + i]);
                let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}
