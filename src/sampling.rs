//! Greedy, temperature, top-k and top-p, over one logits row.

/// xorshift64, seeded through one round of SplitMix64.
///
/// A small seed carries almost no bit entropy, and raw xorshift64 hands that
/// straight through: seed 1 draws 1e-10 first, which the walk in `pick` turns
/// into the lowest-index token with any mass. On TinyLlama that is EOS.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Zero is xorshift's fixed point and SplitMix64 does map something onto
        // it, so this branch is reachable for exactly one seed.
        Self {
            state: if z == 0 { 0xDEAD_BEEF_CAFE_1337 } else { z },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Uniform in `[0, 1)`. Taking 24 bits keeps the result exact in f32; the
    /// usual 53-bit form rounds `(2^53-1)/2^53` up to 1.0, and a draw of 1.0
    /// walks off the end of the distribution.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 16_777_216.0
    }
}

pub struct Sampler {
    /// 0.0 is greedy; the rest of the config is then unread.
    pub temperature: f32,
    /// 0 disables the truncation, as in llama.cpp.
    pub top_k: usize,
    pub top_p: f32,
    rng: Rng,
}

impl Sampler {
    pub fn greedy() -> Self {
        Self::new(0.0, 0, 1.0, 0)
    }

    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            rng: Rng::new(seed),
        }
    }

    /// Temperature scales, then top-k truncates, then top-p truncates the tail
    /// that is left, then the draw happens. Swapping the two truncations gives
    /// a different token and both orders look plausible; this is llama.cpp's.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        assert!(!logits.is_empty(), "no logits to sample from");
        if self.temperature <= 0.0 {
            return argmax(logits);
        }

        // Stable, so equal logits keep vocab order and top_k=1 ties like greedy.
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        if self.top_k > 0 {
            order.truncate(self.top_k);
        }

        let inv = 1.0 / self.temperature;
        let mut probs: Vec<f32> = order.iter().map(|&i| logits[i as usize] * inv).collect();
        crate::ops::softmax(&mut probs);

        if self.top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = probs.len();
            for (rank, &p) in probs.iter().enumerate() {
                cum += p;
                if cum >= self.top_p {
                    keep = rank + 1;
                    break;
                }
            }
            probs.truncate(keep);
        }

        // The kept head sums to `mass`, not 1. Scaling the draw renormalizes
        // without touching the probabilities.
        let mass: f32 = probs.iter().sum();
        let target = self.rng.next_f32() * mass;
        let mut cum = 0.0;
        for (rank, &p) in probs.iter().enumerate() {
            cum += p;
            if target < cum {
                return order[rank];
            }
        }
        order[probs.len() - 1]
    }
}

/// First index wins a tie, which is what llama.cpp's greedy sampler does.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
