//! Greedy, temperature, top-k and top-p, over one logits row.

/// xorshift64, seeded through one round of SplitMix64.
///
/// The scramble is not decoration. xorshift64's first output inherits the
/// seed's bit entropy, and `--seed 1` has almost none: fed in raw, the first
/// draw comes out near 1e-10, which makes the cumulative walk in `pick` return
/// the lowest-index token with any mass at all. On TinyLlama that token was
/// EOS, so `--seed 1` generated nothing.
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
