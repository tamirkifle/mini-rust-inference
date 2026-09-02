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

#[cfg(test)]
mod tests {
    use super::*;

    /// A logits row with one clear peak, one runner-up and a long thin tail.
    fn row() -> Vec<f32> {
        let mut v: Vec<f32> = (0..32).map(|i| -4.0 + (i as f32) * 0.05).collect();
        v[17] = 6.0;
        v[3] = 5.0;
        v
    }

    #[test]
    fn rng_matches_an_independent_xorshift() {
        // The four words a Python transcript of SplitMix64 + xorshift64 gives
        // for seed 42. Written from the algorithm, not from this crate.
        let want = [
            0xFB4D_394F_8EAD_BD08,
            0x5ECA_1BF6_459A_A472,
            0x6848_8C8E_0042_CDBA,
            0x8514_5493_9804_66A1,
        ];
        let mut rng = Rng::new(42);
        for (step, &w) in want.iter().enumerate() {
            assert_eq!(rng.next_u64(), w, "word {step}");
        }
    }

    #[test]
    fn small_seeds_do_not_draw_near_zero_first() {
        // Pins the bug the SplitMix64 round exists for: an unscrambled seed
        // under ~64 gave a first draw below 1e-9, which is not a sample.
        let mut sum = 0.0;
        for seed in 0..64 {
            let r = Rng::new(seed).next_f32();
            assert!((0.0..1.0).contains(&r), "seed {seed} drew {r}");
            assert!(r > 1e-4, "seed {seed} drew {r}, which collapses to token 0");
            sum += r as f64;
        }
        let mean = sum / 64.0;
        assert!(
            (0.4..0.6).contains(&mean),
            "mean first draw {mean}, want ~0.5"
        );
    }

    #[test]
    fn temperature_zero_is_greedy_and_ties_go_left() {
        let mut s = Sampler::greedy();
        assert_eq!(s.pick(&row()), 17);
        assert_eq!(s.pick(&[1.0, 3.0, 3.0, 0.0]), 1);
    }

    #[test]
    fn one_seed_gives_one_sequence() {
        let logits = row();
        let draw = |seed| {
            let mut s = Sampler::new(1.0, 0, 1.0, seed);
            (0..20).map(|_| s.pick(&logits)).collect::<Vec<u32>>()
        };
        assert_eq!(draw(1234), draw(1234));
        assert_ne!(draw(1234), draw(5678));
    }

    #[test]
    fn top_k_of_one_is_greedy_at_any_temperature() {
        let logits = row();
        for temp in [0.1, 1.0, 5.0, 100.0] {
            let mut s = Sampler::new(temp, 1, 1.0, 9);
            for _ in 0..20 {
                assert_eq!(s.pick(&logits), 17, "temperature {temp}");
            }
        }
    }

    #[test]
    fn two_way_split_lands_near_the_softmax_ratio() {
        // softmax([1, 0]) is [0.7311, 0.2689]. Over 10k draws the standard
        // error on the leading share is sqrt(p(1-p)/n) = 0.0044, so 0.015 is
        // 3.4 sigma: a real bias shows up, sampling noise does not.
        let mut s = Sampler::new(1.0, 0, 1.0, 20_260_902);
        let mut lead = 0;
        for _ in 0..10_000 {
            lead += u32::from(s.pick(&[1.0, 0.0]) == 0);
        }
        let share = f64::from(lead) / 10_000.0;
        assert!((share - 0.7311).abs() < 0.015, "leading share {share}");
    }

    #[test]
    fn top_p_drops_the_tail_and_renormalizes() {
        // softmax([1, 0, -1]) is [0.6652, 0.2447, 0.0900]. p=0.9 keeps the
        // first two (0.9099 >= 0.9) and their renormalized split is the same
        // 0.7311/0.2689 as above.
        let mut s = Sampler::new(1.0, 0, 0.9, 4);
        let mut counts = [0u32; 3];
        for _ in 0..4000 {
            counts[s.pick(&[1.0, 0.0, -1.0]) as usize] += 1;
        }
        assert_eq!(counts[2], 0, "tail token drawn {} times", counts[2]);
        let share = f64::from(counts[0]) / 4000.0;
        assert!((share - 0.7311).abs() < 0.03, "leading share {share}");
    }
}
