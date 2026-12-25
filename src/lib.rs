pub mod attention;
pub mod bench;
pub mod compare;
pub mod gguf;
pub mod model;
pub mod ops;
pub mod os;
pub mod sampling;
pub mod session;
pub mod threads;
pub mod tokenizer;

/// Deterministic inputs for the unit tests. The crate has no dev-dependencies,
/// and the oracles in ops/, attention/ and model/ have expectations recorded
/// against these exact values, so the generator has to stay bit-stable.
#[cfg(test)]
pub(crate) mod testutil {
    /// Numerical Recipes' LCG, mapped onto roughly [-1, 1).
    pub(crate) fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }
}
