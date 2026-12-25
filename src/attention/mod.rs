//! Grouped-query attention over a K/V context the caller owns.

mod cache;
mod gqa;

pub use cache::KvCache;
pub use gqa::{attend, Scores};

/// Head geometry, read once at load time and copied into every call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heads {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl Heads {
    /// How many query heads share one KV head. Llama-160M has 12 of each and
    /// so runs plain multi-head; TinyLlama is 32 over 4, a group of 8.
    pub fn group(&self) -> usize {
        assert_eq!(
            self.n_heads % self.n_kv_heads,
            0,
            "{} query heads do not divide into {} KV heads",
            self.n_heads,
            self.n_kv_heads
        );
        self.n_heads / self.n_kv_heads
    }

    pub fn dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}
