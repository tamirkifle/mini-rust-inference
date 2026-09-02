//! Grouped-query attention over a K/V context the caller owns.

mod gqa;

pub use gqa::attend;

/// Head geometry for one model. Fixed at load time and copied into every call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heads {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl Heads {
    /// How many query heads share one KV head. Llama-160M has 12 of each, so
    /// the group is 1 and this is plain multi-head; TinyLlama runs 32 query
    /// heads over 4 KV heads, group 8.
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

    /// Width of one Q row, and of the attention output.
    pub fn dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Width of one K or V row in the cache.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}
