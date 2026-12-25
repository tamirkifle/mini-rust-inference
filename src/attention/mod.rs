//! Grouped-query attention over a K/V context the caller owns.

mod cache;
mod gqa;

pub use cache::KvCache;
pub use gqa::attend;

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

/// K or V rows as the projections write them, `[n, n_kv_heads * head_dim]`, in
/// the order and the precision `attend` reads them.
#[cfg(test)]
fn by_head(rows: &[f32], h: Heads) -> Vec<u16> {
    let mut out = Vec::with_capacity(rows.len());
    for head in 0..h.n_kv_heads {
        for row in rows.chunks_exact(h.kv_dim()) {
            let part = &row[head * h.head_dim..][..h.head_dim];
            out.extend(part.iter().map(|&x| crate::gguf::f32_to_f16(x)));
        }
    }
    out
}
