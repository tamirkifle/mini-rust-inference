use crate::attention::Heads;

/// Append-only K and V rows for every layer, preallocated for the whole run.
pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    heads: Heads,
    n_layers: usize,
    max_seq: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize, heads: Heads) -> Self {
        // layers * max_seq * n_kv_heads * head_dim floats, and again for V.
        // TinyLlama at 2048 context is 22 * 2048 * 4 * 64 * 4 B * 2 = 92 MiB.
        // It is allocated once because a Vec that grew mid-generation would
        // copy all of that, on some token nobody can predict.
        let floats = n_layers * max_seq * heads.kv_dim();
        Self {
            k: vec![0.0; floats],
            v: vec![0.0; floats],
            heads,
            n_layers,
            max_seq,
        }
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn heads(&self) -> Heads {
        self.heads
    }
}
