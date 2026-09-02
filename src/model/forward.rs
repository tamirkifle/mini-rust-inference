use crate::attention::KvCache;
use crate::gguf::{Metadata, Result, TensorTable};
use crate::model::{Config, Layer, Weights};
use crate::ops::{rmsnorm, swiglu, RopeTable};

/// Scratch for one `forward`, sized by how many tokens it was given and kept
/// across calls so decode allocates nothing. One token of TinyLlama is 116 KB
/// of this; a 512-token prompt grows the same buffers once and keeps them.
#[derive(Default)]
struct Buffers {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    delta: Vec<f32>,
    logits: Vec<f32>,
}

impl Buffers {
    fn fit(&mut self, n: usize, c: &Config) {
        let (q_dim, kv_dim) = (c.heads.dim(), c.heads.kv_dim());
        for (buf, len) in [
            (&mut self.x, n * c.embed),
            (&mut self.norm, n * c.embed),
            (&mut self.delta, n * c.embed),
            (&mut self.q, n * q_dim),
            (&mut self.attn, n * q_dim),
            (&mut self.k, n * kv_dim),
            (&mut self.v, n * kv_dim),
            (&mut self.gate, n * c.ffn),
            (&mut self.up, n * c.ffn),
            (&mut self.logits, c.vocab),
        ] {
            buf.resize(len, 0.0);
        }
    }
}
