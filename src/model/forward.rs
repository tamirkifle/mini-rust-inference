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

/// A bound model and the state of one sequence. Prefill and decode are the
/// same call: `forward` takes the tokens and the absolute position of the
/// first, so a one-token call is a decode step and nothing branches on it.
pub struct Model<'a> {
    weights: Weights<'a>,
    rope: RopeTable,
    cache: KvCache,
    buf: Buffers,
}

impl<'a> Model<'a> {
    pub fn load(
        meta: &Metadata,
        table: &TensorTable,
        map: &'a [u8],
        max_seq: usize,
    ) -> Result<Self> {
        Ok(Self::new(Weights::bind(meta, table, map)?, max_seq))
    }

    /// `max_seq` is clamped to the file's own context length. Both the rope
    /// table and the KV cache are allocated for it here, once.
    pub fn new(weights: Weights<'a>, max_seq: usize) -> Self {
        let c = &weights.config;
        let max_seq = max_seq.clamp(1, c.context);
        let rope = RopeTable::new(max_seq, c.heads.head_dim, c.rope_base);
        let cache = KvCache::new(c.n_layers, max_seq, c.heads);
        Self {
            weights,
            rope,
            cache,
            buf: Buffers::default(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.weights.config
    }

    pub fn max_seq(&self) -> usize {
        self.cache.max_seq()
    }
}
