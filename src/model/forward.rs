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

    /// Logits for the last of `tokens`, which occupy positions `pos ..`. Only
    /// that row is unembedded: the vocab projection is the widest matmul in
    /// the pass and sampling reads one row of it.
    ///
    /// Calling again with a lower `pos` rewinds, no bookkeeping needed — a
    /// query only ever reads cache rows at or before its own position, so
    /// the stale tail beyond `pos + tokens.len()` is unreachable.
    pub fn forward(&mut self, tokens: &[u32], pos: usize) -> &[f32] {
        let Self {
            weights,
            rope,
            cache,
            buf,
        } = self;
        let c = &weights.config;
        let n = tokens.len();
        assert!(n > 0, "forward needs at least one token");
        assert!(
            pos + n <= cache.max_seq(),
            "positions {pos}..{} exceed the {}-token context",
            pos + n,
            cache.max_seq()
        );
        buf.fit(n, c);
        for (t, &id) in tokens.iter().enumerate() {
            assert!((id as usize) < c.vocab, "token {id} is outside the vocab");
            let row = &mut buf.x[t * c.embed..][..c.embed];
            weights.token_embd.row_into(id as usize, row);
        }
        for (layer, w) in weights.layers.iter().enumerate() {
            block(w, layer, pos, c, rope, cache, buf);
        }
        let last = &buf.x[(n - 1) * c.embed..];
        rmsnorm(&mut buf.norm[..c.embed], last, &weights.out_norm, c.rms_eps);
        weights
            .lm_head()
            .forward(&buf.norm[..c.embed], &mut buf.logits, 1);
        &buf.logits
    }
}

/// One layer, in place on `b.x`. Both sublayers add onto the residual stream
/// instead of replacing it, and both norm the stream into `b.norm` and leave
/// `b.x` alone — a norm written back over `b.x` is the classic silent bug here.
fn block(
    w: &Layer,
    layer: usize,
    pos: usize,
    c: &Config,
    rope: &RopeTable,
    cache: &mut KvCache,
    b: &mut Buffers,
) {
    let n = b.x.len() / c.embed;
    norm_rows(&mut b.norm, &b.x, &w.attn_norm, c.rms_eps);
    w.wq.forward(&b.norm, &mut b.q, n);
    w.wk.forward(&b.norm, &mut b.k, n);
    w.wv.forward(&b.norm, &mut b.v, n);
    // Q and K rotate; V does not. Row t of this call is absolute position
    // pos + t, which is the whole of what separates prefill from decode.
    for (t, row) in b.q.chunks_exact_mut(c.heads.dim()).enumerate() {
        rope.apply(row, pos + t);
    }
    for (t, row) in b.k.chunks_exact_mut(c.heads.kv_dim()).enumerate() {
        rope.apply(row, pos + t);
    }
    cache.attend(layer, pos, &mut b.attn, &b.q, &b.k, &b.v);
    w.wo.forward(&b.attn, &mut b.delta, n);
    add(&mut b.x, &b.delta);

    norm_rows(&mut b.norm, &b.x, &w.ffn_norm, c.rms_eps);
    w.gate.forward(&b.norm, &mut b.gate, n);
    w.up.forward(&b.norm, &mut b.up, n);
    swiglu(&mut b.gate, &b.up);
    w.down.forward(&b.gate, &mut b.delta, n);
    add(&mut b.x, &b.delta);
}

fn norm_rows(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let embed = weight.len();
    for (o, row) in out.chunks_exact_mut(embed).zip(x.chunks_exact(embed)) {
        rmsnorm(o, row, weight, eps);
    }
}

fn add(x: &mut [f32], delta: &[f32]) {
    for (a, &d) in x.iter_mut().zip(delta) {
        *a += d;
    }
}
