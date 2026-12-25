use crate::attention::KvCache;
use crate::gguf::{Metadata, Result, TensorTable};
use crate::model::{Config, Layer, Linear, Op, OpClock, Weights};
use crate::ops::{rmsnorm, swiglu, Exec, RopeTable};
use crate::threads;

/// Scratch for one `forward`, sized by the token count and kept across calls
/// so decode allocates nothing. One token of TinyLlama is 88 KB of it, and the
/// logits another 128.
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
/// same call: a one-token `forward` is a decode step, and nothing branches.
pub struct Model<'a> {
    weights: Weights<'a>,
    rope: RopeTable,
    cache: KvCache,
    buf: Buffers,
    ex: Exec,
    clock: OpClock,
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

    /// Clamped to the file's context: rope table and KV cache are sized here.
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
            ex: Exec::new(threads::width(), max_seq),
            clock: OpClock::default(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.weights.config
    }

    pub fn max_seq(&self) -> usize {
        self.cache.max_seq()
    }

    pub fn threads(&self) -> usize {
        self.ex.team.width()
    }

    /// What the last `forward` returned.
    pub fn logits(&self) -> &[f32] {
        &self.buf.logits
    }

    /// Time per op since the last call, and start over from zero.
    pub fn take_clock(&mut self) -> OpClock {
        std::mem::take(&mut self.clock)
    }

    /// Logits for the last of `tokens`, which occupy positions `pos ..`. Only
    /// that row is unembedded; the vocab projection is the widest matmul here.
    ///
    /// Calling again with a lower `pos` rewinds and needs no bookkeeping: a
    /// query reads only cache rows at or before its own position.
    pub fn forward(&mut self, tokens: &[u32], pos: usize) -> &[f32] {
        let Self {
            weights,
            rope,
            cache,
            buf,
            ex,
            clock,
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
        clock.start();
        buf.fit(n, c);
        for (t, &id) in tokens.iter().enumerate() {
            assert!((id as usize) < c.vocab, "token {id} is outside the vocab");
            let row = &mut buf.x[t * c.embed..][..c.embed];
            weights.token_embd.row_into(id as usize, row);
        }
        for (layer, w) in weights.layers.iter().enumerate() {
            block(ex, w, layer, pos, c, rope, cache, buf, clock);
        }
        let last = &buf.x[(n - 1) * c.embed..];
        rmsnorm(&mut buf.norm[..c.embed], last, &weights.out_norm, c.rms_eps);
        clock.lap(Op::Rest);
        weights
            .lm_head()
            .forward(ex, &buf.norm[..c.embed], &mut buf.logits, 1);
        clock.lap(Op::LmHead);
        &buf.logits
    }
}

/// One layer, in place on `b.x`. Each sublayer norms the stream into `b.norm`
/// and adds its result back. Norming over `b.x` instead is the silent bug here.
#[allow(clippy::too_many_arguments)]
fn block(
    ex: &mut Exec,
    w: &Layer,
    layer: usize,
    pos: usize,
    c: &Config,
    rope: &RopeTable,
    cache: &mut KvCache,
    b: &mut Buffers,
    clock: &mut OpClock,
) {
    let n = b.x.len() / c.embed;
    norm_rows(&mut b.norm, &b.x, &w.attn_norm, c.rms_eps);
    clock.lap(Op::Rest);
    let qkv = [(&w.wq, &mut b.q[..]), (&w.wk, &mut b.k), (&w.wv, &mut b.v)];
    Linear::forward_each(ex, &b.norm, n, qkv);
    clock.lap(Op::Qkv);
    // Q and K rotate; V does not. Row t of this call is absolute position
    // pos + t, which is the whole of what separates prefill from decode.
    for (t, row) in b.q.chunks_exact_mut(c.heads.dim()).enumerate() {
        rope.apply(row, pos + t);
    }
    for (t, row) in b.k.chunks_exact_mut(c.heads.kv_dim()).enumerate() {
        rope.apply(row, pos + t);
    }
    clock.lap(Op::Rest);
    cache.attend(ex, layer, pos, &mut b.attn, &b.q, &b.k, &b.v);
    clock.lap(Op::Attention);
    w.wo.forward(ex, &b.attn, &mut b.delta, n);
    clock.lap(Op::AttnOut);
    add(&mut b.x, &b.delta);

    norm_rows(&mut b.norm, &b.x, &w.ffn_norm, c.rms_eps);
    clock.lap(Op::Rest);
    let gate_up = [(&w.gate, &mut b.gate[..]), (&w.up, &mut b.up)];
    Linear::forward_each(ex, &b.norm, n, gate_up);
    clock.lap(Op::GateUp);
    swiglu(&mut b.gate, &b.up);
    clock.lap(Op::Rest);
    w.down.forward(ex, &b.gate, &mut b.delta, n);
    clock.lap(Op::Down);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::Heads;
    use crate::gguf::{f16_to_f32, f32_to_f16};
    use crate::testutil::noise;

    /// Two layers, two query heads over one KV head, and a tied unembedding.
    /// Small enough that the f64 oracle below is readable, wide enough that a
    /// head stride, a GQA group or a residual in the wrong place all show up.
    struct Tiny {
        cfg: Config,
        embd: Vec<f32>,
        layers: Vec<TinyLayer>,
        out_norm: Vec<f32>,
    }

    struct TinyLayer {
        attn_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        ffn_norm: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    impl Tiny {
        fn new() -> Self {
            let cfg = Config {
                n_layers: 2,
                embed: 8,
                ffn: 16,
                context: 16,
                vocab: 6,
                heads: Heads {
                    n_heads: 2,
                    n_kv_heads: 1,
                    head_dim: 4,
                },
                rms_eps: 1e-5,
                rope_base: 10_000.0,
            };
            let (e, f) = (cfg.embed, cfg.ffn);
            let (q_dim, kv_dim) = (cfg.heads.dim(), cfg.heads.kv_dim());
            let layers = (0..cfg.n_layers)
                .map(|l| {
                    let s = 100 * l as u32;
                    TinyLayer {
                        attn_norm: noise(e, s + 1),
                        wq: noise(q_dim * e, s + 2),
                        wk: noise(kv_dim * e, s + 3),
                        wv: noise(kv_dim * e, s + 4),
                        wo: noise(e * q_dim, s + 5),
                        ffn_norm: noise(e, s + 6),
                        gate: noise(f * e, s + 7),
                        up: noise(f * e, s + 8),
                        down: noise(e * f, s + 9),
                    }
                })
                .collect();
            Self {
                embd: noise(cfg.vocab * e, 7),
                out_norm: noise(e, 11),
                cfg,
                layers,
            }
        }

        fn model(&self) -> Model<'static> {
            let c = &self.cfg;
            let (q_dim, kv_dim) = (c.heads.dim(), c.heads.kv_dim());
            let layers = self
                .layers
                .iter()
                .map(|l| Layer {
                    attn_norm: l.attn_norm.clone(),
                    wq: Linear::from_f32(c.embed, q_dim, l.wq.clone()),
                    wk: Linear::from_f32(c.embed, kv_dim, l.wk.clone()),
                    wv: Linear::from_f32(c.embed, kv_dim, l.wv.clone()),
                    wo: Linear::from_f32(q_dim, c.embed, l.wo.clone()),
                    ffn_norm: l.ffn_norm.clone(),
                    gate: Linear::from_f32(c.embed, c.ffn, l.gate.clone()),
                    up: Linear::from_f32(c.embed, c.ffn, l.up.clone()),
                    down: Linear::from_f32(c.ffn, c.embed, l.down.clone()),
                })
                .collect();
            let embd = Linear::from_f32(c.embed, c.vocab, self.embd.clone());
            let w = Weights::tied(c.clone(), embd, layers, self.out_norm.clone());
            Model::new(w, c.context)
        }

        /// The pass as the equations read it, in f64, allocating per position
        /// and holding no cache. Shares nothing with `Model::forward` but the
        /// weight arrays, which is the point.
        fn oracle(&self, tokens: &[u32]) -> Vec<f64> {
            let c = &self.cfg;
            let (hd, nh) = (c.heads.head_dim, c.heads.n_heads);
            let group = c.heads.group();
            let mut x: Vec<Vec<f64>> = tokens
                .iter()
                .map(|&id| {
                    self.embd[id as usize * c.embed..][..c.embed]
                        .iter()
                        .map(|&v| v as f64)
                        .collect()
                })
                .collect();
            for l in &self.layers {
                let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
                for (t, row) in x.iter().enumerate() {
                    let h = norm(row, &l.attn_norm, c.rms_eps);
                    q.push(rope(&nt(&h, &l.wq), hd, t, c.rope_base));
                    k.push(half(rope(&nt(&h, &l.wk), hd, t, c.rope_base)));
                    v.push(half(nt(&h, &l.wv)));
                }
                for t in 0..x.len() {
                    let mut attn = vec![0.0; nh * hd];
                    for head in 0..nh {
                        let kv = (head / group) * hd;
                        let qh = &q[t][head * hd..][..hd];
                        let mut s: Vec<f64> = (0..=t)
                            .map(|u| dot(qh, &k[u][kv..][..hd]) / (hd as f64).sqrt())
                            .collect();
                        softmax64(&mut s);
                        for (u, &w) in s.iter().enumerate() {
                            for i in 0..hd {
                                attn[head * hd + i] += w * v[u][kv + i];
                            }
                        }
                    }
                    let d = nt(&attn, &l.wo);
                    for (xi, di) in x[t].iter_mut().zip(&d) {
                        *xi += di;
                    }
                }
                for row in x.iter_mut() {
                    let h = norm(row, &l.ffn_norm, c.rms_eps);
                    let (g, u) = (nt(&h, &l.gate), nt(&h, &l.up));
                    let hidden: Vec<f64> = g
                        .iter()
                        .zip(&u)
                        .map(|(&a, &b)| a / (1.0 + (-a).exp()) * b)
                        .collect();
                    let d = nt(&hidden, &l.down);
                    for (xi, di) in row.iter_mut().zip(&d) {
                        *xi += di;
                    }
                }
            }
            let last = norm(x.last().unwrap(), &self.out_norm, c.rms_eps);
            nt(&last, &self.embd)
        }
    }

    /// The cache keeps K and V in half precision. That is part of the engine's
    /// arithmetic and not an error, so the oracle rounds them as well.
    fn half(x: Vec<f64>) -> Vec<f64> {
        let half = |x| f64::from(f16_to_f32(f32_to_f16(x as f32)));
        x.into_iter().map(half).collect()
    }

    /// `out[j] = <x, w[j, ..]>` for `w` in GGUF's `[n_out, k_in]` order.
    fn nt(x: &[f64], w: &[f32]) -> Vec<f64> {
        w.chunks_exact(x.len())
            .map(|row| row.iter().zip(x).map(|(&a, &b)| a as f64 * b).sum())
            .collect()
    }

    fn norm(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
        let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let scale = (mean_sq + eps as f64).sqrt().recip();
        x.iter()
            .zip(w)
            .map(|(&v, &wi)| wi as f64 * v * scale)
            .collect()
    }

    fn rope(x: &[f64], hd: usize, pos: usize, base: f32) -> Vec<f64> {
        let mut out = x.to_vec();
        for head in out.chunks_exact_mut(hd) {
            for i in 0..hd / 2 {
                let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / hd as f64);
                let (c, s) = (theta.cos(), theta.sin());
                let (a, b) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = a * c - b * s;
                head[2 * i + 1] = a * s + b * c;
            }
        }
        out
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }

    fn softmax64(row: &mut [f64]) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row
            .iter_mut()
            .map(|v| {
                *v = (*v - max).exp();
                *v
            })
            .sum();
        row.iter_mut().for_each(|v| *v /= sum);
    }

    fn worst(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(&g, &w)| (g as f64 - w).abs())
            .fold(0.0, f64::max)
    }

    const TOKENS: [u32; 5] = [3, 1, 4, 1, 5];

    #[test]
    fn a_whole_prompt_matches_the_formula() {
        let tiny = Tiny::new();
        let mut model = tiny.model();
        let got = model.forward(&TOKENS, 0).to_vec();
        let err = worst(&got, &tiny.oracle(&TOKENS));
        assert!(err < 1e-4, "worst logit off by {err}");
    }

    /// The same oracle against one-token calls, which is the only thing that
    /// separates decode from prefill: rope offsets and cache row indices.
    #[test]
    fn decoding_one_token_at_a_time_matches_the_formula() {
        let tiny = Tiny::new();
        let mut model = tiny.model();
        for t in 0..TOKENS.len() {
            let got = model.forward(&TOKENS[t..=t], t).to_vec();
            let err = worst(&got, &tiny.oracle(&TOKENS[..=t]));
            assert!(err < 1e-4, "position {t}: worst logit off by {err}");
        }
    }
}
