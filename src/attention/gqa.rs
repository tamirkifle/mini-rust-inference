use rayon::prelude::*;

use crate::attention::Heads;
use crate::ops::softmax;

/// Attention for the query rows at absolute positions `start_pos ..`, against
/// the whole K/V context in `k` and `v`.
///
/// `q` and `out` are `[n_q, n_heads * head_dim]`; `k` and `v` are
/// `[n_kv, n_kv_heads * head_dim]`, which is the cache's own layout. Prefill is
/// `start_pos = 0` with `n_kv == n_q`; decode is one query row against everything.
pub fn attend(out: &mut [f32], q: &[f32], k: &[f32], v: &[f32], h: Heads, start_pos: usize) {
    let (hd, kv_dim) = (h.head_dim, h.kv_dim());
    assert_eq!(out.len(), q.len(), "out and q are the same shape");
    assert_eq!(k.len(), v.len(), "k and v hold the same positions");
    let n_q = q.len() / h.dim();
    let n_kv = k.len() / kv_dim;
    assert!(
        start_pos + n_q <= n_kv,
        "query at {} has no key of its own in a context of {n_kv}",
        start_pos + n_q - 1
    );

    let group = h.group();
    let scale = (hd as f32).sqrt().recip();
    // One chunk per (query row, head). Decode has a single row, so splitting on
    // rows alone would leave every thread but one idle.
    out.par_chunks_mut(hd).enumerate().for_each_init(
        || vec![0.0f32; n_kv],
        |scratch, (i, dst)| {
            let head = i % h.n_heads;
            let kv_base = (head / group) * hd;
            // Causal masking is this slice bound and nothing else: a query at
            // absolute position p scores keys 0..=p, so no -inf ever reaches
            // softmax and the masked tail costs no arithmetic.
            let scores = &mut scratch[..=start_pos + i / h.n_heads];
            let qh = &q[i * hd..][..hd];
            for (t, s) in scores.iter_mut().enumerate() {
                *s = dot(qh, &k[t * kv_dim + kv_base..][..hd]) * scale;
            }
            softmax(scores);
            dst.fill(0.0);
            for (t, &w) in scores.iter().enumerate() {
                axpy(dst, &v[t * kv_dim + kv_base..][..hd], w);
            }
        },
    );
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn axpy(acc: &mut [f32], x: &[f32], s: f32) {
    for (a, &v) in acc.iter_mut().zip(x) {
        *a += s * v;
    }
}
