use crate::attention::Heads;
use crate::ops::{axpy_half, dot_half, softmax, Exec};

/// Attention for the query rows at absolute positions `start_pos ..`, over the
/// whole K/V context. `q` and `out` are `[n_q, n_heads * head_dim]`; `k` and
/// `v` are `[n_kv_heads, n_kv, head_dim]`, the cache's own layout.
pub fn attend(
    ex: &mut Exec,
    out: &mut [f32],
    q: &[f32],
    k: &[u16],
    v: &[u16],
    h: Heads,
    start_pos: usize,
) {
    let hd = h.head_dim;
    assert_eq!(out.len(), q.len(), "out and q are the same shape");
    assert_eq!(k.len(), v.len(), "k and v hold the same positions");
    let n_q = q.len() / h.dim();
    let n_kv = k.len() / h.kv_dim();
    assert!(
        start_pos + n_q <= n_kv,
        "query at {} has no key of its own in a context of {n_kv}",
        start_pos + n_q - 1
    );

    let group = h.group();
    let scale = (hd as f32).sqrt().recip();
    // One chunk per (query row, head): decode has one row, and splitting on
    // rows alone would leave every thread but one idle.
    let Exec { team, scores, .. } = ex;
    team.split(out, hd, scores, |first, dst, scratch| {
        let i = first / hd;
        // `i` is that pair flattened head-fastest, so the head is the
        // remainder and the query row the quotient. Swapping the two reads
        // the wrong head's cache and still produces fluent text.
        let head = i % h.n_heads;
        let kv = (head / group) * n_kv * hd;
        let (k, v) = (&k[kv..][..n_kv * hd], &v[kv..][..n_kv * hd]);
        // Causal masking is this slice bound and nothing else. No -inf
        // reaches softmax, and the masked tail costs no arithmetic.
        let scores = &mut scratch[..=start_pos + i / h.n_heads];
        let qh = &q[i * hd..][..hd];
        for (s, k) in scores.iter_mut().zip(k.chunks_exact(hd)) {
            *s = dot_half(qh, k) * scale;
        }
        softmax(scores);
        dst.fill(0.0);
        for (&w, v) in scores.iter().zip(v.chunks_exact(hd)) {
            axpy_half(dst, v, w);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::by_head;
    use crate::testutil::noise;

    /// Full attention as the formula reads: every score materialised, future
    /// ones set to -inf, softmax over the whole row, weighted sum over all of
    /// it. Slow, and shares no code with the kernel above.
    fn oracle(q: &[f32], k: &[f32], v: &[f32], h: Heads, start_pos: usize) -> Vec<f32> {
        let (hd, dim, kv_dim) = (h.head_dim, h.dim(), h.kv_dim());
        let (n_q, n_kv) = (q.len() / dim, k.len() / kv_dim);
        let mut out = vec![0.0f32; q.len()];
        for row in 0..n_q {
            for head in 0..h.n_heads {
                let kv = head / (h.n_heads / h.n_kv_heads);
                let mut scores = vec![f32::NEG_INFINITY; n_kv];
                for (t, s) in scores.iter_mut().enumerate().take(start_pos + row + 1) {
                    let mut acc = 0.0;
                    for d in 0..hd {
                        acc += q[row * dim + head * hd + d] * k[t * kv_dim + kv * hd + d];
                    }
                    *s = acc / (hd as f32).sqrt();
                }
                softmax(&mut scores);
                for (t, &w) in scores.iter().enumerate() {
                    for d in 0..hd {
                        out[row * dim + head * hd + d] += w * v[t * kv_dim + kv * hd + d];
                    }
                }
            }
        }
        out
    }

    /// Noise that half precision holds exactly, so the oracle and the kernel see
    /// the same keys and values.
    fn halves(len: usize, seed: u32) -> Vec<f32> {
        let half = |x| crate::gguf::f16_to_f32(crate::gguf::f32_to_f16(x));
        noise(len, seed).into_iter().map(half).collect()
    }

    fn heads(n_heads: usize, n_kv_heads: usize) -> Heads {
        Heads {
            n_heads,
            n_kv_heads,
            head_dim: 8,
        }
    }

    /// Returns the worst absolute difference from the oracle.
    fn worst(h: Heads, n_q: usize, n_kv: usize, start_pos: usize) -> f32 {
        let q = noise(n_q * h.dim(), 11);
        let k = halves(n_kv * h.kv_dim(), 29);
        let v = halves(n_kv * h.kv_dim(), 47);
        let mut got = vec![f32::NAN; q.len()];
        let (kh, vh) = (by_head(&k, h), by_head(&v, h));
        attend(&mut Exec::new(3, 8), &mut got, &q, &kh, &vh, h, start_pos);
        got.iter()
            .zip(oracle(&q, &k, &v, h, start_pos))
            .fold(0.0f32, |m, (&g, w)| m.max((g - w).abs()))
    }

    #[test]
    fn prefill_matches_the_full_attention_oracle() {
        let err = worst(heads(2, 2), 4, 4, 0);
        assert!(err < 1e-6, "worst difference {err}");
    }

    #[test]
    fn both_grouping_factors_match_the_oracle() {
        // The two shapes in models/: Llama-160M is 12 over 12, TinyLlama 32
        // over 4. Decode is the second row of each pair.
        for (n_heads, n_kv_heads) in [(12, 12), (32, 4)] {
            let h = heads(n_heads, n_kv_heads);
            for (n_q, n_kv, start) in [(5, 5, 0), (1, 5, 4)] {
                let err = worst(h, n_q, n_kv, start);
                assert!(err < 1e-6, "{n_heads}/{n_kv_heads} at {start}: {err}");
            }
        }
    }

    /// The mapping is `head / group`, not `head % n_kv_heads`. Both give every
    /// KV head the same number of readers, so only the values separate them.
    #[test]
    fn the_wrong_head_mapping_would_be_visible_here() {
        let h = heads(32, 4);
        let (q, k) = (noise(h.dim(), 11), by_head(&noise(5 * h.kv_dim(), 29), h));
        let v = by_head(&noise(5 * h.kv_dim(), 47), h);
        let mut got = vec![0.0; h.dim()];
        attend(&mut Exec::new(3, 8), &mut got, &q, &k, &v, h, 4);

        let mut interleaved = q.clone();
        for head in 0..h.n_heads {
            let src = (head % h.n_kv_heads) * h.group() + head / h.n_kv_heads;
            let hd = h.head_dim;
            interleaved[head * hd..][..hd].copy_from_slice(&q[src * hd..][..hd]);
        }
        let mut other = vec![0.0; h.dim()];
        attend(&mut Exec::new(3, 8), &mut other, &interleaved, &k, &v, h, 4);
        assert_ne!(
            got, other,
            "permuting query heads across groups changed nothing"
        );
    }

    #[test]
    fn masked_positions_are_never_read() {
        let h = heads(4, 2);
        let (q, mut k) = (noise(3 * h.dim(), 3), noise(6 * h.kv_dim(), 5));
        let mut v = noise(6 * h.kv_dim(), 9);
        let mut base = vec![0.0; q.len()];
        let (kh, vh) = (by_head(&k, h), by_head(&v, h));
        attend(&mut Exec::new(3, 8), &mut base, &q, &kh, &vh, h, 0);

        // Rows 3..6 sit strictly after every query position, so rewriting them
        // must not move a single output bit.
        for row in 3..6 {
            for i in row * h.kv_dim()..(row + 1) * h.kv_dim() {
                k[i] = 100.0;
                v[i] = -100.0;
            }
        }
        let mut after = vec![0.0; q.len()];
        let (kh, vh) = (by_head(&k, h), by_head(&v, h));
        attend(&mut Exec::new(3, 8), &mut after, &q, &kh, &vh, h, 0);
        assert_eq!(base, after);
    }

    #[test]
    fn attention_over_one_position_is_the_identity_on_values() {
        let h = heads(32, 4);
        let (q, k) = (noise(h.dim(), 21), noise(h.kv_dim(), 23));
        let v = halves(h.kv_dim(), 25);
        let (k, vh) = (by_head(&k, h), by_head(&v, h));
        let mut got = vec![0.0; h.dim()];
        attend(&mut Exec::new(3, 8), &mut got, &q, &k, &vh, h, 0);
        for head in 0..h.n_heads {
            let hd = h.head_dim;
            let kv = head / h.group();
            assert_eq!(&got[head * hd..][..hd], &v[kv * hd..][..hd], "head {head}");
        }
    }

    #[test]
    fn a_decode_step_reproduces_the_last_row_of_the_prefill() {
        let h = heads(12, 12);
        let (q, k) = (noise(6 * h.dim(), 31), noise(6 * h.kv_dim(), 33));
        let (k, v) = (by_head(&k, h), by_head(&noise(6 * h.kv_dim(), 35), h));
        let mut full = vec![0.0; q.len()];
        attend(&mut Exec::new(3, 8), &mut full, &q, &k, &v, h, 0);
        let mut step = vec![0.0; h.dim()];
        attend(
            &mut Exec::new(3, 8),
            &mut step,
            &q[5 * h.dim()..],
            &k,
            &v,
            h,
            5,
        );
        assert_eq!(&full[5 * h.dim()..], &step[..]);
    }
}
