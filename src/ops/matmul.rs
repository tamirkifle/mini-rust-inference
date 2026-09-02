//! One f32 GEMM, `C = A @ B`, both operands row-major and contiguous.

use rayon::prelude::*;

/// 64 puts the three live panels at 48 KiB, inside an Apple performance core's
/// 128 KiB L1D. The old repo's 32 measured 5x *slower* than no tiling at all at
/// 1024x1024, the panels being too small to pay for the bookkeeping.
const TILE: usize = 64;

/// `C = A @ B` for `a` of `[m, k]`, `b` of `[k, n]`, `c` of `[m, n]`.
/// `c` is overwritten rather than accumulated into.
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "a is not {m}x{k}");
    assert_eq!(b.len(), k * n, "b is not {k}x{n}");
    assert_eq!(c.len(), m * n, "c is not {m}x{n}");
    c.fill(0.0);
    if k == 0 || c.is_empty() {
        return;
    }
    // Bands write into disjoint slices, so there is no stitching pass and none
    // of the work thresholds the old repo needed. A call under 64 rows deep,
    // which is every decode-shaped one, stays a single chunk on this thread.
    c.par_chunks_mut(TILE * n)
        .zip(a.par_chunks(TILE * k))
        .for_each(|(cb, ab)| band(ab, b, cb, k, n));
}

/// `C = A @ Wt` for `w` in GGUF's own `[n, k]` order, so `c[i, j]` is the dot
/// of row `i` of `a` with row `j` of `w`. Dequantizing an F16 or F32 weight
/// leaves it in that order; the transpose that would let `matmul` take it cost
/// the old repo 1.74 s of load time on TinyLlama and a second full-size buffer.
pub fn matmul_nt(a: &[f32], w: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "a is not {m}x{k}");
    assert_eq!(w.len(), n * k, "w is not {n}x{k}");
    assert_eq!(c.len(), m * n, "c is not {m}x{n}");
    if k == 0 {
        c.fill(0.0);
        return;
    }
    for (row, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        out.par_iter_mut()
            .zip(w.par_chunks_exact(k))
            .for_each(|(o, wrow)| *o = row.iter().zip(wrow).map(|(x, y)| x * y).sum());
    }
}

fn band(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    for pp in (0..k).step_by(TILE) {
        let p_end = (pp + TILE).min(k);
        for jj in (0..n).step_by(TILE) {
            let j_end = (jj + TILE).min(n);
            for (arow, crow) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
                let ctile = &mut crow[jj..j_end];
                for p in pp..p_end {
                    axpy(ctile, &b[p * n + jj..p * n + j_end], arow[p]);
                }
            }
        }
    }
}

/// Stride 1 on both sides with lengths LLVM can prove equal is the whole
/// requirement for `fmul.4s`/`fadd.4s`, four deep, in the linked binary. The old
/// repo wrote this loop by hand in NEON intrinsics and measured it 4.4x slower.
#[inline]
fn axpy(c: &mut [f32], b: &[f32], s: f32) {
    for (cv, &bv) in c.iter_mut().zip(b) {
        *cv += s * bv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `c[i,j] = sum_p a[i,p] * b[p,j]`, looped in the order it is written.
    fn naive(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
        c
    }

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Per-element relative error is noise wherever a dot product of signed
    /// inputs lands near zero, so scale by the largest reference value instead.
    fn rel_err(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(want)
            .fold(0.0f32, |m, (&g, &w)| m.max((g - w).abs()));
        worst / scale.max(f32::MIN_POSITIVE)
    }

    fn check(m: usize, k: usize, n: usize) -> f32 {
        let (a, b) = (noise(m * k, 7), noise(k * n, 31));
        let mut c = vec![f32::NAN; m * n];
        matmul(&a, &b, &mut c, m, k, n);
        rel_err(&c, &naive(&a, &b, m, k, n))
    }

    #[test]
    fn square_case_tracks_the_naive_sum() {
        let err = check(128, 128, 128);
        assert!(err < 1e-5, "relative error {err}");
    }

    #[test]
    fn shapes_that_straddle_the_tile_edge() {
        // 70 rows is one full band plus a 6-row remainder, and 101 and 37 both
        // leave a partial tile along k and along n.
        for (m, k, n) in [(70, 101, 37), (65, 1, 65), (130, 200, 77), (3, 300, 8)] {
            let err = check(m, k, n);
            assert!(err < 1e-5, "{m}x{k}x{n}: relative error {err}");
        }
    }

    /// Swapping the two indices of `w` here still passes on a square, so the
    /// shape has to be one where `n != k`.
    #[test]
    fn nt_matches_the_transpose_of_the_nn_kernel() {
        let (m, k, n) = (5, 96, 40);
        let (a, w) = (noise(m * k, 7), noise(n * k, 31));
        let mut wt = vec![0.0; n * k];
        for (j, wrow) in w.chunks_exact(k).enumerate() {
            for (p, &v) in wrow.iter().enumerate() {
                wt[p * n + j] = v;
            }
        }
        let mut c = vec![f32::NAN; m * n];
        matmul_nt(&a, &w, &mut c, m, k, n);
        let err = rel_err(&c, &naive(&a, &wt, m, k, n));
        assert!(err < 1e-5, "relative error {err}");
    }

    #[test]
    fn decode_shape_is_one_row_against_a_whole_weight() {
        let err = check(1, 768, 2000);
        assert!(err < 1e-5, "relative error {err}");
    }

    #[test]
    fn hand_computed_product_pins_the_operand_order() {
        // Independent of naive(): swapped operands, or b read column-major,
        // both give a 2x2 that is not this one.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [0.0; 4];
        matmul(&a, &b, &mut c, 2, 3, 2);
        assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn empty_dimensions_write_zeros_without_indexing_anything() {
        let mut c = [f32::NAN; 6];
        matmul(&[], &[], &mut c, 2, 0, 3);
        assert_eq!(c, [0.0; 6], "a sum over no terms is zero, not NaN");
        matmul(&[], &[0.0; 12], &mut [], 0, 4, 3);
        matmul(&[0.0; 12], &[], &mut [], 3, 4, 0);
    }

    /// Tiling along k breaks the chain of adds into runs of 64 but never
    /// reorders it, so a kernel change can be gated on token IDs rather than on
    /// a logit bound. A compiler that contracts one of the two loops to `fmla`
    /// and not the other would show up here first.
    #[test]
    fn the_tiled_sum_is_bit_identical_to_the_naive_one() {
        let (m, k, n) = (70, 101, 37);
        let (a, b) = (noise(m * k, 7), noise(k * n, 31));
        let mut c = vec![0.0; m * n];
        matmul(&a, &b, &mut c, m, k, n);
        assert_eq!(c, naive(&a, &b, m, k, n));
    }
}
