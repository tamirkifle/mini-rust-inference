//! One f32 GEMM, `C = A @ B`, both operands row-major and contiguous.

use rayon::prelude::*;

/// Tile edge along all three dimensions. At 64 the three live panels are 48 KiB
/// together, which sits inside the 128 KiB L1D of an Apple performance core. The
/// old repo tried 32 and measured it 5x *slower* than the untiled loop at
/// 1024x1024: the panels were small enough that the bookkeeping outweighed them.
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
    // Bands are whole tiles of rows and they write into disjoint slices, so the
    // split needs no stitching pass and no work threshold: anything up to 64
    // rows deep — every decode-shaped call — is one chunk and never leaves the
    // calling thread.
    c.par_chunks_mut(TILE * n)
        .zip(a.par_chunks(TILE * k))
        .for_each(|(cb, ab)| band(ab, b, cb, k, n));
}

/// One horizontal band of `C` — up to `TILE` rows — tiled over `k` and `n`.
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

/// Stride 1 on both sides and lengths LLVM can prove equal, which is the whole
/// requirement for it to unroll this into `fmul.4s`/`fadd.4s`. The old repo
/// wrote the same loop by hand in NEON intrinsics and measured it 4.4x slower.
#[inline]
fn axpy(c: &mut [f32], b: &[f32], s: f32) {
    for (cv, &bv) in c.iter_mut().zip(b) {
        *cv += s * bv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, `c[i,j] = sum_p a[i,p] * b[p,j]`, in the order the
    /// definition is written. It sums along a different axis order than the
    /// tiled kernel does, so agreement is evidence and not a shared bug.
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

    /// Per-element relative error is noise where a dot product of signed inputs
    /// lands near zero, so scale the worst absolute error by the largest value
    /// in the reference instead.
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

    #[test]
    fn decode_shape_is_one_row_against_a_whole_weight() {
        let err = check(1, 768, 2000);
        assert!(err < 1e-5, "relative error {err}");
    }
}
