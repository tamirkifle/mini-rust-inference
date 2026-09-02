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
