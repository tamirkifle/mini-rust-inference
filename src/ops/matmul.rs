//! The f32 projection kernel, `C = A @ Wᵀ`.

use rayon::prelude::*;

/// `C = A @ Wᵀ` for `a` of `[m, k]` and `w` in GGUF's own `[n, k]` order, so
/// `c[i, j]` is the dot of row `i` of `a` with row `j` of `w`. Dequantizing an
/// F16 or F32 weight leaves it in that order; the transpose that would let a
/// plain `A @ B` kernel take it cost the old repo 1.74 s of load time on
/// TinyLlama and a second full-size buffer.
pub fn matmul_nt(a: &[f32], w: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "a is not {m}x{k}");
    assert_eq!(w.len(), n * k, "w is not {n}x{k}");
    assert_eq!(c.len(), m * n, "c is not {m}x{n}");
    // n == 0 would make chunks_exact_mut panic on a zero chunk size, and no
    // projection in the engine is that shape, but the assert above is the only
    // thing standing between a caller and that panic.
    if k == 0 || n == 0 {
        c.fill(0.0);
        return;
    }
    // Splitting over output rows and not over k is what leaves each dot product
    // whole, and a whole dot product sums in a fixed order however rayon
    // chunks it. Decode is m = 1, where a split over m would have no work.
    for (row, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        out.par_iter_mut()
            .zip(w.par_chunks_exact(k))
            .for_each(|(o, wrow)| *o = row.iter().zip(wrow).map(|(x, y)| x * y).sum());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `c[i,j] = sum_p a[i,p] * w[j,p]`, accumulated in that order.
    fn naive(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += a[i * k + p] * w[j * k + p];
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
        let (a, w) = (noise(m * k, 7), noise(n * k, 31));
        let mut c = vec![f32::NAN; m * n];
        matmul_nt(&a, &w, &mut c, m, k, n);
        rel_err(&c, &naive(&a, &w, m, k, n))
    }

    /// The 2x2 is asymmetric in both indices, so reading `w` column-major or
    /// swapping the operands gives a different answer rather than the same one.
    #[test]
    fn hand_computed_product_pins_the_operand_order() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [0.0; 4];
        matmul_nt(&a, &w, &mut c, 2, 3, 2);
        assert_eq!(c, [50.0, 68.0, 122.0, 167.0]);
    }

    #[test]
    fn shapes_rayon_has_to_split_unevenly() {
        for (m, k, n) in [(70, 101, 37), (65, 1, 65), (5, 96, 40), (3, 300, 8)] {
            let err = check(m, k, n);
            assert!(err < 1e-5, "{m}x{k}x{n}: relative error {err}");
        }
    }

    #[test]
    fn decode_shape_is_one_row_against_a_whole_weight() {
        let err = check(1, 768, 2000);
        assert!(err < 1e-5, "relative error {err}");
    }

    #[test]
    fn empty_dimensions_write_zeros_without_indexing_anything() {
        let mut c = [f32::NAN; 6];
        matmul_nt(&[], &[], &mut c, 2, 0, 3);
        assert_eq!(c, [0.0; 6], "a sum over no terms is zero, not NaN");
        matmul_nt(&[], &[0.0; 12], &mut [], 0, 4, 3);
        matmul_nt(&[0.0; 12], &[], &mut [], 3, 4, 0);
    }

    /// Rayon splits output rows, never the chain of adds inside one, so the
    /// result does not move with thread count and a kernel change can be gated
    /// on token IDs instead of on a logit bound.
    #[test]
    fn the_threaded_sum_is_bit_identical_to_the_naive_one() {
        let (m, k, n) = (70, 101, 37);
        let (a, w) = (noise(m * k, 7), noise(n * k, 31));
        let mut c = vec![0.0; m * n];
        matmul_nt(&a, &w, &mut c, m, k, n);
        assert_eq!(c, naive(&a, &w, m, k, n));
    }
}
