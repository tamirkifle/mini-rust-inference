//! The f32 projection kernel, `C = A @ Wᵀ`.

use super::{Exec, CHUNKS_PER_THREAD};

/// The number of independent accumulators one dot product is split across.
///
/// Eight covers the ~2.6-cycle `fadd` latency measured below without asking
/// for more vector registers than aarch64 will keep live. `cargo bench --bench
/// kernels` times this rung against a one-accumulator dot product.
const LANES: usize = 8;

/// `sum(x[p] * y[p])`, accumulated in `LANES` separate chains.
///
/// f32 addition is not associative, so a single accumulator forces one serial
/// chain of `fadd`s and the compiler cannot legally split it. It vectorized the
/// multiplies anyway and then unpacked them: `fmul.4s` followed by sixteen
/// dependent scalar `fadd`s, one per element, about 2.6 cycles each. Lane `l`
/// here only ever depends on lane `l`, and aarch64 codegen turns the eight into
/// three vector accumulators, 2 + 4 + 2 wide, one `fadd` apiece per iteration.
/// Still no `fmla`: contracting `a * b + c` would change the rounding and Rust
/// does not allow it without `f32::mul_add`.
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut acc = [0.0f32; LANES];
    let (mut xs, mut ys) = (x.chunks_exact(LANES), y.chunks_exact(LANES));
    for (xc, yc) in xs.by_ref().zip(ys.by_ref()) {
        for l in 0..LANES {
            acc[l] += xc[l] * yc[l];
        }
    }
    let head: f32 = acc.iter().sum();
    // Every k in the two models is a multiple of 8, but the file format does
    // not promise it and the unit tests use k = 101 on purpose.
    xs.remainder()
        .iter()
        .zip(ys.remainder())
        .fold(head, |s, (&a, &b)| s + a * b)
}

/// `C = A @ Wᵀ` for `a` of `[m, k]` and `w` in GGUF's own `[n, k]` order, so
/// `c[i, j]` is the dot of row `i` of `a` with row `j` of `w`. Dequantizing an
/// F16 or F32 weight leaves it in that order, and NT keeps this kernel and
/// `matmul_q8` taking their weights the same way round.
pub fn matmul_nt(ex: &mut Exec, a: &[f32], w: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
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
    let Exec { team, scores, .. } = ex;
    let chunk = n.div_ceil(team.width() * CHUNKS_PER_THREAD);
    // Splitting over output rows and not over k is what leaves each dot product
    // whole, and a whole dot product sums in a fixed order whichever thread
    // takes it. Decode is m = 1, where a split over m would have no work.
    for (row, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        team.split(out, chunk, scores, |first, part, _| {
            let rows = w[first * k..].chunks_exact(k);
            for (o, wrow) in part.iter_mut().zip(rows) {
                *o = dot(row, wrow);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::noise;

    /// `c[i,j] = sum_p a[i,p] * w[j,p]` accumulated in that order, alongside
    /// `sum_p |a[i,p] * w[j,p]|`, which is the quantity the bound below scales.
    fn naive(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        let (mut c, mut mag) = (vec![0.0; m * n], vec![0.0; m * n]);
        for i in 0..m {
            for j in 0..n {
                let (mut acc, mut abs) = (0.0f32, 0.0f32);
                for p in 0..k {
                    let t = a[i * k + p] * w[j * k + p];
                    acc += t;
                    abs += t.abs();
                }
                c[i * n + j] = acc;
                mag[i * n + j] = abs;
            }
        }
        (c, mag)
    }

    /// Worst disagreement with the oracle, as a fraction of what rounding alone
    /// can produce. Below 1 the two kernels differ by no more than f32 says
    /// they may; above 1 something other than summation order moved.
    ///
    /// Recursive summation of k products has error at most `g(k) * sum|x_p y_p|`
    /// with `g(k) = k*u / (1 - k*u)` and `u = 2^-24`, the f32 unit roundoff
    /// (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed, §3.1).
    /// Splitting the sum into LANES chains of k/LANES lowers that constant to
    /// `g(k/LANES + LANES - 1)`, so `g(k)` covers both kernels. Each carries its
    /// own error against the exact product, so their difference is at most
    /// `2*g(k)`, and `2*g(k) < 2*k*u = k * f32::EPSILON` while `k*u` stays small.
    fn slack(m: usize, k: usize, n: usize) -> f32 {
        let (a, w) = (noise(m * k, 7), noise(n * k, 31));
        let mut c = vec![f32::NAN; m * n];
        matmul_nt(&mut Exec::new(4, 0), &a, &w, &mut c, m, k, n);
        let (want, mag) = naive(&a, &w, m, k, n);
        let bound = k as f32 * f32::EPSILON;
        (0..m * n).fold(0.0f32, |worst, i| {
            let allowed = bound * mag[i].max(f32::MIN_POSITIVE);
            worst.max((c[i] - want[i]).abs() / allowed)
        })
    }

    /// The 2x2 is asymmetric in both indices, so reading `w` column-major or
    /// swapping the operands gives a different answer rather than the same one.
    #[test]
    fn hand_computed_product_pins_the_operand_order() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [0.0; 4];
        matmul_nt(&mut Exec::new(4, 0), &a, &w, &mut c, 2, 3, 2);
        assert_eq!(c, [50.0, 68.0, 122.0, 167.0]);
    }

    #[test]
    fn shapes_that_do_not_split_evenly() {
        for (m, k, n) in [(70, 101, 37), (65, 1, 65), (5, 96, 40), (3, 300, 8)] {
            let s = slack(m, k, n);
            assert!(s < 1.0, "{m}x{k}x{n}: {s:.3} of the rounding bound");
        }
    }

    #[test]
    fn decode_shape_is_one_row_against_a_whole_weight() {
        let s = slack(1, 768, 2000);
        assert!(s < 1.0, "{s:.3} of the rounding bound");
    }

    /// k = 11 is one whole lane group plus a three-element tail. Distinct powers
    /// of two sum exactly in any order, so a tail that drops an element or
    /// counts it twice shows up as a wrong integer and not as rounding.
    #[test]
    fn the_tail_past_the_last_lane_group_is_summed_exactly() {
        let k = 11;
        let a: Vec<f32> = (0..k).map(|p| (1u32 << p) as f32).collect();
        let mut c = [0.0];
        matmul_nt(&mut Exec::new(4, 0), &a, &vec![1.0; k], &mut c, 1, k, 1);
        assert_eq!(c[0], ((1u32 << k) - 1) as f32);
    }

    #[test]
    fn empty_dimensions_write_zeros_without_indexing_anything() {
        let mut c = [f32::NAN; 6];
        matmul_nt(&mut Exec::new(4, 0), &[], &[], &mut c, 2, 0, 3);
        assert_eq!(c, [0.0; 6], "a sum over no terms is zero, not NaN");
        matmul_nt(&mut Exec::new(4, 0), &[], &[0.0; 12], &mut [], 0, 4, 3);
        matmul_nt(&mut Exec::new(4, 0), &[0.0; 12], &[], &mut [], 3, 4, 0);
    }

    /// The team splits output rows, never the lanes inside one, so a dot product
    /// sums in the same order however many threads take the row. Every gate
    /// that diffs raw token ids is only meaningful while that holds.
    #[test]
    fn the_result_does_not_move_with_thread_count() {
        let (m, k, n) = (70, 101, 37);
        let (a, w) = (noise(m * k, 7), noise(n * k, 31));
        let mut out = [vec![0.0; m * n], vec![0.0; m * n]];
        for (threads, c) in [1, 8].iter().zip(out.iter_mut()) {
            matmul_nt(&mut Exec::new(*threads, 0), &a, &w, c, m, k, n);
        }
        assert_eq!(out[0], out[1]);
    }
}
