//! W8A8 GEMM against Q8_0 weights read straight out of the mapping.

use super::exec::{split_product, Exec};
use crate::gguf::{f16_to_f32, Q8_BYTES, Q8_ELEMS};

/// 32 activations as Q8_0 stores them, with the scale already an `f32`.
#[derive(Clone, Copy, Default)]
pub(crate) struct ActBlock {
    d: f32,
    q: [i8; Q8_ELEMS],
}

/// `c[i, j] = <a[i, ..], w[j, ..]>` for `w` the raw Q8_0 bytes of an `[n, k]`
/// weight: `n` rows of `k / 32` blocks, each `{ f16 d; i8 qs[32] }`. NT and not
/// NN, because GGUF sets `ne[0]` to the input width. An output channel is
/// therefore already contiguous, and the transpose an NN kernel would need at
/// load is the allocation this path exists to avoid.
pub fn matmul_q8(ex: &mut Exec, a: &[f32], w: &[u8], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "a is not {m}x{k}");
    assert_eq!(c.len(), m * n, "c is not {m}x{n}");
    assert_eq!(k % Q8_ELEMS, 0, "k={k} is not whole Q8_0 blocks");
    let nb = k / Q8_ELEMS;
    assert_eq!(w.len(), n * nb * Q8_BYTES, "w is not {n}x{k} of Q8_0");
    if nb == 0 {
        c.fill(0.0);
        return;
    }

    let Exec { team, act, .. } = ex;
    act.resize(m * nb, ActBlock::default());
    // One row per piece, which leaves the single row of a decode step on this
    // thread. That is 24 blocks or 176, a few microseconds.
    team.split(act, nb, |at, out| {
        quantize_row(&a[at * Q8_ELEMS..][..k], out)
    });
    split_product(team, c, [m, k, n], |row, first, out| {
        channels(w, &act[row * nb..], nb, first, out, n)
    });
}

/// One activation row to Q8_0: an `i8` per element, a scale per 32 rather than
/// per row. On a synthetic outlier channel the test below measures 3.3x the
/// relative error when one scale covers the whole row.
fn quantize_row(a: &[f32], act: &mut [ActBlock]) {
    for (block, out) in a.chunks_exact(Q8_ELEMS).zip(act) {
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        out.d = amax / 127.0;
        // ggml reciprocates the rounded scale, not amax; one ulp apart, and
        // one ulp here is a whole quant step.
        let inv = if out.d > 0.0 { 1.0 / out.d } else { 0.0 };
        for (o, &v) in out.q.iter_mut().zip(block) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Channels `first ..` of one quantized row, or all `n` of several: `out` is a
/// piece `split_product` cut and `act` starts at its first row. The weight row
/// is the outer loop, so several rows read it from memory once.
fn channels(w: &[u8], act: &[ActBlock], nb: usize, first: usize, out: &mut [f32], n: usize) {
    let row_bytes = nb * Q8_BYTES;
    for j in 0..n.min(out.len()) {
        let row = &w[(first + j) * row_bytes..][..row_bytes];
        for (dst, act) in out[j..].iter_mut().step_by(n).zip(act.chunks_exact(nb)) {
            *dst = dot(row, act);
        }
    }
}

fn dot(row: &[u8], act: &[ActBlock]) -> f32 {
    let mut acc = 0.0f32;
    for (block, a) in row.chunks_exact(Q8_BYTES).zip(act) {
        let dw = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        // Symmetric grids with no zero point, so a block is worth its
        // integer dot times the two scales, no cross terms. The scales
        // multiply each other first: one rounding, and it is ggml's order.
        acc += dot32(&block[2..], &a.q) as f32 * (a.d * dw);
    }
    acc
}

/// `i8 x i8` over one block into `i32`. The largest reachable magnitude is
/// `127 * 127 * 32 = 516_128`, so the integer part is exact and only the rescale
/// above rounds. Fixed-length operands are what get `sdot.4s` out of LLVM here.
#[inline]
fn dot32(w: &[u8], a: &[i8; Q8_ELEMS]) -> i32 {
    let w: &[u8; Q8_ELEMS] = w.try_into().expect("32 quants per block");
    w.iter()
        .zip(a)
        .map(|(&x, &y)| i32::from(x as i8) * i32::from(y))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{dequantize_into, DType};
    use crate::testutil::noise;

    /// Q8_0 bytes with no encoder behind them: the quants are pseudorandom and
    /// every scale is a power of two, so `q * d` is exact in f32 and the f64
    /// reference below carries no error of its own. An encoder here would share
    /// its layout assumptions with the kernel it is supposed to gate.
    fn weights(n: usize, nb: usize, seed: u32) -> Vec<u8> {
        const SCALES: [u16; 4] = [0x3000, 0x2800, 0x2000, 0x1800]; // 2^-3 .. 2^-9
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(n * nb * Q8_BYTES);
        for b in 0..n * nb {
            out.extend_from_slice(&SCALES[b % 4].to_le_bytes());
            for _ in 0..Q8_ELEMS {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                out.push(((s >> 16) as i8).max(-127) as u8);
            }
        }
        out
    }

    /// `ref[i, j] = <a[i, ..], dequant(w)[j, ..]>` in f64.
    fn dequant_ref(a: &[f32], w: &[u8], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut wf = vec![0.0f32; n * k];
        dequantize_into(DType::Q8_0, w, &mut wf);
        let mut out = Vec::with_capacity(m * n);
        for arow in a.chunks_exact(k) {
            for wrow in wf.chunks_exact(k) {
                out.push(
                    arow.iter()
                        .zip(wrow)
                        .map(|(&x, &y)| f64::from(x) * f64::from(y))
                        .sum(),
                );
            }
        }
        out
    }

    fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
        let err: f64 = got
            .iter()
            .zip(want)
            .map(|(&g, &w)| (f64::from(g) - w) * (f64::from(g) - w))
            .sum();
        let mag: f64 = want.iter().map(|w| w * w).sum();
        (err / mag).sqrt()
    }

    fn run(a: &[f32], w: &[u8], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![f32::NAN; m * n];
        matmul_q8(&mut Exec::new(4, 0), a, w, &mut c, m, k, n);
        c
    }

    /// Hand-encoded so it shares nothing with the f64 reference. A dropped
    /// activation scale gives 62, a dropped weight scale 124, swapping the two
    /// operands' scales 62 again, and reading channel 1 at the wrong row stride
    /// gives 31 twice.
    #[test]
    fn a_worked_block_pins_the_scale_arithmetic() {
        let mut a = vec![0.0f32; 32];
        a[0] = 127.0; // amax, so d_a is exactly 1.0 and the quants are exact
        a[1] = -64.0;
        let mut w = Vec::new();
        for (d, q) in [(0x3800u16, [2i8, 3]), (0x4000, [1, 0])] {
            w.extend_from_slice(&d.to_le_bytes()); // 0.5, then 2.0
            w.extend_from_slice(&[q[0] as u8, q[1] as u8]);
            w.extend(std::iter::repeat_n(0u8, 30));
        }
        // (127*2 + -64*3) * 1.0 * 0.5 = 31, and 127*1 * 1.0 * 2.0 = 254.
        assert_eq!(run(&a, &w, 1, 32, 2), [31.0, 254.0]);
    }

    #[test]
    fn the_direct_product_tracks_the_dequantized_one() {
        for (m, k, n) in [(1, 32, 1), (1, 256, 13), (3, 128, 40), (2, 256, 2048)] {
            let (a, w) = (noise(m * k, 5), weights(n, k / 32, 9));
            let err = rel_l2(&run(&a, &w, m, k, n), &dequant_ref(&a, &w, m, k, n));
            // The weights are the same bytes on both sides, so all of this is
            // the activation's 8 bits. Uniform noise on [-1, 1] quantizes with
            // step d = 1/127 and error rms d/sqrt(12) against a signal rms of
            // 1/sqrt(3): a floor of 3.9e-3, which the n = 13 case sits on.
            assert!(err < 6e-3, "{m}x{k}x{n}: relative L2 {err}");
        }
    }

    /// Two rows are split by channel and nineteen by row. Which thread takes a
    /// piece must not move a bit of it.
    #[test]
    fn the_parallel_split_is_bit_identical_to_the_serial_one() {
        for (m, k, n) in [(2, 1024, 2048), (19, 256, 70)] {
            let (a, w) = (noise(m * k, 5), weights(n, k / 32, 9));
            let par = run(&a, &w, m, k, n);
            let mut ser = vec![f32::NAN; m * n];
            let mut act = vec![ActBlock::default(); k / 32];
            for (row, out) in a.chunks_exact(k).zip(ser.chunks_exact_mut(n)) {
                quantize_row(row, &mut act);
                channels(&w, &act, k / 32, 0, out, n);
            }
            assert_eq!(par, ser, "{m}x{k}x{n}");
        }
    }

    /// An all-zero block has amax 0, so the scale is 0 and the reciprocal is
    /// not taken. Attention masks and padded activations hit this.
    #[test]
    fn an_all_zero_activation_block_gives_zero_not_nan() {
        let mut a = vec![0.0f32; 64];
        a[40] = 1.0;
        let w = weights(4, 2, 3);
        let got = run(&a, &w, 1, 64, 4);
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        let want = dequant_ref(&a, &w, 1, 64, 4);
        assert!(rel_l2(&got, &want) < 4e-3, "{got:?} vs {want:?}");
    }

    /// The reason the scale is per 32 and not per row. One outlier channel is
    /// what real transformer activations look like, and a row-wide scale spends
    /// the whole 8-bit range on it.
    #[test]
    fn per_block_scales_beat_one_scale_for_the_whole_row() {
        let (k, n) = (1024, 64);
        let mut a = noise(k, 21);
        a[7] = 200.0;
        let w = weights(n, k / 32, 11);
        let want = dequant_ref(&a, &w, 1, k, n);
        let block = rel_l2(&run(&a, &w, 1, k, n), &want);

        // Same kernel, one scale over all 512: quantize by hand, then hand it
        // back as 16 copies of that scale.
        let amax = a.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let aq: Vec<f32> = a.iter().map(|v| (v / d).round() * d).collect();
        let mut act = vec![ActBlock::default(); k / 32];
        quantize_row(&aq, &mut act);
        let mut c = vec![0.0f32; n];
        channels(&w, &act, k / 32, 0, &mut c, n);
        let row = rel_l2(&c, &want);

        // Observed 1.3e-2 against 4.4e-2. One outlier in 1024 wrecks 31
        // neighbours here and 1023 with a row-wide scale.
        assert!(row > 3.0 * block, "per-block {block}, per-row {row}");
    }
}
