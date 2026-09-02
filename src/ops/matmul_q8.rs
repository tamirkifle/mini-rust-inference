//! W8A8 GEMM against Q8_0 weights read straight out of the mapping.

use rayon::prelude::*;

use crate::gguf::{f16_to_f32, Q8_BYTES, Q8_ELEMS};

/// Multiply-accumulates below which the fork-join costs more than the split.
/// From the old repo's sweep on this machine: serial everywhere cost 22% of
/// decode throughput on Llama-160M and 53% on TinyLlama, while going down to
/// 1<<18 — low enough to admit the 0.59M attention projections — cost 7%.
/// Not re-measured here; task 18 is where it gets a number of its own.
const PAR_MIN_WORK: usize = 1 << 20;

/// `c[i, j] = <a[i, ..], w[j, ..]>` for `w` the raw Q8_0 bytes of an `[n, k]`
/// weight: `n` rows of `k / 32` blocks, each `{ f16 d; i8 qs[32] }`.
///
/// This is the NT shape, and it is not a choice — GGUF stores `ne[0]` equal to
/// the input width, so one output channel's `k` weights are already contiguous
/// and the dot product walks a row. The f32 kernel's `[k, n]` operand would need
/// a load-time transpose, and the transpose buffer is the thing this path exists
/// to avoid allocating.
pub fn matmul_q8(a: &[f32], w: &[u8], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "a is not {m}x{k}");
    assert_eq!(c.len(), m * n, "c is not {m}x{n}");
    assert_eq!(
        k % Q8_ELEMS,
        0,
        "k={k} is not a whole number of Q8_0 blocks"
    );
    let nb = k / Q8_ELEMS;
    assert_eq!(w.len(), n * nb * Q8_BYTES, "w is not {n}x{k} of Q8_0");
    if nb == 0 {
        c.fill(0.0);
        return;
    }

    let mut aq = vec![0i8; k];
    let mut ad = vec![0.0f32; nb];
    for (row, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        quantize_row(row, &mut aq, &mut ad);
        if m * k * n < PAR_MIN_WORK {
            channels(w, &aq, &ad, out, 0);
            continue;
        }
        // Every channel costs the same k integer MACs, so an equal split needs
        // no work stealing and the chunk count can be the thread count.
        let span = n.div_ceil(rayon::current_num_threads());
        out.par_chunks_mut(span)
            .enumerate()
            .for_each(|(t, part)| channels(w, &aq, &ad, part, t * span));
    }
}

/// One activation row to Q8_0: an `i8` per element, a scale per 32.
///
/// Per block rather than per row because transformer activations have outlier
/// channels, and a single scale over the whole row is set by the largest of
/// them — every other element then loses most of its 8 bits. The old repo
/// measured 4.0x worse relative L2 on real Llama-160M logits for the per-row
/// form, against one extra f32 per 32 elements here.
fn quantize_row(a: &[f32], q: &mut [i8], d: &mut [f32]) {
    let blocks = a.chunks_exact(Q8_ELEMS).zip(q.chunks_exact_mut(Q8_ELEMS));
    for ((block, out), ds) in blocks.zip(d) {
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        // ggml computes the reciprocal from the rounded scale, not from amax
        // directly, so `inv` is 1/d and not 127/amax. The two differ in the last
        // ulp and that is enough to move a quant by one step.
        *ds = amax / 127.0;
        let inv = if *ds > 0.0 { 1.0 / *ds } else { 0.0 };
        for (o, &v) in out.iter_mut().zip(block) {
            // round() is half-away-from-zero, which is what roundf gives ggml.
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Output channels `first .. first + out.len()` for one quantized row.
fn channels(w: &[u8], aq: &[i8], ad: &[f32], out: &mut [f32], first: usize) {
    let row_bytes = ad.len() * Q8_BYTES;
    for (j, dst) in out.iter_mut().enumerate() {
        let row = &w[(first + j) * row_bytes..][..row_bytes];
        let mut acc = 0.0f32;
        let pairs = row.chunks_exact(Q8_BYTES).zip(aq.chunks_exact(Q8_ELEMS));
        for ((block, ablk), &da) in pairs.zip(ad) {
            let dw = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            // Both grids are symmetric with no zero point, so the block's
            // contribution is the plain integer dot times the two scales, with
            // no cross terms to correct for. Grouping the scales first is one
            // f32 rounding where `dot * da * dw` is two, and it is the order
            // ggml's `sumf += sumi * (d_a * d_w)` uses.
            acc += dot32(&block[2..], ablk) as f32 * (da * dw);
        }
        *dst = acc;
    }
}

/// `i8 x i8` over one block, accumulated in `i32`. The largest reachable
/// magnitude is `127 * 127 * 32 = 516_128`, so the integer part is exact and
/// only the rescale above rounds. Both operands are fixed-length arrays because
/// that is what lets LLVM emit `sdot.4s` here without intrinsics.
#[inline]
fn dot32(w: &[u8], a: &[i8]) -> i32 {
    let w: &[u8; Q8_ELEMS] = w.try_into().expect("32 quants per block");
    let a: &[i8; Q8_ELEMS] = a.try_into().expect("32 quants per block");
    w.iter()
        .zip(a)
        .map(|(&x, &y)| i32::from(x as i8) * i32::from(y))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{dequantize_into, DType};

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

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
        matmul_q8(a, w, &mut c, m, k, n);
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

    /// 2*256*2048 is exactly PAR_MIN_WORK, so the case above crosses into the
    /// rayon path. Only the split differs, and the split must not.
    #[test]
    fn the_parallel_split_is_bit_identical_to_the_serial_one() {
        let (m, k, n) = (2, 256, 2048);
        let (a, w) = (noise(m * k, 5), weights(n, k / 32, 9));
        let par = run(&a, &w, m, k, n);
        let mut ser = vec![f32::NAN; m * n];
        let (mut aq, mut ad) = (vec![0i8; k], vec![0.0f32; k / 32]);
        for (row, out) in a.chunks_exact(k).zip(ser.chunks_exact_mut(n)) {
            quantize_row(row, &mut aq, &mut ad);
            channels(&w, &aq, &ad, out, 0);
        }
        assert_eq!(par, ser);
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
        let mut ad = vec![0.0f32; k / 32];
        let mut q = vec![0i8; k];
        quantize_row(&aq, &mut q, &mut ad);
        let mut c = vec![0.0f32; n];
        channels(&w, &q, &ad, &mut c, 0);
        let row = rel_l2(&c, &want);

        // Observed 1.3e-2 against 4.4e-2. One outlier in 1024 wrecks 31
        // neighbours here and 1023 with a row-wide scale.
        assert!(row > 3.0 * block, "per-block {block}, per-row {row}");
    }
}
