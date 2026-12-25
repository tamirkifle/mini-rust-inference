//! W8A8 GEMM against Q8_0 weights read straight out of the mapping.

use crate::gguf::{f16_to_f32, Q8_BYTES, Q8_ELEMS};
use crate::threads::Team;

/// 32 activations as Q8_0 stores them, with the scale already an `f32`.
#[derive(Clone, Copy, Default)]
pub(crate) struct ActBlock {
    pub(super) d: f32,
    pub(super) q: [i8; Q8_ELEMS],
}

/// Channels `j .. j + 4` for one quantized row, from their four weight rows.
/// The same bits as `dot` on each of them.
type Four = unsafe fn(&[u8], &[ActBlock]) -> [f32; 4];

/// The kernel for this CPU, if there is one better than `dot`.
fn four() -> Option<Four> {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return Some(super::q8_neon::four);
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        if has!("avx2") && has!("f16c") {
            let vnni = has!("avx512vnni") && has!("avx512vl");
            return Some(if vnni {
                super::q8_x86::four_vnni
            } else {
                super::q8_x86::four_avx2
            });
        }
    }
    None
}

pub(super) fn check(w: &[u8], k: usize, n: usize) {
    assert_eq!(k % Q8_ELEMS, 0, "k={k} is not whole Q8_0 blocks");
    let bytes = n * k / Q8_ELEMS * Q8_BYTES;
    assert_eq!(w.len(), bytes, "w is not {n}x{k} of Q8_0");
}

/// Every `k`-wide row of `a` into `act`, `k / 32` blocks each.
pub(super) fn quantize(team: &mut Team, a: &[f32], k: usize, act: &mut Vec<ActBlock>) {
    act.resize(a.len() / Q8_ELEMS, ActBlock::default());
    // One row per piece, which leaves the single row of a decode step on this
    // thread. That is 24 blocks or 176, a few microseconds.
    let none = &mut vec![(); team.width()];
    team.split(act, (k / Q8_ELEMS).max(1), none, |at, out, _| {
        quantize_row(&a[at * Q8_ELEMS..][..k], out)
    });
}

/// The largest `f32` under one half: 0.5 itself would round 0.49999997 up.
const HALF: f32 = 0.499_999_97;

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
            // `f32::round` for every value here, but on x86-64 without SSE4.1
            // that is a call into libm for each element.
            let v = v * inv;
            *o = (v + HALF.copysign(v)).clamp(-127.0, 127.0) as i8;
        }
    }
}

/// One piece of a product, as `split_products` cuts them. The weight row is the
/// outer loop, so a piece of several rows reads it from memory once.
pub(super) fn channels(
    w: &[u8],
    act: &[ActBlock],
    k: usize,
    row: usize,
    first: usize,
    out: &mut [f32],
    n: usize,
) {
    let nb = k / Q8_ELEMS;
    let (width, bytes) = (n.min(out.len()), nb * Q8_BYTES);
    let weights = |j: usize, rows: usize| &w[(first + j) * bytes..][..rows * bytes];
    let act = |i: usize| &act[(row + i) * nb..][..nb];
    let mut j = 0;
    if let Some(four) = four() {
        while j + 4 <= width {
            for (i, dst) in out.chunks_mut(n).enumerate() {
                // SAFETY: `four` returned it for this CPU.
                let y = unsafe { four(weights(j, 4), act(i)) };
                dst[j..j + 4].copy_from_slice(&y);
            }
            j += 4;
        }
    }
    for j in j..width {
        for (i, dst) in out.chunks_mut(n).enumerate() {
            dst[j] = dot(weights(j, 1), act(i));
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
    use crate::ops::{matmul, Exec, Weight};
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
        matmul(&mut Exec::new(4, 0), a, m, k, [(Weight::Q8(w), &mut c)]);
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
                channels(&w, &act, k, 0, 0, out, n);
            }
            assert_eq!(par, ser, "{m}x{k}x{n}");
        }
    }

    /// Every weight byte there is, -128 too, against every sign of activation,
    /// and scales from subnormal to large.
    #[test]
    fn the_simd_kernel_matches_the_scalar_one_bit_for_bit() {
        let Some(four) = four() else { return };
        let nb = 24;
        let mut w = weights(4, nb, 77);
        for (b, block) in w.chunks_exact_mut(Q8_BYTES).enumerate() {
            let d = [0x0001u16, 0x0400, 0x2e66, 0x3c00, 0x7bff][b % 5];
            block[..2].copy_from_slice(&d.to_le_bytes());
            block[2 + b % 32] = 0x80;
        }
        let mut act = vec![ActBlock::default(); nb];
        quantize_row(&noise(nb * Q8_ELEMS, 3), &mut act);
        for (b, a) in act.iter_mut().enumerate() {
            a.q[b % 32] = if b % 2 == 0 { 127 } else { -127 };
        }
        // SAFETY: `four` returned it for this CPU.
        let got = unsafe { four(&w, &act) };
        for (row, got) in w.chunks_exact(nb * Q8_BYTES).zip(got) {
            assert_eq!(got.to_bits(), dot(row, &act).to_bits());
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
        channels(&w, &act, k, 0, 0, &mut c, n);
        let row = rel_l2(&c, &want);

        // Observed 1.3e-2 against 4.4e-2. One outlier in 1024 wrecks 31
        // neighbours here and 1023 with a row-wide scale.
        assert!(row > 3.0 * block, "per-block {block}, per-row {row}");
    }
}
