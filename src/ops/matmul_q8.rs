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
