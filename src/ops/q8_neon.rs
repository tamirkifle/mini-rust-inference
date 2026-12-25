//! Four output channels at a time, in NEON.
//!
//! Lane `j` of `acc` is channel `j`, and it adds its blocks in the order the
//! scalar loop does, so the result is the same to the last bit. What gets
//! cheaper is everything around the dot products: one horizontal add and one
//! half-to-single conversion where the scalar loop needs four.

use std::arch::aarch64::*;
use std::arch::asm;

use super::matmul_q8::ActBlock;
use crate::gguf::Q8_BYTES;

/// Sixteen `i8` products, added four by four onto `acc`. The intrinsic for it
/// needs Rust 1.98, and this crate builds on 1.85.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// Four half-precision scales to single. Exact, so it matches `f16_to_f32`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn widen(half: uint16x4_t) -> float32x4_t {
    let out: float32x4_t;
    asm!(
        "fcvtl {out:v}.4s, {half:v}.4h",
        out = out(vreg) out, half = in(vreg) half,
        options(pure, nomem, nostack, preserves_flags),
    );
    out
}

/// # Safety
/// The CPU has `dotprod`.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn four(w: &[u8], act: &[ActBlock]) -> [f32; 4] {
    let row = act.len() * Q8_BYTES;
    // Every pointer below stays inside these four rows.
    assert_eq!(w.len(), 4 * row);
    let mut acc = vdupq_n_f32(0.0);
    for (b, a) in act.iter().enumerate() {
        let (a0, a1) = (vld1q_s8(a.q.as_ptr()), vld1q_s8(a.q.as_ptr().add(16)));
        let block = |j: usize| w.as_ptr().add(j * row + b * Q8_BYTES);
        let dot = |j: usize| {
            let q = block(j).add(2).cast::<i8>();
            sdot(
                sdot(vdupq_n_s32(0), vld1q_s8(q), a0),
                vld1q_s8(q.add(16)),
                a1,
            )
        };
        let sums = vpaddq_s32(vpaddq_s32(dot(0), dot(1)), vpaddq_s32(dot(2), dot(3)));
        let half = |j: usize| block(j).cast::<u16>().read_unaligned();
        let half = [half(0), half(1), half(2), half(3)];
        let scale = vmulq_n_f32(widen(vld1_u16(half.as_ptr())), a.d);
        acc = vaddq_f32(acc, vmulq_f32(vcvtq_f32_s32(sums), scale));
    }
    let mut out = [0.0; 4];
    vst1q_f32(out.as_mut_ptr(), acc);
    out
}
