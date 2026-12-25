//! Four output channels at a time, in AVX2, and with VNNI where the CPU has it.
//!
//! The same sums in the same order as the scalar loop, so the same bits. x86
//! multiplies `u8` by `i8` only, so the sign of each weight moves over to its
//! activation: `|w| * (a * sign(w))`. Activations stay in -127..=127, which is
//! what keeps that negation from overflowing.

use std::arch::asm;
use std::arch::x86_64::*;

use super::matmul_q8::ActBlock;
use crate::gguf::Q8_BYTES;

/// # Safety
/// The CPU has AVX2 and F16C.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn four_avx2(w: &[u8], act: &[ActBlock]) -> [f32; 4] {
    // A pair of products is at most 2 * 128 * 127 = 32512, so the saturating
    // 16-bit add inside `maddubs` never saturates.
    four(w, act, |u, s| {
        _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1))
    })
}

/// # Safety
/// The CPU has AVX2, F16C, and AVX-512 VNNI with VL.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn four_vnni(w: &[u8], act: &[ActBlock]) -> [f32; 4] {
    four(w, act, |u, s| dpbusd(u, s))
}

/// Four products at a time straight into 32 bits. The intrinsic needs Rust
/// 1.89, and this crate builds on 1.85, where a closure does not have the CPU
/// features of the function around it either.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dpbusd(u: __m256i, s: __m256i) -> __m256i {
    let mut acc = _mm256_setzero_si256();
    asm!(
        "vpdpbusd {acc}, {u}, {s}",
        acc = inout(ymm_reg) acc, u = in(ymm_reg) u, s = in(ymm_reg) s,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// `dot(|w|, a * sign(w))` leaves eight partial sums of one block.
#[inline(always)]
unsafe fn four(w: &[u8], act: &[ActBlock], dot: impl Fn(__m256i, __m256i) -> __m256i) -> [f32; 4] {
    let row = act.len() * Q8_BYTES;
    // Every pointer below stays inside these four rows.
    assert_eq!(w.len(), 4 * row);
    let mut acc = _mm_setzero_ps();
    for (b, a) in act.iter().enumerate() {
        let aq = _mm256_loadu_si256(a.q.as_ptr().cast());
        let block = |j: usize| w.as_ptr().add(j * row + b * Q8_BYTES);
        let dot = |j: usize| {
            // The same block of the next four rows. The hardware follows long
            // streams, and four short rows at once are not that: this is 1.25x
            // on a Sapphire Rapids core. On an M1 the same hint lost.
            _mm_prefetch::<_MM_HINT_T0>(block(j).wrapping_add(4 * row).cast());
            let q = _mm256_loadu_si256(block(j).add(2).cast());
            dot(_mm256_sign_epi8(q, q), _mm256_sign_epi8(aq, q))
        };
        let sums = _mm256_hadd_epi32(
            _mm256_hadd_epi32(dot(0), dot(1)),
            _mm256_hadd_epi32(dot(2), dot(3)),
        );
        let sums = _mm_add_epi32(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        let half = |j: usize| block(j).cast::<u16>().read_unaligned();
        let half = [half(0), half(1), half(2), half(3)];
        let scale = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(half.as_ptr().cast())),
            _mm_set1_ps(a.d),
        );
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(sums), scale));
    }
    let mut out = [0.0; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}
