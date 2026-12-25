//! Attention's two loops against keys and values kept in half precision.
//!
//! The cache is what a long context reads: 59 MB per token on Llama-160M at 800
//! positions in f32, and half of that here. Rust 1.85 has no stable `f16`, so
//! the values are `u16` bits, and the conversion is one instruction per four of
//! them on aarch64 and per eight on x86 with F16C.

use super::matmul_f32::LANES;
use crate::gguf::{f16_to_f32, f32_to_f16};

#[cfg(target_arch = "aarch64")]
use std::arch::{aarch64::*, asm};
#[cfg(target_arch = "x86_64")]
use std::arch::{is_x86_feature_detected as has, x86_64::*};

type Halves = [u16; LANES];
type Singles = [f32; LANES];

/// `src` in half precision, rounded to the nearest and ties to even.
pub(crate) fn narrow(dst: &mut [u16], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32_to_f16(s);
    }
}

/// `sum(x[p] * y[p])` in `LANES` chains, like the f32 kernel's.
pub(crate) fn dot_half(x: &[f32], y: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    return dot_with(x, y, fcvtl);
    #[cfg(target_arch = "x86_64")]
    if has!("f16c") {
        // SAFETY: just checked, and F16C implies AVX.
        return unsafe { dot_f16c(x, y) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_with(x, y, |h| h.map(f16_to_f32))
}

/// `acc += s * x`.
pub(crate) fn axpy_half(acc: &mut [f32], x: &[u16], s: f32) {
    #[cfg(target_arch = "aarch64")]
    return axpy_with(acc, x, s, fcvtl);
    #[cfg(target_arch = "x86_64")]
    if has!("f16c") {
        // SAFETY: as in `dot_half`.
        return unsafe { axpy_f16c(acc, x, s) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    axpy_with(acc, x, s, |h| h.map(f16_to_f32))
}

#[inline(always)]
fn dot_with(x: &[f32], y: &[u16], widen: impl Fn(&Halves) -> Singles) -> f32 {
    let (xs, ys) = (x.chunks_exact(LANES), y.chunks_exact(LANES));
    let tail = xs.remainder().iter().zip(ys.remainder());
    let tail: f32 = tail.map(|(&x, &y)| x * f16_to_f32(y)).sum();
    let mut acc = [0.0f32; LANES];
    for (x, y) in xs.zip(ys) {
        let y = widen(y.try_into().unwrap());
        for l in 0..LANES {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[inline(always)]
fn axpy_with(acc: &mut [f32], x: &[u16], s: f32, widen: impl Fn(&Halves) -> Singles) {
    let xs = x.chunks_exact(LANES);
    let (body, tail) = acc.split_at_mut(x.len() - xs.remainder().len());
    for (a, &x) in tail.iter_mut().zip(xs.remainder()) {
        *a += s * f16_to_f32(x);
    }
    for (a, x) in body.chunks_exact_mut(LANES).zip(xs) {
        let x = widen(x.try_into().unwrap());
        for l in 0..LANES {
            a[l] += s * x[l];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fcvtl(h: &Halves) -> Singles {
    let (lo, hi): (float32x4_t, float32x4_t);
    // SAFETY: both instructions are in every aarch64 CPU, `h` is eight values,
    // and two vectors of four `f32` are eight `f32`.
    unsafe {
        asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            lo = out(vreg) lo, hi = lateout(vreg) hi, h = in(vreg) vld1q_u16(h.as_ptr()),
            options(pure, nomem, nostack, preserves_flags),
        );
        std::mem::transmute([lo, hi])
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn dot_f16c(x: &[f32], y: &[u16]) -> f32 {
    dot_with(x, y, |h| unsafe {
        std::mem::transmute(_mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast())))
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn axpy_f16c(acc: &mut [f32], x: &[u16], s: f32) {
    axpy_with(acc, x, s, |h| unsafe {
        std::mem::transmute(_mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast())))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::noise;

    /// The instruction and the bit arithmetic must agree on every value, or a
    /// cache would mean something else on another machine. 67 has a tail.
    #[test]
    fn the_fast_conversion_reads_what_the_slow_one_does() {
        for start in (0..=u16::MAX).step_by(67) {
            let y: Vec<u16> = (0..67)
                .map(|i| start.wrapping_add(i))
                .map(|h| if h & 0x7c00 == 0x7c00 { 0x3c00 } else { h })
                .collect();
            let x = noise(67, u32::from(start));
            let mut got = vec![0.5; 67];
            axpy_half(&mut got, &y, 0.25);
            let mut want = vec![0.5; 67];
            axpy_with(&mut want, &y, 0.25, |h| h.map(f16_to_f32));
            assert_eq!(got, want);
            assert_eq!(dot_half(&x, &y), dot_with(&x, &y, |h| h.map(f16_to_f32)));
        }
    }
}
