/// IEEE 754 half to single. A 64K lookup table would be one cache miss per
/// element on a tensor read exactly once, so this branches instead.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = u32::from(bits & 0x03ff);

    let body = match exp {
        0 if mant == 0 => 0,
        0 => {
            // Subnormal. There is no implicit leading 1, so the value is just
            // mant * 2^-24. Renormalise by promoting the highest set bit (index
            // k, 0..=9) into the hidden position: that scales the mantissa by
            // 2^(23-k), and the exponent field pays it back as 127 - 24 + k.
            let k = 31 - mant.leading_zeros();
            ((k + 103) << 23) | ((mant << (23 - k)) & 0x007f_ffff)
        }
        // Signalling NaN comes out quiet, as F16C and numpy both do it.
        0x1f if mant != 0 => 0x7fc0_0000 | (mant << 13),
        0x1f => 0x7f80_0000,
        _ => ((u32::from(exp) + 112) << 23) | (mant << 13),
    };

    f32::from_bits(sign | body)
}

/// IEEE 754 single to half, to the nearest and ties to even. Both ranges are
/// computed and one is picked, so a loop over this turns into vector code.
pub fn f32_to_f16(v: f32) -> u16 {
    let mag = v.abs().to_bits();
    // 13 bits go. Adding just under half of them, plus one if the bit that
    // stays is odd, carries exactly when the value has to round up.
    let normal = (mag + 0x0fff + ((mag >> 13) & 1)).wrapping_sub(112 << 23);
    // One step of f32 at 0.5 is 2^-24, which is one step of a subnormal half,
    // so this add rounds to the right place by itself.
    let small = (v.abs() + 0.5).to_bits().wrapping_sub(0.5f32.to_bits());
    let body = if mag < 113 << 23 {
        small
    } else if mag >= 0x477f_f000 {
        0x7c00 | u32::from(mag > 0x7f80_0000) << 9
    } else {
        normal >> 13
    };
    (body | (v.to_bits() >> 16) & 0x8000) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (half bits, expected single bits). Produced by numpy, not by this file:
    ///     np.frombuffer(struct.pack("<H", b), np.float16)[0].astype(np.float32)
    const GOLDEN: [(u16, u32); 16] = [
        (0x0000, 0x0000_0000), // 0
        (0x8000, 0x8000_0000), // -0
        (0x0001, 0x3380_0000), // smallest subnormal, 5.96e-8
        (0x8001, 0xb380_0000),
        (0x03ff, 0x387f_c000), // largest subnormal
        (0x0400, 0x3880_0000), // smallest normal, one bit above it
        (0x3555, 0x3eaa_a000), // 1/3, as near as F16 gets
        (0x3c00, 0x3f80_0000), // 1
        (0xbc00, 0xbf80_0000),
        (0x4900, 0x4120_0000), // 10
        (0x7bff, 0x477f_e000), // 65504, the largest finite F16
        (0xfbff, 0xc77f_e000),
        (0x7c00, 0x7f80_0000), // inf
        (0xfc00, 0xff80_0000),
        (0x7c01, 0x7fc0_2000), // signalling NaN, quieted, payload kept
        (0xfe00, 0xffc0_0000),
    ];

    /// (single bits, half bits), from Python's `struct.pack("<e", v)`. Most of
    /// them sit on a tie or on the edge between two ranges.
    const NARROWED: [(u32, u16); 18] = [
        (0x0000_0000, 0x0000), // 0
        (0x8000_0000, 0x8000), // -0
        (0x3f80_0000, 0x3c00), // 1
        (0xc120_0000, 0xc900), // -10
        (0x3eaa_aaab, 0x3555), // 1/3
        (0x3f80_1000, 0x3c00), // 1 and half a step: a tie, down to even
        (0x3f80_3000, 0x3c02), // the next tie, up to even
        (0x3f80_1001, 0x3c01), // just past the first tie
        (0x477f_efff, 0x7bff), // just under 65520
        (0x477f_f000, 0x7c00), // 65520, the first that rounds to inf
        (0x47c3_5000, 0x7c00), // 100000
        (0x3880_0000, 0x0400), // smallest normal
        (0x387f_ffff, 0x0400), // rounds up into the normals
        (0x387f_c000, 0x03ff), // largest subnormal
        (0x3380_0000, 0x0001), // smallest subnormal
        (0x3300_0000, 0x0000), // half of it: a tie, down to 0
        (0x3300_0001, 0x0001), // just past that tie
        (0x33c0_0000, 0x0002), // 1.5 of it: a tie, up to 2
    ];

    #[test]
    fn narrowing_rounds_to_even_at_every_edge() {
        for (single, want) in NARROWED {
            let got = f32_to_f16(f32::from_bits(single));
            assert_eq!(got, want, "0x{single:08x}: got 0x{got:04x}");
        }
        assert_eq!(f32_to_f16(f32::NAN), 0x7e00);
    }

    #[test]
    fn matches_numpy() {
        for (half, want) in GOLDEN {
            let got = f16_to_f32(half).to_bits();
            assert_eq!(
                got, want,
                "0x{half:04x}: got 0x{got:08x}, want 0x{want:08x}"
            );
        }
    }

    /// Every finite pattern against the format definition evaluated in f64.
    /// Slow and obvious, which is the point: it shares no arithmetic with the
    /// shifts above. Every F16 value is exact in F32, so the compare is exact.
    #[test]
    fn all_finite_patterns_match_the_definition() {
        for half in 0u16..=0xffff {
            let exp = (half >> 10) & 0x1f;
            if exp == 0x1f {
                continue;
            }
            let mant = f64::from(half & 0x03ff) / 1024.0;
            let mag = if exp == 0 {
                mant * 2f64.powi(-14)
            } else {
                (1.0 + mant) * 2f64.powi(i32::from(exp) - 15)
            };
            let want = if half & 0x8000 != 0 { -mag } else { mag } as f32;
            assert_eq!(f16_to_f32(half).to_bits(), want.to_bits(), "0x{half:04x}");
        }
    }

    #[test]
    fn nans_and_infinities_keep_their_payload() {
        for mant in 0u16..0x400 {
            for sign in [0u16, 0x8000] {
                let v = f16_to_f32(sign | 0x7c00 | mant);
                assert_eq!(v.is_sign_negative(), sign != 0);
                if mant == 0 {
                    assert!(v.is_infinite());
                } else {
                    // F16's top mantissa bit is its quiet flag and lands on
                    // F32's, so only the nine bits below it are payload.
                    assert!(v.is_nan());
                    assert_eq!(v.to_bits() & 0x0040_0000, 0x0040_0000);
                    assert_eq!((v.to_bits() >> 13) & 0x1ff, u32::from(mant & 0x1ff));
                }
            }
        }
    }
}
