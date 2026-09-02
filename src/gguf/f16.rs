/// IEEE 754 half to single, by bit manipulation. No lookup table: the caller
/// walks an mmapped tensor once, so a 256 KiB table would cost more in misses
/// than the branch costs.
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
        // A signalling NaN comes out quiet, matching the F16C instruction and
        // numpy's cast. The payload rides along in the low bits either way.
        0x1f if mant != 0 => 0x7fc0_0000 | (mant << 13),
        0x1f => 0x7f80_0000,
        _ => ((u32::from(exp) + 112) << 23) | (mant << 13),
    };

    f32::from_bits(sign | body)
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
