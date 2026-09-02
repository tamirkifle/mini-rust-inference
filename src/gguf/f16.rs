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
