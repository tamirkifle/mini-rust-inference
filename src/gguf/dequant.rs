use super::{f16_to_f32, DType, Error, Result, TensorInfo};

/// ggml's `block_q8_0` is `{ ggml_half d; int8_t qs[32]; }`, so 34 bytes for 32
/// values, with blocks laid consecutively along ne[0]. Element `i` of a block is
/// `qs[i] * d`, with `d` widened to f32 before the multiply.
pub(crate) const Q8_ELEMS: usize = 32;
pub(crate) const Q8_BYTES: usize = 34;

pub fn tensor_bytes<'a>(info: &TensorInfo, map: &'a [u8]) -> Result<&'a [u8]> {
    let start = info.offset as usize;
    let end = start + info.byte_len() as usize;
    map.get(start..end).ok_or_else(|| Error::TensorRange {
        tensor: info.name.clone(),
        file_len: map.len() as u64,
    })
}

/// The whole tensor in ggml element order: ne[0] varies fastest, so row `r` of a
/// weight matrix lands at `out[r * dims[0]..]`.
pub fn dequantize(info: &TensorInfo, map: &[u8]) -> Result<Vec<f32>> {
    let src = tensor_bytes(info, map)?;
    let mut out = vec![0.0; info.elems() as usize];
    dequantize_into(info.dtype, src, &mut out);
    Ok(out)
}

/// `src` must hold exactly `out.len()` elements of `dtype`. A short `src` leaves
/// the tail of `out` untouched rather than panicking, so the assertion below is
/// what catches a bad slice. It stays a real `assert_eq!`: it runs once per
/// tensor at load and once per row in `row_into`, never per element, and a
/// release build with it compiled out would silently return zeros.
pub fn dequantize_into(dtype: DType, src: &[u8], out: &mut [f32]) {
    assert_eq!(src.len() as u64, dtype.byte_len(out.len() as u64));
    match dtype {
        DType::F32 => {
            for (v, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        DType::F16 => {
            for (v, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *v = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        DType::Q8_0 => q8_0(src, out),
    }
}

fn q8_0(src: &[u8], out: &mut [f32]) {
    for (block, vals) in src.chunks_exact(Q8_BYTES).zip(out.chunks_mut(Q8_ELEMS)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (v, &q) in vals.iter_mut().zip(&block[2..]) {
            *v = f32::from(q as i8) * d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The float paths have no golden file behind them, so what is worth
    /// pinning is the byte order: a big-endian read of these turns 1.0 into a
    /// denormal and -2.0 into a NaN, and neither would look wrong in a tensor.
    #[test]
    fn floats_are_read_little_endian() {
        let mut out = [0.0f32; 2];
        dequantize_into(DType::F32, &[0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0], &mut out);
        assert_eq!(out, [1.0, -2.0]);
        dequantize_into(DType::F16, &[0x00, 0x3c, 0x00, 0xc0], &mut out);
        assert_eq!(out, [1.0, -2.0]);
    }
}
