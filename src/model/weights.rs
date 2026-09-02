use super::Config;
use crate::gguf::{
    dequantize, dequantize_into, tensor_bytes, DType, Error, Metadata, Result, TensorInfo,
    TensorTable, Q8_BYTES, Q8_ELEMS,
};
use crate::ops::{matmul_nt, matmul_q8};

/// One projection, held the way the file holds it: `ne[0]` is the input width,
/// so `[2048, 5632]` on disk is 5632 outputs of 2048 inputs each and every
/// multiply against it is an NT.
pub struct Linear<'a> {
    pub k_in: usize,
    pub n_out: usize,
    data: Data<'a>,
}

enum Data<'a> {
    /// Blocks borrowed from the mapping. Dequantizing these at load is what
    /// took TinyLlama to a 5.5 GB peak in the old repo.
    Q8(&'a [u8]),
    F32(Vec<f32>),
}

impl<'a> Linear<'a> {
    fn bind(
        table: &TensorTable,
        map: &'a [u8],
        name: &str,
        k_in: usize,
        n_out: usize,
    ) -> Result<Self> {
        let info = shaped(table, name, &[k_in as u64, n_out as u64])?;
        let data = match info.dtype {
            DType::Q8_0 => Data::Q8(tensor_bytes(info, map)?),
            DType::F32 | DType::F16 => Data::F32(dequantize(info, map)?),
        };
        Ok(Self { k_in, n_out, data })
    }

    /// `out[m, n_out] = a[m, k_in] @ Wᵀ`.
    pub fn forward(&self, a: &[f32], out: &mut [f32], m: usize) {
        match &self.data {
            Data::Q8(w) => matmul_q8(a, w, out, m, self.k_in, self.n_out),
            Data::F32(w) => matmul_nt(a, w, out, m, self.k_in, self.n_out),
        }
    }

    /// Output row `r` into `dst`, which for `token_embd` is the embedding of
    /// token `r`. One row of Q8_0 is `k_in / 32` whole blocks, so it decodes
    /// without touching its neighbours.
    pub fn row_into(&self, r: usize, dst: &mut [f32]) {
        match &self.data {
            Data::Q8(w) => {
                let span = self.k_in / Q8_ELEMS * Q8_BYTES;
                dequantize_into(DType::Q8_0, &w[r * span..(r + 1) * span], dst);
            }
            Data::F32(w) => dst.copy_from_slice(&w[r * self.k_in..(r + 1) * self.k_in]),
        }
    }
}

fn shaped<'t>(table: &'t TensorTable, name: &str, want: &[u64]) -> Result<&'t TensorInfo> {
    let info = table
        .get(name)
        .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    if info.dims != want {
        return Err(Error::Shape {
            tensor: name.to_string(),
            want: want.to_vec(),
            got: info.dims.clone(),
        });
    }
    Ok(info)
}
