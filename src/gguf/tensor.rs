/// The three dtypes this engine reads, with their GGUF type ids. The rest of the
/// ggml table is deliberately missing: a Q4_K file should fail at load rather
/// than produce a plausible-looking tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q8_0,
}

impl DType {
    fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(DType::F32),
            1 => Some(DType::F16),
            8 => Some(DType::Q8_0),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::Q8_0 => "Q8_0",
        }
    }

    /// Elements per block and bytes per block. Q8_0 is `{ f16 d; i8 qs[32] }`,
    /// so 34 bytes carry 32 elements; the float types are one element per block.
    const fn block(self) -> (u64, u64) {
        match self {
            DType::F32 => (1, 4),
            DType::F16 => (1, 2),
            DType::Q8_0 => (32, 34),
        }
    }
}

/// One row of the tensor table. `offset` is absolute, measured from the start of
/// the file rather than from the data section, because every caller downstream
/// indexes the whole mapping.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: DType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn elems(&self) -> u64 {
        self.dims.iter().product()
    }

    /// GGUF writes dimensions fastest-varying first, so `dims[0]` is the input
    /// width of a weight matrix and the axis quantization blocks run along. ggml
    /// only writes a quantized tensor when `dims[0]` is a whole number of blocks,
    /// which is why the division below can never drop a partial one.
    pub fn byte_len(&self) -> u64 {
        let (per_block, bytes) = self.dtype.block();
        self.elems() / per_block * bytes
    }
}
