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
