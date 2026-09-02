use super::metadata::read_str;
use super::{Cursor, Error, Metadata, Result};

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

/// The tensor table plus the boundary its offsets are measured from.
pub struct TensorTable {
    tensors: Vec<TensorInfo>,
    data_start: u64,
}

impl TensorTable {
    /// `cur` must sit just past the metadata block. Every entry is a name, an
    /// `n_dims`, that many `u64` dims, a `u32` dtype and a `u64` offset.
    pub fn parse(cur: &mut Cursor<'_>, count: u64, meta: &Metadata) -> Result<Self> {
        let mut tensors = Vec::new();
        for _ in 0..count {
            let name = read_str(cur)?;
            let n_dims = cur.u32()?;
            // Pushed one at a time on purpose. A corrupt n_dims would otherwise
            // reserve 32 GiB before the first read ran off the end of the file.
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let id = cur.u32()?;
            let dtype = DType::from_id(id).ok_or_else(|| Error::UnknownDtype {
                id,
                tensor: name.clone(),
            })?;
            let offset = cur.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        // Data begins at the first alignment boundary after the table. The key is
        // absent from all three files in models/, and 32 is what ggml writes then.
        // Get this wrong and every weight shifts by a few bytes, which loads
        // without complaint and generates noise.
        let align = meta.u32("general.alignment").unwrap_or(32).max(1);
        let data_start = (cur.pos() as u64).next_multiple_of(u64::from(align));

        let file_len = (cur.pos() + cur.remaining()) as u64;
        for t in &mut tensors {
            let end = t
                .offset
                .checked_add(data_start)
                .and_then(|abs| abs.checked_add(t.byte_len()));
            match end {
                Some(end) if end <= file_len => t.offset += data_start,
                _ => {
                    return Err(Error::TensorRange {
                        tensor: t.name.clone(),
                        file_len,
                    })
                }
            }
        }
        Ok(Self {
            tensors,
            data_start,
        })
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &TensorInfo> {
        self.tensors.iter()
    }
}
