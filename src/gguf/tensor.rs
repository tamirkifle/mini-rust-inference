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
#[derive(Debug)]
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

#[cfg(test)]
mod tests {
    use super::*;

    fn gstr(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    fn entry(name: &str, dims: &[u64], id: u32, offset: u64) -> Vec<u8> {
        let mut v = gstr(name);
        v.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        dims.iter()
            .for_each(|d| v.extend_from_slice(&d.to_le_bytes()));
        v.extend_from_slice(&id.to_le_bytes());
        v.extend_from_slice(&offset.to_le_bytes());
        v
    }

    fn no_meta() -> Metadata {
        Metadata::parse(&mut Cursor::new(&[]), 0).unwrap()
    }

    fn aligned_meta(align: u32) -> Metadata {
        let mut v = gstr("general.alignment");
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(&align.to_le_bytes());
        Metadata::parse(&mut Cursor::new(&v), 1).unwrap()
    }

    /// Pads `body` out to `total` bytes so the range check has a file to run past.
    fn parse(body: &[u8], total: usize, count: u64, meta: &Metadata) -> Result<TensorTable> {
        let mut file = body.to_vec();
        file.resize(total.max(body.len()), 0);
        TensorTable::parse(&mut Cursor::new(&file), count, meta)
    }

    fn info(dims: &[u64], dtype: DType) -> TensorInfo {
        TensorInfo {
            name: "w".into(),
            dims: dims.to_vec(),
            dtype,
            offset: 0,
        }
    }

    #[test]
    fn byte_length_follows_the_block_layout() {
        assert_eq!(info(&[100], DType::F32).byte_len(), 400);
        assert_eq!(info(&[100], DType::F16).byte_len(), 200);
        // 192 elements is 6 blocks of 32, and a block is 2 bytes of scale plus
        // 32 of quants.
        assert_eq!(info(&[64, 3], DType::Q8_0).byte_len(), 6 * 34);
        assert_eq!(info(&[2048, 32000], DType::Q8_0).byte_len(), 69_632_000);
    }

    #[test]
    fn offsets_come_back_absolute() {
        let mut body = entry("a", &[32], 8, 0);
        body.extend(entry("b", &[8], 0, 64));
        // Each entry is 33 bytes, so the data section starts at the 96 boundary.
        let table = parse(&body, 4096, 2, &no_meta()).unwrap();
        assert_eq!(table.data_start(), 96);
        assert_eq!(table.get("a").unwrap().offset, 96);
        assert_eq!(table.get("b").unwrap().offset, 160);
        assert!(table.get("c").is_none());
    }

    #[test]
    fn the_alignment_key_moves_the_data_section() {
        let body = entry("a", &[32], 8, 0);
        let table = parse(&body, 4096, 1, &aligned_meta(256)).unwrap();
        assert_eq!(table.data_start(), 256);
        assert_eq!(table.get("a").unwrap().offset, 256);
    }

    #[test]
    fn a_tensor_running_past_the_end_is_rejected() {
        let body = entry("big", &[1024], 0, 0);
        // The one entry is 35 bytes, so data starts at 64 and 4096 bytes of F32
        // need the file to reach 4160.
        assert!(parse(&body, 4160, 1, &no_meta()).is_ok());
        match parse(&body, 4159, 1, &no_meta()) {
            Err(Error::TensorRange { tensor, .. }) => assert_eq!(tensor, "big"),
            other => panic!("expected TensorRange, got {other:?}"),
        }
    }

    #[test]
    fn an_offset_near_u64_max_does_not_wrap() {
        let body = entry("w", &[8], 0, u64::MAX - 8);
        assert!(matches!(
            parse(&body, 4096, 1, &no_meta()),
            Err(Error::TensorRange { .. })
        ));
    }

    #[test]
    fn q4_k_is_named_in_the_error() {
        let body = entry("blk.0.ffn_down.weight", &[256, 256], 12, 0);
        match parse(&body, 4096, 1, &no_meta()) {
            Err(Error::UnknownDtype { id, tensor }) => {
                assert_eq!(id, 12);
                assert_eq!(tensor, "blk.0.ffn_down.weight");
            }
            other => panic!("expected UnknownDtype, got {other:?}"),
        }
    }
}
