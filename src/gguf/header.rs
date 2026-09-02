use super::{Error, Result};

/// A read position in the mapped file.
///
/// Every read is bounds-checked here so that no caller further down has to
/// remember to do it. Lengths in GGUF come out of the file itself, so a corrupt
/// one has to fail as `Truncated` rather than index past the mapping.
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        // Checked: a bogus 64-bit length from the file would otherwise wrap the
        // add and land back inside the mapping.
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let end = end.ok_or(Error::Truncated {
            want: n,
            have: self.data.len() - self.pos,
        })?;
        let bytes = &self.data[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Magic, version, and the two counts. 24 bytes, fixed, so the metadata block
/// always starts at offset 24.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
}

impl Header {
    pub fn parse(cur: &mut Cursor<'_>) -> Result<Self> {
        let magic: [u8; 4] = cur.take(4)?.try_into().unwrap();
        if &magic != b"GGUF" {
            return Err(Error::BadMagic(magic));
        }
        let version = cur.u32()?;
        // v1 wrote 32-bit counts and v2 changed the string encoding under them.
        // llama.cpp has emitted v3 since late 2023; supporting the older two
        // means two more parse paths that no file in models/ exercises.
        if version != 3 {
            return Err(Error::UnsupportedVersion(version));
        }
        Ok(Self {
            version,
            tensor_count: cur.u64()?,
            metadata_count: cur.u64()?,
        })
    }
}
