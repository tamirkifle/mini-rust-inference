use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;

use super::Result;

/// The model file, mapped read-only for the life of the process.
///
/// Nothing downstream owns its weights; a tensor is a `&[u8]` into these pages.
/// So this value has to outlive every slice taken out of it, which is why it is
/// a struct that derefs rather than a function returning bytes.
pub struct Mapping {
    mmap: Mmap,
}

impl Mapping {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the map is private and read-only. Another process truncating
        // the file under us would fault on access; a model file is not
        // something this crate or llama.cpp writes to after it is built.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self { mmap })
    }
}

impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.mmap
    }
}
