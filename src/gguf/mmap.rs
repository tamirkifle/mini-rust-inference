use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;

use super::Result;

/// The model file, mapped read-only. Every tensor downstream is a `&[u8]` into
/// these pages, so the mapping has to outlive all of them.
pub struct Mapping {
    mmap: Mmap,
}

impl Mapping {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: private read-only map. A writer truncating the file under us
        // would fault on access; nothing rewrites a model file after it is built.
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
