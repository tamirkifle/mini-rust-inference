//! Reader for the GGUF container: header, metadata, tensor table, then the
//! weight blob. Everything is read through an mmap and never copied.

mod header;
mod metadata;
mod mmap;

pub use header::{Cursor, Header};
pub use metadata::{Metadata, Value};
pub use mmap::Mapping;

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    Truncated { want: usize, have: usize },
    UnknownType(u32),
    NestedArray,
    NotUtf8,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::BadMagic(m) => write!(f, "not a GGUF file (magic {m:02x?})"),
            Error::UnsupportedVersion(v) => write!(f, "GGUF version {v} is not supported"),
            Error::Truncated { want, have } => {
                write!(f, "file ends early: wanted {want} bytes, have {have}")
            }
            Error::UnknownType(t) => write!(f, "metadata value type {t} is not in the GGUF spec"),
            Error::NestedArray => write!(f, "nested arrays are not read"),
            Error::NotUtf8 => write!(f, "metadata string is not UTF-8"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
