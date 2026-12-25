//! Reader for the GGUF container: header, metadata, tensor table, then the
//! weight blob. Everything is read through an mmap and never copied.

mod dequant;
mod f16;
mod header;
mod metadata;
mod mmap;
mod tensor;

pub use dequant::{dequantize, dequantize_into, tensor_bytes};
pub(crate) use dequant::{Q8_BYTES, Q8_ELEMS};
pub use f16::{f16_to_f32, f32_to_f16};
pub use header::{Cursor, Header};
pub use metadata::{Metadata, Value};
pub use mmap::Mapping;
pub use tensor::{DType, TensorInfo, TensorTable};

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    Truncated {
        want: usize,
        have: usize,
    },
    UnknownType(u32),
    NestedArray,
    NotUtf8,
    MissingKey(&'static str),
    VocabMismatch {
        tokens: usize,
        scores: usize,
    },
    UnknownDtype {
        id: u32,
        tensor: String,
    },
    TensorRange {
        tensor: String,
        file_len: u64,
    },
    NotLlama(String),
    BadConfig(&'static str),
    MissingTensor(String),
    Shape {
        tensor: String,
        want: Vec<u64>,
        got: Vec<u64>,
    },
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
            Error::MissingKey(k) => write!(f, "metadata key {k} is missing"),
            Error::VocabMismatch { tokens, scores } => {
                write!(f, "{tokens} tokens but {scores} scores")
            }
            Error::UnknownDtype { id, tensor } => {
                write!(
                    f,
                    "tensor {tensor} has dtype {id}, which is not F32, F16 or Q8_0"
                )
            }
            Error::TensorRange { tensor, file_len } => {
                write!(
                    f,
                    "tensor {tensor} runs past the end of the {file_len}-byte file"
                )
            }
            Error::NotLlama(arch) => write!(f, "architecture {arch} is not llama"),
            Error::BadConfig(why) => write!(f, "{why}"),
            Error::MissingTensor(name) => write!(f, "the model has no tensor {name}"),
            Error::Shape { tensor, want, got } => {
                write!(
                    f,
                    "tensor {tensor} is {got:?}, but the config wants {want:?}"
                )
            }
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
