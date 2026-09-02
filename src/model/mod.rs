//! Llama hyper-parameters and weight handles, read out of a mapped GGUF file.

mod config;
mod weights;

pub use config::Config;
pub use weights::{Layer, Linear, Weights};
