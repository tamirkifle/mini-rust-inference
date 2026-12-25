//! Llama hyper-parameters and weight handles, read out of a mapped GGUF file.

mod clock;
mod config;
mod forward;
mod weights;

pub use clock::{Op, OpClock};
pub use config::Config;
pub use forward::Model;
pub use weights::{Layer, Linear, Weights};
