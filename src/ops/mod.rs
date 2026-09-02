//! The kernels a transformer block runs, in one implementation each.

mod elementwise;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};
