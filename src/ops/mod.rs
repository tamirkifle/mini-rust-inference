//! The kernels a transformer block runs, in one implementation each.

mod elementwise;
mod matmul;
mod rope;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};

pub use matmul::matmul;

pub use rope::RopeTable;
