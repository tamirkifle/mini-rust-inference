//! The kernels a transformer block runs, in one implementation each.

mod elementwise;
mod rope;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};

pub use rope::RopeTable;
