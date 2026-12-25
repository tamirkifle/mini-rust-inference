//! The kernels a transformer block runs, in one implementation each.

mod elementwise;
mod exec;
mod matmul_f32;
mod matmul_q8;
mod rope;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};

pub use exec::{matmul, split_products, Exec, Weight};

pub use rope::RopeTable;
