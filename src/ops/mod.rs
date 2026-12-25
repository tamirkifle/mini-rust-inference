//! The kernels a transformer block runs, in one implementation each.

mod elementwise;
mod matmul;
mod matmul_q8;
mod rope;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};

pub use matmul::matmul_nt;
pub use matmul_q8::{matmul_q8, ActRow};

pub use rope::RopeTable;
