//! The kernels a transformer block runs, in one implementation each.

mod elementwise;
mod exec;
mod half;
mod matmul_f32;
mod matmul_q8;
#[cfg(target_arch = "aarch64")]
mod q8_neon;
mod rope;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};

pub(crate) use half::{axpy_half, dot_half, narrow};

pub use exec::{matmul, split_products, Exec, Weight};

pub use rope::RopeTable;
