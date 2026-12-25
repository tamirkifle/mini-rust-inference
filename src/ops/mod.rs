//! The kernels a transformer block runs, in one implementation each.

/// Pieces per thread in one split. With one each, everybody waits for whichever
/// core got interrupted or was slow to begin with.
const CHUNKS_PER_THREAD: usize = 4;

mod elementwise;
mod exec;
mod matmul;
mod matmul_q8;
mod rope;

pub use elementwise::{rmsnorm, silu, softmax, swiglu};

pub use exec::Exec;

pub use matmul::matmul_nt;
pub use matmul_q8::matmul_q8;

pub use rope::RopeTable;
