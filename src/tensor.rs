//! Shapes over flat f32 buffers. Row-major and always contiguous, because the
//! forward pass only ever asks two things: which row of this weight, and read
//! these same numbers under different dims.

use std::fmt;

/// The only way shape work fails here: the dims and the buffer disagree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeError {
    dims: Vec<usize>,
    len: usize,
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shape {:?} needs {} elements, buffer has {}",
            self.dims,
            numel(&self.dims),
            self.len
        )
    }
}

impl std::error::Error for ShapeError {}

pub type Result<T> = std::result::Result<T, ShapeError>;

fn numel(dims: &[usize]) -> usize {
    dims.iter().product()
}

/// Row-major strides in elements: the last axis is 1, each earlier one is the
/// product of everything to its right.
pub fn strides(dims: &[usize]) -> Vec<usize> {
    let mut s = vec![1; dims.len()];
    for i in (1..dims.len()).rev() {
        s[i - 1] = s[i] * dims[i];
    }
    s
}
