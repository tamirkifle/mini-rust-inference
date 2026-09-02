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

/// Start and width of the run `index` selects, where `index` names every axis
/// but the last. `None` on any out-of-range axis, so a bad index is caught in
/// release too and not just by a debug assertion.
fn row_span(dims: &[usize], index: &[usize]) -> Option<(usize, usize)> {
    if dims.is_empty() || index.len() + 1 != dims.len() {
        return None;
    }
    let mut row = 0;
    for (axis, &i) in index.iter().enumerate() {
        if i >= dims[axis] {
            return None;
        }
        row = row * dims[axis] + i;
    }
    let width = dims[dims.len() - 1];
    Some((row * width, width))
}

/// A borrowed buffer plus the dims to read it under.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    data: &'a [f32],
    dims: &'a [usize],
}

impl<'a> TensorView<'a> {
    pub fn new(data: &'a [f32], dims: &'a [usize]) -> Result<Self> {
        if numel(dims) != data.len() {
            return Err(ShapeError {
                dims: dims.to_vec(),
                len: data.len(),
            });
        }
        Ok(Self { data, dims })
    }

    pub fn dims(&self) -> &'a [usize] {
        self.dims
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &'a [f32] {
        self.data
    }

    /// The contiguous run along the last axis at `index`.
    pub fn row(&self, index: &[usize]) -> Option<&'a [f32]> {
        let (start, width) = row_span(self.dims, index)?;
        self.data.get(start..start + width)
    }

    pub fn get(&self, index: &[usize]) -> Option<f32> {
        let (last, lead) = index.split_last()?;
        self.row(lead)?.get(*last).copied()
    }
}

/// An owned buffer with dims. Activations and the KV cache live in these; the
/// weights stay in the mapping and are read as views.
#[derive(Debug, Clone)]
pub struct Tensor {
    data: Vec<f32>,
    dims: Vec<usize>,
}

impl Tensor {
    pub fn new(data: Vec<f32>, dims: Vec<usize>) -> Result<Self> {
        if numel(&dims) != data.len() {
            let len = data.len();
            return Err(ShapeError { dims, len });
        }
        Ok(Self { data, dims })
    }

    pub fn zeros(dims: Vec<usize>) -> Self {
        Self {
            data: vec![0.0; numel(&dims)],
            dims,
        }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            data: &self.data,
            dims: &self.dims,
        }
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn row(&self, index: &[usize]) -> Option<&[f32]> {
        self.view().row(index)
    }

    pub fn row_mut(&mut self, index: &[usize]) -> Option<&mut [f32]> {
        let (start, width) = row_span(&self.dims, index)?;
        self.data.get_mut(start..start + width)
    }

    /// New dims over the same buffer. Element order never moves, so [4, 8] to
    /// [4, 2, 4] splits each row in place rather than transposing anything.
    pub fn reshape(&mut self, dims: Vec<usize>) -> Result<()> {
        if numel(&dims) != self.data.len() {
            let len = self.data.len();
            return Err(ShapeError { dims, len });
        }
        self.dims = dims;
        Ok(())
    }
}
