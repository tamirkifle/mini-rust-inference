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

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(dims: &[usize]) -> Tensor {
        let n = numel(dims);
        Tensor::new((0..n).map(|i| i as f32).collect(), dims.to_vec()).unwrap()
    }

    #[test]
    fn strides_are_products_of_the_axes_to_the_right() {
        assert_eq!(strides(&[7]), [1]);
        assert_eq!(strides(&[2, 3]), [3, 1]);
        assert_eq!(strides(&[2, 3, 4]), [12, 4, 1]);
        assert_eq!(strides(&[5, 2, 3, 4]), [24, 12, 4, 1]);
        assert!(strides(&[]).is_empty());
    }

    #[test]
    fn index_matches_the_stride_sum() {
        let t = ramp(&[5, 2, 3, 4]);
        let s = strides(t.dims());
        for i in 0..5 {
            for j in 0..2 {
                for k in 0..3 {
                    for l in 0..4 {
                        let flat = i * s[0] + j * s[1] + k * s[2] + l * s[3];
                        assert_eq!(t.view().get(&[i, j, k, l]), Some(flat as f32));
                    }
                }
            }
        }
    }

    #[test]
    fn reshape_keeps_element_order() {
        let mut t = ramp(&[2, 3, 4]);
        let before = t.as_slice().to_vec();
        t.reshape(vec![4, 6]).unwrap();
        assert_eq!(t.as_slice(), &before[..]);
        assert_eq!(t.row(&[2]), Some(&before[12..18]));
        t.reshape(vec![24]).unwrap();
        assert_eq!(t.view().get(&[17]), Some(17.0));
    }

    #[test]
    fn a_row_is_the_last_axis_at_that_position() {
        let t = ramp(&[3, 2, 4]);
        assert_eq!(t.row(&[0, 0]), Some(&[0.0, 1.0, 2.0, 3.0][..]));
        assert_eq!(t.row(&[2, 1]), Some(&[20.0, 21.0, 22.0, 23.0][..]));
    }

    #[test]
    fn out_of_range_indexing_returns_none() {
        let t = ramp(&[3, 2, 4]);
        assert_eq!(t.row(&[3, 0]), None);
        assert_eq!(t.row(&[0, 2]), None);
        assert_eq!(t.row(&[0]), None, "one index short of the last axis");
        assert_eq!(t.row(&[0, 0, 0]), None);
        assert_eq!(t.view().get(&[2, 1, 4]), None);
        assert_eq!(t.view().get(&[]), None);
    }

    #[test]
    fn dims_that_do_not_fit_the_buffer_are_rejected() {
        let err = Tensor::new(vec![0.0; 7], vec![2, 3]).unwrap_err();
        assert_eq!(err.to_string(), "shape [2, 3] needs 6 elements, buffer has 7");

        let mut t = ramp(&[2, 3]);
        assert!(t.reshape(vec![4, 2]).is_err());
        assert_eq!(t.dims(), [2, 3]);

        let dims = [3, 3];
        assert!(TensorView::new(&[0.0; 6], &dims).is_err());
    }

    #[test]
    fn row_mut_writes_where_the_view_reads() {
        let mut t = Tensor::zeros(vec![4, 3]);
        t.row_mut(&[2]).unwrap().copy_from_slice(&[1.0, 2.0, 3.0]);
        assert_eq!(t.view().get(&[2, 1]), Some(2.0));
        assert_eq!(&t.as_slice()[6..9], &[1.0, 2.0, 3.0]);
        assert!(t.row_mut(&[4]).is_none());
    }
}
