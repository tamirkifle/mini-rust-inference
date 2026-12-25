use super::matmul_q8::ActBlock;
use crate::threads::Team;

/// What a kernel needs besides its operands: the threads to run on and buffers
/// that outlive the call, so a decode step finds all of them already there.
pub struct Exec {
    pub team: Team,
    /// The quantized activation of the matmul in progress.
    pub(crate) act: Vec<ActBlock>,
    /// One row of attention scores per thread.
    pub(crate) scores: Vec<Vec<f32>>,
}

impl Exec {
    /// `longest` is the most positions attention will ever look back over.
    pub fn new(width: usize, longest: usize) -> Self {
        let team = Team::new(width);
        Self {
            act: Vec::new(),
            scores: vec![vec![0.0; longest]; team.width()],
            team,
        }
    }
}
