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

/// Pieces per thread in one split. With one each, everybody waits for whichever
/// core got interrupted or was slow to begin with.
const CHUNKS_PER_THREAD: usize = 4;

/// Multiply-accumulates below which one thread is faster than a split. At
/// `1 << 20` every attention projection of Llama-160M runs serially, and on an
/// M1 Pro with 8 threads that halves its decode rate. `1 << 15` is no faster.
const PAR_MIN_WORK: usize = 1 << 17;

/// Rows a thread takes at least when a product is split by row.
const MIN_ROWS: usize = 4;

/// Split `c`, the `[m, n]` product over a shared dimension `k`, over the team.
/// `f(row, first, piece)` fills `piece`: channels `first ..` of one row, or
/// whole rows from `row` on, and then `first` is 0.
///
/// Decode has one row, so only its channels can be split. A prompt has a row
/// per token, and a thread that holds several of them reads each weight row
/// from memory once for all of them.
pub fn split_product(
    team: &mut Team,
    c: &mut [f32],
    [m, k, n]: [usize; 3],
    f: impl Fn(usize, usize, &mut [f32]) + Sync,
) {
    let pieces = team.width() * CHUNKS_PER_THREAD;
    if m >= 2 * team.width() {
        let rows = m.div_ceil(pieces).max(MIN_ROWS);
        return team.split(c, rows * n, |at, piece| f(at / n, 0, piece));
    }
    let chunk = if k * n < PAR_MIN_WORK {
        n
    } else {
        n.div_ceil(pieces)
    };
    for (i, row) in c.chunks_exact_mut(n).enumerate() {
        team.split(row, chunk, |at, piece| f(i, at, piece));
    }
}
