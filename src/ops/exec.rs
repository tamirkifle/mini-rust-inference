use super::matmul_q8::ActBlock;
use super::{matmul_f32, matmul_q8};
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

/// A weight in GGUF's own `[n, k]` order, one row of `k` per output channel.
#[derive(Clone, Copy)]
pub enum Weight<'a> {
    /// Raw blocks, 34 bytes for every 32 values.
    Q8(&'a [u8]),
    F32(&'a [f32]),
}

/// `c = a @ Wᵀ` for the `[m, k]` rows `a` and every `(W, c)` of `outs`, all in
/// one fork-join. The kernels take the weight NT and not NN, because GGUF sets
/// `ne[0]` to the input width: an output channel is already contiguous, and the
/// transpose an NN kernel would need at load is an allocation of the whole file.
pub fn matmul<const N: usize>(
    ex: &mut Exec,
    a: &[f32],
    m: usize,
    k: usize,
    outs: [(Weight, &mut [f32]); N],
) {
    assert_eq!(a.len(), m * k, "a is not {m}x{k}");
    if m == 0 {
        return;
    }
    let weights = outs.each_ref().map(|(w, _)| *w);
    let outs = outs.map(|(w, c)| {
        let n = c.len() / m;
        assert_eq!(c.len(), m * n, "c is not {m} whole rows");
        match w {
            Weight::Q8(w) => matmul_q8::check(w, k, n),
            Weight::F32(w) => assert_eq!(w.len(), n * k, "w is not {n}x{k}"),
        }
        c
    });
    let Exec { team, act, .. } = ex;
    if weights.iter().any(|w| matches!(w, Weight::Q8(_))) {
        matmul_q8::quantize(team, a, k, act);
    }
    split_products(
        team,
        m,
        k,
        outs,
        |which, row, first, piece, n| match weights[which] {
            Weight::Q8(w) => matmul_q8::channels(w, act, k, row, first, piece, n),
            Weight::F32(w) => matmul_f32::channels(w, a, k, row, first, piece, n),
        },
    );
}

/// Split the `[m, n]` products `outs` over a shared dimension `k` over the team.
/// `f(which, row, first, piece, n)` fills `piece`: channels `first ..` of one
/// row, or whole rows from `row` on, and then `first` is 0.
///
/// Decode has one row, so only its channels can be split. A prompt has a row
/// per token, and a thread that holds several of them reads each weight row
/// from memory once for all of them.
pub fn split_products<const N: usize>(
    team: &mut Team,
    m: usize,
    k: usize,
    mut outs: [&mut [f32]; N],
    f: impl Fn(usize, usize, usize, &mut [f32], usize) + Sync,
) {
    let ns = outs.each_ref().map(|c| c.len() / m);
    // Zero-sized, so this `vec!` does not allocate.
    let none = &mut vec![(); team.width()];
    let pieces = team.width() * CHUNKS_PER_THREAD;
    if m >= 2 * team.width() {
        let rows = m.div_ceil(pieces).max(MIN_ROWS);
        let mut which = 0..N;
        let outs = outs.map(|c| (c, (rows * ns[which.next().unwrap()]).max(1)));
        team.split_each(outs, none, |w, at, piece, _| {
            f(w, at / ns[w], 0, piece, ns[w])
        });
        return;
    }
    let total: usize = ns.iter().sum();
    let chunk = if k * total < PAR_MIN_WORK {
        total.max(1)
    } else {
        total.div_ceil(pieces)
    };
    for i in 0..m {
        let mut which = 0..N;
        let row = outs.each_mut().map(|c| {
            let n = ns[which.next().unwrap()];
            (&mut c[i * n..][..n], chunk)
        });
        team.split_each(row, none, |w, at, piece, _| f(w, i, at, piece, ns[w]));
    }
}
