//! The kernel ladder: the alternatives to `ops::matmul`, kept out of `src/`.
//!
//! One run of this prints a median and a spread over a handful of iterations.
//! That is not a measurement — `bench/harness/` has the idle floor and the three
//! separate invocations that make one.

use std::time::{Duration, Instant};

const TILE: usize = 64;

/// Rung 1. Untiled, one thread, `j` innermost so both loads and the store walk
/// stride 1. The slow orientation (`p` innermost, `b` strided by `n`) is not a
/// rung because nothing here would ever have shipped it.
fn naive(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    c.fill(0.0);
    for (arow, crow) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (p, &av) in arow.iter().enumerate() {
            for (cv, &bv) in crow.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *cv += av * bv;
            }
        }
    }
}

/// Rung 2. Same arithmetic in the same order as rung 1, blocked over `k` and
/// `n` so the panel of `b` in flight stays resident. Serial: rung 3 is this
/// plus rayon, and holding the loop nest fixed is what makes that isolate the
/// threading.
fn blocked(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    c.fill(0.0);
    for pp in (0..k).step_by(TILE) {
        let p_end = (pp + TILE).min(k);
        for jj in (0..n).step_by(TILE) {
            let j_end = (jj + TILE).min(n);
            for (arow, crow) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
                for p in pp..p_end {
                    let (ctile, btile) = (&mut crow[jj..j_end], &b[p * n + jj..p * n + j_end]);
                    for (cv, &bv) in ctile.iter_mut().zip(btile) {
                        *cv += arow[p] * bv;
                    }
                }
            }
        }
    }
}

/// One warmup pass, then `reps` timed ones. The warmup matters most for the
/// rayon rungs, which otherwise pay thread-pool startup inside the first sample.
fn time(reps: usize, mut run: impl FnMut()) -> Vec<Duration> {
    run();
    let mut out: Vec<Duration> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            run();
            t.elapsed()
        })
        .collect();
    out.sort();
    out
}

/// `bytes` is the weight side of the traffic. At m = 1 the ladder is a
/// bandwidth test, and GFLOP/s alone hides why the Q8_0 rung wins.
fn report(name: &str, reps: usize, flops: f64, bytes: f64, run: impl FnMut()) {
    let d = time(reps, run);
    let med = d[d.len() / 2].as_secs_f64();
    let spread = d[d.len() - 1].as_secs_f64() / d[0].as_secs_f64();
    println!(
        "  {name:<16} {:9.2} ms {:7.1} GFLOP/s {:7.1} GB/s   spread {spread:.2}x",
        med * 1e3,
        flops / med / 1e9,
        bytes / med / 1e9,
    );
}

fn main() {}
