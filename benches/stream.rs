//! What the machine can do, for the engine's kernels to be measured against:
//! memory bandwidth by thread count, and the Q8_0 kernel with its weight in L1.
//!
//! `triad` is McCalpin's STREAM kernel, `a[i] = b[i] + s * c[i]`, counted his
//! way: 24 bytes per f64 element, with the write-allocate not counted. `read`
//! only loads, which is what a decode step does to its weights, so it is the
//! ceiling the matmuls should be held to.

use std::hint::black_box;
use std::time::Instant;

use inferrs::ops::{matmul_q8, ActRow};
use rayon::prelude::*;

/// Per array. STREAM asks for four times the last cache; this laptop's system
/// level cache is 24 MB.
const LEN: usize = 128 << 20;
const REPS: usize = 7;

/// Best of `REPS`, as STREAM reports it: the question is what the memory can
/// do, and every disturbance only ever makes a pass slower.
fn best(mut run: impl FnMut()) -> f64 {
    run();
    (0..REPS)
        .map(|_| {
            let t = Instant::now();
            run();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn read(x: &[u64], band: usize) -> u64 {
    x.par_chunks(band)
        .map(|c| c.iter().fold(0u64, |s, &v| s.wrapping_add(v)))
        .reduce(|| 0, u64::wrapping_add)
}

fn triad(a: &mut [f64], b: &[f64], c: &[f64], band: usize) {
    a.par_chunks_mut(band)
        .zip(b.par_chunks(band).zip(c.par_chunks(band)))
        .for_each(|(a, (b, c))| {
            for ((x, &y), &z) in a.iter_mut().zip(b).zip(c) {
                *x = y + 3.0 * z;
            }
        });
}

/// Integer work that stays in registers, so threads share nothing but the split.
fn spin(iters: u64) -> u64 {
    (0..iters).fold(1u64, |s, i| black_box(s.rotate_left(5) ^ i))
}

/// Microseconds a split adds to work that divides perfectly: `t` equal chunks
/// take one chunk's time plus this. An empty split would not show it, since the
/// calling thread finishes all of it before anyone else wakes up.
fn split_cost(t: usize, chunk_us: f64, iters: u64) -> f64 {
    const SPLITS: usize = 200;
    let mut out = vec![0u64; t];
    let secs = best(|| {
        for _ in 0..SPLITS {
            out.par_iter_mut()
                .with_max_len(1)
                .for_each(|o| *o = spin(iters));
        }
    });
    secs / SPLITS as f64 * 1e6 - chunk_us
}

/// `matmul_q8` over a 34 KB weight, repeated until it is the only thing the
/// clock can see. GOP/s counts a multiply and an add per weight.
fn in_cache(reps: usize) -> f64 {
    let (k, n) = (1024, 32);
    let a: Vec<f32> = (0..k).map(|i| (i % 17) as f32 - 8.0).collect();
    let w = vec![1u8; n * k / 32 * 34];
    let mut c = vec![0.0f32; n];
    let mut act = ActRow::default();
    let secs = best(|| {
        for _ in 0..reps {
            matmul_q8(black_box(&a), black_box(&w), &mut c, 1, k, n, &mut act);
        }
    });
    black_box(&c);
    (2 * k * n * reps) as f64 / secs / 1e9
}

fn main() {
    if cfg!(debug_assertions) {
        assert_eq!(read(&[1, 2, 3, 4, 5], 2), 15);
        let (b, c) = ([1.0; 5], [2.0; 5]);
        let mut a = [0.0; 5];
        triad(&mut a, &b, &c, 2);
        return assert_eq!(a, [7.0; 5]);
    }
    let n = LEN / 8;
    let (b, c) = (vec![1.0f64; n], vec![2.0f64; n]);
    let (mut a, x) = (vec![0.0f64; n], vec![3u64; n]);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("{} MB per array, best of {REPS}", LEN >> 20);
    // About 20 us a chunk, the size of one band of a decode matmul.
    let iters = 20_000;
    let chunk_us = best(|| _ = black_box(spin(iters))) * 1e6;
    println!("split cost on {chunk_us:.1} us chunks, from inside the pool and from outside it");
    println!("  threads  read GB/s  triad GB/s  inside us  outside us");
    for t in (1..=cores).filter(|t| *t == 1 || t % 2 == 0) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        let (r, w, inside) = pool.install(|| {
            let band = n.div_ceil(t);
            let r = LEN as f64 / best(|| _ = black_box(read(&x, band)));
            let w = 3.0 * LEN as f64 / best(|| triad(&mut a, &b, &c, band));
            (r, w, split_cost(t, chunk_us, iters))
        });
        // Entering the pool anew for every split, as a caller that is not one
        // of its threads does without noticing.
        let mut out = vec![0u64; t];
        let secs = best(|| {
            for _ in 0..200 {
                pool.install(|| {
                    out.par_iter_mut()
                        .with_max_len(1)
                        .for_each(|o| *o = spin(iters));
                });
            }
        });
        println!(
            "  {t:>7}  {:>9.1}  {:>10.1}  {inside:>9.1}  {:>10.1}",
            r / 1e9,
            w / 1e9,
            secs / 200.0 * 1e6 - chunk_us
        );
    }
    println!("matmul_q8 in L1, one thread: {:.1} GOP/s", in_cache(2000));
}
