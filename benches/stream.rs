//! What the machine can do, for the engine's kernels to be measured against:
//! memory bandwidth by thread count, and the Q8_0 kernel with its weight in L1.
//!
//! `triad` is McCalpin's STREAM kernel, `a[i] = b[i] + s * c[i]`, counted his
//! way: 24 bytes per f64 element, with the write-allocate not counted. `read`
//! only loads, which is what a decode step does to its weights, so it is the
//! ceiling the matmuls should be held to.

use std::hint::black_box;
use std::time::Instant;

use inferrs::ops::{matmul, Exec, Weight};
use inferrs::threads::Team;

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

fn read(team: &mut Team, x: &[u64], sums: &mut [u64]) {
    let (width, sums) = (team.width(), sums);
    let band = x.len().div_ceil(width);
    team.split(sums, 1, &mut vec![(); width], |t, sum, _| {
        let mine = &x[(t * band).min(x.len())..((t + 1) * band).min(x.len())];
        sum[0] = mine.iter().fold(0u64, |s, &v| s.wrapping_add(v));
    });
}

fn triad(team: &mut Team, a: &mut [f64], b: &[f64], c: &[f64]) {
    let width = team.width();
    let band = a.len().div_ceil(width);
    team.split(a, band, &mut vec![(); width], |at, a, _| {
        for ((x, &y), &z) in a.iter_mut().zip(&b[at..]).zip(&c[at..]) {
            *x = y + 3.0 * z;
        }
    });
}

/// Integer work that stays in registers, so threads share nothing but the split.
fn spin(iters: u64) -> u64 {
    (0..iters).fold(1u64, |s, i| black_box(s.rotate_left(5) ^ i))
}

/// Microseconds a split adds to work that divides perfectly: one equal piece
/// per thread takes one piece's time plus this.
fn split_cost(team: &mut Team, chunk_us: f64, iters: u64) -> f64 {
    const SPLITS: usize = 200;
    let secs = best(|| {
        for _ in 0..SPLITS {
            team.run(&|_| _ = black_box(spin(iters)));
        }
    });
    secs / SPLITS as f64 * 1e6 - chunk_us
}

/// The core this thread is on right now.
fn core() -> usize {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
        }
        let mut cpu = 0;
        // SAFETY: it writes one `size_t`.
        unsafe { pthread_cpu_number_np(&mut cpu) };
        cpu
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn sched_getcpu() -> i32;
        }
        // SAFETY: no arguments.
        unsafe { sched_getcpu() }.max(0) as usize
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    0
}

/// One job of about 50 us per thread, cut `cut` times finer than the team is
/// wide. Microseconds per job, and the time of every piece on each core. By
/// core and not by thread, because the system moves threads around.
fn shares(team: &mut Team, cut: usize, iters: u64) -> (f64, Vec<Vec<f64>>) {
    const JOBS: usize = 2000;
    let mut done = vec![0u8; team.width() * cut];
    let mut took = vec![Vec::with_capacity(JOBS * done.len()); team.width()];
    let t = Instant::now();
    for _ in 0..JOBS {
        team.split(&mut done, 1, &mut took, |_, _, took| {
            let t = Instant::now();
            black_box(spin(iters / cut as u64));
            took.push((core(), t.elapsed().as_secs_f64() * 1e6));
        });
    }
    let job = t.elapsed().as_secs_f64() * 1e6 / JOBS as f64;
    let mut cores = Vec::new();
    for (core, us) in took.into_iter().flatten() {
        cores.resize_with(cores.len().max(core + 1), Vec::new);
        cores[core].push(us);
    }
    cores.iter_mut().for_each(|c| c.sort_by(f64::total_cmp));
    (job, cores)
}

/// The Q8_0 matmul over a 34 KB weight, repeated until it is the only thing the
/// clock can see. GOP/s counts a multiply and an add per weight.
fn in_cache(reps: usize) -> f64 {
    let (k, n) = (1024, 32);
    let a: Vec<f32> = (0..k).map(|i| (i % 17) as f32 - 8.0).collect();
    let w = vec![1u8; n * k / 32 * 34];
    let mut c = vec![0.0f32; n];
    let mut ex = Exec::new(1, 0);
    let secs = best(|| {
        for _ in 0..reps {
            matmul(
                &mut ex,
                black_box(&a),
                1,
                k,
                [(Weight::Q8(black_box(&w)), &mut c)],
            );
        }
    });
    black_box(&c);
    (2 * k * n * reps) as f64 / secs / 1e9
}

fn main() {
    if cfg!(debug_assertions) {
        let team = &mut Team::new(2);
        let mut sums = [0; 2];
        read(team, &[1, 2, 3, 4, 5], &mut sums);
        assert_eq!(sums, [6, 9]);
        let mut a = [0.0; 5];
        triad(team, &mut a, &[1.0; 5], &[2.0; 5]);
        return assert_eq!(a, [7.0; 5]);
    }
    let n = LEN / 8;
    let (b, c) = (vec![1.0f64; n], vec![2.0f64; n]);
    let (mut a, x) = (vec![0.0f64; n], vec![3u64; n]);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    // About 50 us a piece, the size of one band of a decode matmul.
    let iters = 20_000;
    let piece_us = best(|| _ = black_box(spin(iters))) * 1e6;
    println!("{} MB per array, best of {REPS}", LEN >> 20);
    println!("split cost is what is left after one {piece_us:.1} us piece per thread");
    println!("  threads  read GB/s  triad GB/s  split us");
    for t in (1..=cores).filter(|t| *t == 1 || t % 2 == 0) {
        let team = &mut Team::new(t);
        let mut sums = vec![0; t];
        let r = LEN as f64 / best(|| read(team, &x, black_box(&mut sums)));
        let w = 3.0 * LEN as f64 / best(|| triad(team, &mut a, &b, &c));
        println!(
            "  {t:>7}  {:>9.1}  {:>10.1}  {:>8.1}",
            r / 1e9,
            w / 1e9,
            split_cost(team, piece_us, iters)
        );
    }
    println!("one job of {piece_us:.1} us per thread, cut into more pieces");
    println!("  threads  pieces each  job us");
    for t in [6, 8, 10].into_iter().filter(|t| *t <= cores) {
        let team = &mut Team::new(t);
        for cut in [1, 4, 16] {
            let (job, each) = shares(team, cut, iters);
            println!("  {t:>7}  {cut:>11}  {job:>6.1}");
            if t == cores && cut == 4 {
                println!("    core: share of the pieces, us per piece at p50 and p95");
                let all: usize = each.iter().map(Vec::len).sum();
                for (i, us) in each.iter().enumerate().filter(|(_, us)| !us.is_empty()) {
                    let share = 100.0 * us.len() as f64 / all as f64;
                    let at = |q: usize| us[us.len() * q / 100];
                    println!(
                        "    {i:>4}: {share:>4.1}%  {:>5.1}  {:>5.1}",
                        at(50),
                        at(95)
                    );
                }
            }
        }
    }
    println!("matmul_q8 in L1, one thread: {:.1} GOP/s", in_cache(2000));
}
