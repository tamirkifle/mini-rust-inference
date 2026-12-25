//! The kernel ladder: a naive baseline against the two matmuls the engine ships,
//! each f32 kernel on one thread and on every core.
//!
//! One run of this prints a median and a spread over a handful of iterations.
//! That is not a measurement: one needs an idle floor and three separate
//! process invocations, which `inferrs bench --repeat` gives.

use std::time::{Duration, Instant};

use inferrs::gguf::{dequantize_into, DType};
use inferrs::ops::{matmul, split_products, Exec, Weight};

/// The baseline: one accumulator, so each dot product is a single chain of
/// dependent `fadd`s. Output rows are spread over the team exactly as
/// `matmul` spreads them, so at the same width the two rungs differ only in
/// the dot product, and for one kernel the two teams differ only in the width.
/// Two cache-blocked rungs used to sit here and both lost to the plain loop
/// they were blocking, so neither survived into the engine.
fn naive(ex: &mut Exec, a: &[f32], w: &[f32], c: &mut [f32], k: usize) {
    let m = a.len() / k;
    split_products(&mut ex.team, m, k, [c], |_, row, first, out, n| {
        for j in 0..n.min(out.len()) {
            let wrow = &w[(first + j) * k..][..k];
            for (o, arow) in out[j..]
                .iter_mut()
                .step_by(n)
                .zip(a[row * k..].chunks_exact(k))
            {
                *o = arow.iter().zip(wrow).map(|(x, y)| x * y).sum();
            }
        }
    });
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The warmup pass is there so the first sample does not pay for page faults.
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

fn report(
    name: &str,
    ex: &mut Exec,
    reps: usize,
    flops: f64,
    bytes: Option<f64>,
    mut run: impl FnMut(&mut Exec),
) {
    let d = time(reps, || run(ex));
    let med = d[d.len() / 2].as_secs_f64();
    let spread = d[d.len() - 1].as_secs_f64() / d[0].as_secs_f64();
    let bw = match bytes {
        Some(b) => format!("{:7.1} GB/s", b / med / 1e9),
        None => " ".repeat(12),
    };
    println!(
        "  {name:<10} {:>2} thr {:9.2} ms {:7.1} GFLOP/s {bw}   spread {spread:.2}x",
        ex.team.width(),
        med * 1e3,
        flops / med / 1e9,
    );
}

/// Q8_0 as ggml writes it: `{ f16 d; i8 qs[32] }`, 34 bytes, blocked along the
/// input width. Scales are powers of two and quants are noise; the ladder times
/// byte traffic, so only the shape of the buffer has to be right.
fn q8_weights(n: usize, nb: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(n * nb * 34);
    for _ in 0..n * nb {
        out.extend_from_slice(&0x3000u16.to_le_bytes()); // 2^-3
        for _ in 0..32 {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            out.push((s >> 16) as u8);
        }
    }
    out
}

fn noise(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

fn ladder(m: usize, k: usize, n: usize, reps: usize) {
    let (a, wf) = (noise(m * k, 7), noise(n * k, 31));
    let w = q8_weights(n, k / 32, 9);
    let mut c = vec![0.0f32; m * n];
    let flops = 2.0 * (m * k * n) as f64;
    // Weight bytes per second is only the machine's stream rate when the weight
    // is read once. At m = 1024 each thread walks it once for every few rows.
    let once = m == 1;
    let (dense, quant) = (
        once.then_some((wf.len() * 4) as f64),
        once.then_some(w.len() as f64),
    );

    // One accumulator and eight, each on one thread and on all of them. A rung
    // that changed both at once could not say which one bought the speedup,
    // and the thread speedup itself depends on which kernel it is applied to.
    println!("\n[{m}, {k}] x [{n}, {k}]ᵀ   {reps} reps");
    for t in [1, cores()] {
        let ex = &mut Exec::new(t, 0);
        report("naive", ex, reps, flops, dense, |ex| {
            naive(ex, &a, &wf, &mut c, k)
        });
        report("matmul f32", ex, reps, flops, dense, |ex| {
            matmul(ex, &a, m, k, [(Weight::F32(&wf), &mut c)])
        });
    }
    // Same FLOPs, a quarter of the weight bytes, and the only rung that decodes
    // its weight as it goes.
    for t in [1, cores()] {
        let ex = &mut Exec::new(t, 0);
        report("matmul q8", ex, reps, flops, quant, |ex| {
            matmul(ex, &a, m, k, [(Weight::Q8(&w), &mut c)])
        });
    }
}

/// A ladder is only a comparison if every rung computes the same product.
fn smoke() {
    let (m, k, n) = (5, 256, 192);
    let (a, wf) = (noise(m * k, 7), noise(n * k, 31));
    let (one_thread, all) = (&mut Exec::new(1, 0), &mut Exec::new(cores(), 0));
    let mut want = vec![0.0f32; m * n];
    naive(all, &a, &wf, &mut want, k);
    let mut got = vec![0.0f32; m * n];
    matmul(all, &a, m, k, [(Weight::F32(&wf), &mut got)]);

    // The team splits output rows and never the sum inside one, so the width
    // must not move a single bit, for either kernel.
    let mut one = vec![0.0f32; m * n];
    matmul(one_thread, &a, m, k, [(Weight::F32(&wf), &mut one)]);
    assert!(one
        .iter()
        .zip(&got)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    naive(one_thread, &a, &wf, &mut one, k);
    assert!(one
        .iter()
        .zip(&want)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    // Not bit-identical: rung 1 keeps one accumulator and the f32 matmul keeps eight,
    // so they sum the same products in a different order. The bound is the one
    // src/ops/matmul_f32.rs derives, k * f32::EPSILON of the magnitude sum, and here
    // every product is under 1 so k stands in for that sum.
    let slack = got
        .iter()
        .zip(&want)
        .fold(0.0f32, |s, (&g, &w)| s.max((g - w).abs()))
        / (k as f32 * f32::EPSILON * k as f32);
    assert!(
        slack < 1.0,
        "matmul f32 is not the naive rung reordered: {slack}"
    );

    let w = q8_weights(n, k / 32, 9);
    let mut deq = vec![0.0f32; n * k];
    dequantize_into(DType::Q8_0, &w, &mut deq);
    matmul(all, &a, m, k, [(Weight::Q8(&w), &mut got)]);
    let (mut err, mut mag) = (0.0f64, 0.0f64);
    for (i, arow) in a.chunks_exact(k).enumerate() {
        for (j, wrow) in deq.chunks_exact(k).enumerate() {
            let r: f64 = arow
                .iter()
                .zip(wrow)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            err += (f64::from(got[i * n + j]) - r) * (f64::from(got[i * n + j]) - r);
            mag += r * r;
        }
    }
    // Only the activation is quantized, and 8 bits of it floors this near 4e-3.
    let rel = (err / mag).sqrt();
    assert!(
        rel < 1e-2,
        "matmul q8 is not the same product: rel L2 {rel}"
    );
    println!("rungs agree: f32 within {slack:.1e} of its rounding bound, q8_0 within {rel:.1e}");
}

fn main() {
    // `cargo test --benches` builds this in the dev profile and runs it with no
    // arguments, and timing an unoptimized build tells you nothing. So the dev
    // build checks the rungs against each other and skips the clock.
    if cfg!(debug_assertions) {
        return smoke();
    }
    // No AVX2 or INT8-intrinsic rung: this machine is aarch64, so an x86 rung
    // would never execute here and nothing would catch it being wrong.
    ladder(1024, 1024, 1024, 5);
    ladder(1, 4096, 11008, 9);
}
