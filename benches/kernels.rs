//! The kernel ladder: the alternatives to `ops::matmul`, kept out of `src/`.
//!
//! One run of this prints a median and a spread over a handful of iterations.
//! That is not a measurement — `bench/harness/` has the idle floor and the three
//! separate invocations that make one.

use std::time::{Duration, Instant};

use inferrs::gguf::{dequantize_into, DType};
use inferrs::ops::{matmul, matmul_q8};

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

fn report(name: &str, reps: usize, flops: f64, bytes: Option<f64>, run: impl FnMut()) {
    let d = time(reps, run);
    let med = d[d.len() / 2].as_secs_f64();
    let spread = d[d.len() - 1].as_secs_f64() / d[0].as_secs_f64();
    let bw = match bytes {
        Some(b) => format!("{:7.1} GB/s", b / med / 1e9),
        None => " ".repeat(12),
    };
    println!(
        "  {name:<16} {:9.2} ms {:7.1} GFLOP/s {bw}   spread {spread:.2}x",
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
    let (a, b) = (noise(m * k, 7), noise(k * n, 31));
    let w = q8_weights(n, k / 32, 9);
    let mut c = vec![0.0f32; m * n];
    let flops = 2.0 * (m * k * n) as f64;
    // Weight bytes per second is only the machine's stream rate when the weight
    // is read once. At m = 1024 the naive rung walks all of `b` per row.
    let once = m == 1;
    let (dense, quant) = (
        once.then_some((b.len() * 4) as f64),
        once.then_some(w.len() as f64),
    );

    println!("\n[{m}, {k}] x [{k}, {n}]   {} reps", reps);
    report("naive stride-1", reps, flops, dense, || {
        naive(&a, &b, &mut c, k, n)
    });
    report("cache-blocked", reps, flops, dense, || {
        blocked(&a, &b, &mut c, k, n)
    });
    report("blocked+rayon", reps, flops, dense, || {
        matmul(&a, &b, &mut c, m, k, n)
    });
    // The Q8_0 rung is the only one reading an [n, k] weight: that is the
    // orientation GGUF stores, and transposing it would be the allocation the
    // kernel exists to avoid. Same FLOPs, a quarter of the bytes.
    report("q8_0 direct", reps, flops, quant, || {
        matmul_q8(&a, &w, &mut c, m, k, n)
    });
}

/// The ladder is only a comparison if every rung computes the same product.
/// This is what `cargo test` gets instead of timings.
fn smoke() {
    let (m, k, n) = (5, 256, 192);
    let (a, b) = (noise(m * k, 7), noise(k * n, 31));
    let mut want = vec![0.0f32; m * n];
    naive(&a, &b, &mut want, k, n);
    let mut got = vec![0.0f32; m * n];
    blocked(&a, &b, &mut got, k, n);
    // Blocking splits the chain of adds into runs of TILE but never reorders
    // it, so these are equal bit for bit and not merely close.
    assert_eq!(got, want, "the blocked rung reordered the sum");
    matmul(&a, &b, &mut got, m, k, n);
    assert_eq!(got, want, "ops::matmul is not the blocked rung plus rayon");

    let w = q8_weights(n, k / 32, 9);
    let mut wf = vec![0.0f32; n * k];
    dequantize_into(DType::Q8_0, &w, &mut wf);
    matmul_q8(&a, &w, &mut got, m, k, n);
    let (mut err, mut mag) = (0.0f64, 0.0f64);
    for (i, arow) in a.chunks_exact(k).enumerate() {
        for (j, wrow) in wf.chunks_exact(k).enumerate() {
            let r: f64 = arow
                .iter()
                .zip(wrow)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            err += (f64::from(got[i * n + j]) - r) * (f64::from(got[i * n + j]) - r);
            mag += r * r;
        }
    }
    // Only the activation is quantized here, and 8 bits over uniform noise puts
    // the floor near 4e-3.
    let rel = (err / mag).sqrt();
    assert!(
        rel < 1e-2,
        "q8_0 rung is not the same product: rel L2 {rel}"
    );
    println!("rungs agree: f32 bit-identical, q8_0 within {rel:.1e}");
}

fn main() {
    // `cargo test --benches` builds this in the dev profile and runs it with no
    // arguments, and timing an unoptimized build tells you nothing. So the dev
    // build checks the rungs against each other and skips the clock.
    if cfg!(debug_assertions) {
        return smoke();
    }
    // No AVX2 or INT8-intrinsic rung: this machine is aarch64, an x86 rung here
    // would never execute, and the old repo carried a wrong AVX2 kernel for
    // months for exactly that reason.
    ladder(1024, 1024, 1024, 5);
    ladder(1, 4096, 11008, 9);
}
