# Performance findings

Three results that came out of measuring this engine rather than designing it. The headline
tables live in the README; what follows is the part that needed a sweep to find.

All of it came off one machine: MacBookPro18,3, M1 Pro, 8 performance cores plus 2
efficiency, 16 GiB, macOS 15.7.1, aarch64. Every figure is the median of three separate
invocations, each itself the median of three passes.
[`LIMITATIONS.md`](LIMITATIONS.md) says what these numbers do not establish.

## The default thread width is past the optimum for both models

Forced through `INFERRS_DECODE_THREADS` at context 831, both models peak at 6 of this
machine's 10 cores.

| model | 6 threads | 10 threads | cost of using every core |
|---|---:|---:|---:|
| Llama-160M | 125.4 tok/s | 104.0 tok/s | 17% |
| TinyLlama-1.1B | 43.2 tok/s | 32.8 tok/s | 24% |

Set the variable on the command that runs the model:

```bash
INFERRS_DECODE_THREADS=6 inferrs generate models/Llama-160M-Chat-v1.Q8_0.gguf \
    --prompt 'The capital of France is' -n 60 --stats
```

The `--stats` line reports the width it decoded at, so a typo in the variable name shows up
there.

**The engine does not pick the width itself**, because the optimum is not a property of the
machine. It moved when the matmul changed, and 6 of 10 is not 6 of 128. `DECODE_MAX_THREADS
= 16` stays a cap that keeps a 128-core box from spawning 128 decode threads, rather than a
tuned constant. The 16 came from `mini-rust-inference` and has not been re-measured here:
every figure in this repo was taken on a 10-core laptop, where the cap never binds.

## At batch 1 the weight bytes are the work, not the bandwidth

The Q8_0 kernel is slower in bytes per second and faster in wall clock. At the decode shape
it moves **71.4 GB/s** of Q8_0 blocks against `matmul_nt`'s **101.4 GB/s** of f32, and still
finishes first, because a `block_q8_0` is 34 bytes per 32 values against f32's 128. It reads
roughly a quarter as many bytes.

This is what makes the zero-dequantization decision pay twice. It was adopted to fit a 1.1B
model in memory on a 16 GiB machine; the throughput win came free, and only because batch 1
is memory-bound on the weights. Whether the ranking holds at a batch size where each weight
byte is reused across many rows is untested here, since nothing in this engine batches above
1 outside prefill.

## The f32 kernel was waiting on an adder, not on arithmetic

[`cargo bench --bench kernels`](../benches/kernels.rs) times a one-accumulator dot product
and `matmul_nt`'s eight-accumulator one, each on a 1-thread and a 10-thread rayon pool, then
the Q8_0 kernel on 10. The decode shape is `[1, 4096]` against an `[11008, 4096]` weight.
Median of three release invocations, each the median of nine repetitions, at 82.5% to 85.5%
idle:

| kernel | threads | accumulators | decode shape | range |
|---|---:|---:|---:|---:|
| naive | 1 | 1 | 41.45 ms | 41.40–41.70 |
| `matmul_nt` | 1 | 8 | 5.38 ms | 5.37–5.38 |
| naive | 10 | 1 | 5.22 ms | 5.18–5.30 |
| `matmul_nt` | 10 | 8 | 1.58 ms | 1.57–1.64 |
| Q8_0 read in place | 10 | | 0.66 ms | 0.66–0.69 |

f32 addition is not associative, so a `sum()` over a dot product compiles to one dependency
chain of `fadd`s, and LLVM is not allowed to split it. It vectorized the multiplies anyway
and then unpacked them: `fmul.4s` followed by sixteen dependent scalar `fadd`s. `matmul_nt`
keeps eight accumulators so the compiler can split the reduction.

From the first row to the fourth is 26.2x, and the accumulators are 7.7x of it, measured on
one thread. Threads give the rest, and how much they give depends on the kernel: 7.9x on
the one-accumulator loop, 3.4x on `matmul_nt`. The serial loop reads its weight at 4.4 GB/s
and is waiting on its adder, so each added core brings its own adder and the loop scales
nearly with the 8 performance cores. `matmul_nt` on one thread already reads 33.5 GB/s,
and ten threads reach 114 GB/s, where the shared memory system has less left to give. One
thread with eight accumulators is about as fast as ten threads with one.

An earlier version of this page credited the accumulators with the whole ratio, then 23.5x,
from a ladder whose second rung changed the thread count and the accumulator count at once.
The Q8_0 rung takes the last 2.4x by reading fewer bytes.

The ten-thread rungs are the noisy ones: a single invocation's nine repetitions spread up to
1.62x. At 1024³, ten threads add only 2.1x to `matmul_nt`. It forks once per row of `a`,
1024 times per call, and that cost has not been measured.

None of this is hand-written SIMD. The crate contains no `std::arch`, and aarch64 codegen
turns the eight accumulators into three vector accumulators, 2 + 4 + 2 wide, on its own.
`fmla` stays out of reach: contracting `a * b + c` would change the rounding, and Rust does
not allow it without `f32::mul_add`.
