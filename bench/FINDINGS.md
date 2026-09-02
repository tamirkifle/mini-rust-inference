# Findings

## Logits against the old engine

`mini-rust-inference` was checked against llama.cpp token by token, so it is the oracle
here. Both binaries greedy-decode one step from the same prompt and dump the full 32,000
logits per step; `bench/harness/logitcmp.py` reports relative L2 over the same-context
prefix.

```
REF=~/.cargo/shared_target/release/llm
BIN="${CARGO_TARGET_DIR:-target}"/release/inferrs
for m in models/Llama-160M-Chat-v1.Q8_0.gguf models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf; do
  P="The capital of France is"
  $REF generate "$m" --prompt "$P" -n 1 --dump-logits /tmp/ref.txt
  $BIN generate "$m" --prompt "$P" -n 1 --dump-logits /tmp/new.txt
  python3 bench/harness/logitcmp.py /tmp/ref.txt /tmp/new.txt
done
```

| model | weights | rel L2 | max abs logit error | argmax |
|---|---|---:|---:|---|
| Llama-160M | q8 | 9.15e-3 | 0.315 | 3681, agrees |
| Llama-160M | f32 | 9.00e-7 | 3.53e-5 | 3681, agrees |
| TinyLlama-1.1B | q8 | 8.45e-3 | 0.205 | 3681, agrees |
| TinyLlama-1.1B | f32 | 1.30e-6 | 3.15e-5 | 3681, agrees |

The f32 arms land four orders of magnitude closer than the quantized ones, which is what
says the difference is quantization and not arithmetic. Rope pairing, the rmsnorm epsilon,
the GQA head mapping and the KV indexing are all shared structure: if any of them were
wrong, the f32 arm would show it too.

The remaining 9e-3 is where the two Q8_0 kernels round activations differently. Measured
against the old engine's own f32 run, its Q8_0 path sits 1.0049e-2 away and ours sits
1.0027e-2 away. Two independent draws of the same noise, not a gap between them.

Neither of the two knobs earlier tasks left at a chosen setting needed moving: rope stays
interleaved (`2i` against `2i+1`) and the activation scale stays a plain f32 rather than
being rounded to f16.

This is one prompt and one step per model. It bounds the kernels, not the decode loop over
a long context, and it does not compare against llama.cpp directly. TinyLlama at
`--weights f32` peaked at 5.59 GB resident against the old engine's 5.47 GB, so it needs
the whole machine.

## Token IDs against the old engine

`bench/harness/tokdiff.sh` decodes twelve prompt/length pairs greedily on both models and
diffs the raw ID lines. Full transcript in `bench/results/tokdiff.task21.txt`.

```
LLM_BIN=~/.cargo/shared_target/release/inferrs \
  bench/harness/tokdiff.sh ~/.cargo/shared_target/release/llm task21
```

Nine identical, three differing, and the three differ at two prompts: 160M on "The capital
of France is" at step 9, and 160M on "The three primary colors are red," at step 5, the
latter counted twice because the suite runs that prompt at n=32 and again at n=200.

| prompt | step | old engine's top-2 gap | our error on those two logits | verdict |
|---|---:|---:|---:|---|
| The capital of France is | 9 | 0.0286 | 0.222 | near-tie |
| The three primary colors are red, | 5 | 0.0242 | 0.203 | near-tie |

Both gaps are an order of magnitude under the Q8_0 activation-rounding error measured in
the section above, so which token wins is decided by rounding rather than by the model.
Re-running the same two prompts with `--weights f32` on both arms gives identical IDs for
32 tokens at 8.6e-7 relative L2, which is what separates a tie from a kernel bug: a wrong
kernel would not disappear when the weights stop being quantized.

The deep-context cases matter more than the count suggests. Two of them decode 200 and 400
tokens and one prefills 388, so the KV-cache read path is exercised past the depth where an
off-by-one in the position bookkeeping still produces fluent text.

Sampling is out of scope for this gate. It compares greedy runs only, on one machine, and
neither engine is llama.cpp. The old one's agreement with llama.cpp is what makes it an
oracle here, and that agreement was measured on its own suite, not on these prompts.

## Decode against context, and what quantizing the weights did to it

Three invocations per point, weight arms alternated per context length so a drift in machine
state cannot land on one of them. Transcripts in
`bench/results/context-sweep.160m.task23.txt` and `context-sweep.tinyllama.task23.txt`. Idle
sat between 91.9% and 94.7% across these runs; the harness refuses below 70%.

```
FLAGS="--weights f32" bench/harness/context-sweep.sh \
  Llama-160M-Chat-v1.Q8_0.gguf "160M f32" f32 32 195 395 795
```

| model | weights | ctx 37 | ctx 200 | ctx 400 | ctx 800 | falloff |
|---|---|---:|---:|---:|---:|---:|
| Llama-160M | q8_0 | 155.0 | 143.7 | 132.6 | 118.6 | -23.5% |
| Llama-160M | f32 | 48.8 | 46.2 | 45.1 | 43.4 | -11.1% |
| TinyLlama-1.1B | q8_0 | 35.7 | 34.4 | 33.5 | 31.9 | -10.6% |

tok/s, median of three, min and max within 1.5% of the median at every point.

So a bare throughput number is worthless here, and the arm that quotes best is the arm that
decays worst. The percentages disagree; the underlying cost does not. Divide the added
milliseconds per token by the 763 tokens of context between the first column and the last:

| model | weights | ms/tok at ctx 37 | ms/tok at ctx 800 | µs per context token |
|---|---|---:|---:|---:|
| Llama-160M | q8_0 | 6.45 | 8.43 | 2.60 |
| Llama-160M | f32 | 20.49 | 23.04 | 3.34 |
| TinyLlama-1.1B | q8_0 | 28.01 | 31.35 | 4.38 |

Those three slopes span 1.7x while the base costs span 4.3x. Attention is f32 in every arm
and linear in context, so quantizing the weights takes work out of the constant term and
leaves the linear one where it was. The 160M Q8_0 arm is 3.18x faster than its f32 arm at a
37-token context and 2.73x faster at 800, and the shrinking multiple is the same fact as the
steeper falloff.

The old engine measured 44% and 24% for these two arms rather than 23.5% and 11.1%. Same
direction, roughly half the magnitude, on a different attention implementation. I did not
chase the difference.

## The decode pool wants fewer threads than the machine has

`DECODE_MAX_THREADS = 16` is a cap carried over from the old engine, where decode peaked at
16 threads on four x86 machines spanning 20 to 128 hardware threads and lost up to half its
throughput past that. It is not a tuned value and it cannot bind on this 10-core laptop, so
decode here runs on all 10. That turns out to be the wrong width for both models.

Widths 1, 2, 4, 6, 8 and 10 forced through `INFERRS_DECODE_THREADS`, three invocations each,
widths and models alternated per run. n=195, context 200.
Transcript: `bench/results/threads.task23.txt`.

| threads | Llama-160M | TinyLlama-1.1B |
|---:|---:|---:|
| 1 | 108.4 | 15.8 |
| 2 | 150.7 | 28.7 |
| 4 | **179.6** | 44.2 |
| 6 | 176.1 | 51.8 |
| 8 | 170.5 | **53.9** |
| 10 | 143.9 | 34.4 |

tok/s, median of three. Every point reproduced within 0.6 tok/s except the 160M at t=8,
where one run of the three read 178.8 against a 170.5 median.

Two things fall out. The default width of 10 costs the 160M model 20% against its optimum of
4 and TinyLlama 36% against its optimum of 8. And the two optima are 2x apart on the same
machine, which is the task-22 caveat made concrete: the optimum moves with model size, not
with core count, so no single constant serves both. The old engine hit the same wall from
the other side, where its first TinyLlama sweep peaked at 32 while the 162M model peaked at
16.

The cliff at t=10 has an obvious suspect. This is an M1 Pro, 8 performance cores plus 2
efficiency cores, and rayon splits a band evenly across whatever width it is given. Two
bands land on cores several times slower than the other eight, and every layer waits for
them. I did not confirm that with per-core timings, so treat it as the likeliest reading of
a 37% drop between t=8 and t=10 rather than as a measured cause.

Nothing in the engine acts on this. The cap stays 16 and the default stays "all cores",
because a constant fitted to one laptop is exactly the failure the 16 exists to avoid.
`INFERRS_DECODE_THREADS=4` is available and is worth 25% on the 160M model here.

## The kernel ladder, and the rung that goes down

`benches/kernels.rs` times four ways to do the same product. Three separate release-build
invocations, medians below, full transcript in `bench/results/kernels.task23.txt`.

```
cargo build --release --bench kernels
"${CARGO_TARGET_DIR:-target}"/release/deps/kernels-*
```

`[1024, 1024] x [1024, 1024]`, 5 reps:

| rung | ms | GFLOP/s |
|---|---:|---:|
| naive stride-1 | 83.5 | 25.7 |
| cache-blocked, serial | 120.1 | 17.9 |
| cache-blocked + rayon | 15.7 | 136.7 |
| q8_0 direct | 54.6 | 39.3 |

`[1, 4096] x [4096, 11008]`, the decode shape, 9 reps:

| rung | ms | GFLOP/s | weight GB/s |
|---|---:|---:|---:|
| naive stride-1 | 3.60 | 25.1 | 50.1 |
| cache-blocked, serial | 7.91 | 11.4 | 22.8 |
| cache-blocked + rayon | 7.93 | 11.4 | 22.7 |
| q8_0 direct | 0.66 | 136.7 | 72.6 |

**The blocking is a pessimization, at both shapes.** 120 ms against 83, and 7.91 against
3.60. `TILE = 64` was chosen to put three live panels inside a 128 KiB L1D, and it does, and
it still loses to a plain stride-1 triple loop that the compiler vectorizes without help.
The 8.6x between the naive rung and the rayon rung at 1024^3 is threading and nothing else,
because rungs two and three run the identical loop nest. Do not read the ladder as tiling
plus threading; read it as threading paying for tiling's overhead and then some.

**At the decode shape the rayon rung is not threaded at all.** `matmul` chunks `c` by 64
rows, so a 1-row call is one chunk on the calling thread. Rungs two and three agreeing to
0.02 ms is the proof. The whole f32 decode win, such as it is, would have to come from
somewhere else.

**And it does: the q8_0 rung is 5.5x the naive f32 rung at the decode shape**, on a quarter
of the weight bytes at 1.45x the stream rate. That is the only rung of the four that the
engine's decode path actually executes. `ops::matmul` is not called from `src/model/` at
all: a dequantized weight goes through `matmul_nt`, which parallelizes over output rows and
so does have work to split at m=1. The ladder bounds the alternatives; it does not time the
shipped f32 path, and a rung for `matmul_nt` is the obvious thing missing from it.

No AVX2 or NEON-intrinsic rung. This machine is aarch64, an x86 rung would never run here,
and the old engine carried a wrong AVX2 kernel for months for exactly that reason.

## Load, prefill and peak resident set

`bench/harness/bench.sh` per model per weight arm: a 6-token prompt with `-n 32` for load
and decode, then the 388-token prompt with `-n 1` so the wall clock is prefill. Three
invocations, medians below, transcript in `bench/results/bench.task23.txt`.

| model | weights | load | prefill (388 tok) | peak RSS, short | peak RSS, 388 tok |
|---|---|---:|---:|---:|---:|
| Llama-160M | q8_0 | 0.00s | 192.3 tok/s | 156 MiB | 197 MiB |
| Llama-160M | f32 | 0.08s | 54.0 tok/s | 800 MiB | 840 MiB |
| TinyLlama-1.1B | q8_0 | 0.01s | 39.0 tok/s | 1069 MiB | 1116 MiB |
| TinyLlama-1.1B | f32 | 0.92s | 7.9 tok/s | 5331 MiB | 5362 MiB |

Q8_0 direct costs 4.8x less memory than dequantizing to f32 on TinyLlama and 5.1x less on
the 160M model. The load column is not a speedup, though: the q8_0 load is absent rather
than fast. Weights are mmapped and never touched at startup, so `load` times opening a file
and parsing a tensor table, and the page faults land on the first forward pass instead. A
load time exists at all only on the f32 arm, which has to allocate and fill a second buffer
before it can start.

The TinyLlama f32 arm is 5.36 GB on a 16 GiB machine and it has been OOM-killed before.
These three runs survived with 5.2 GB reclaimable at the start and the watchdog attached; the
result should not be read as "this configuration is safe to run".

Prefill runs the same kernels at m=388 rather than m=1, and the 388-token q8_0 prefill is
1.24x the 160M model's own single-token decode rate at a comparable context. That is a much
worse batching payoff than the shape suggests, and I have not looked into why.

## Against llama.cpp on the same files

llama.cpp b8240 from homebrew, same GGUF files, `-ngl 0` to keep it off the GPU, greedy,
`-t 10`. Three invocations per point, transcript in `bench/results/llamacpp-ref.task23.txt`.

| model | context | inferrs, 10 threads | llama.cpp | ratio |
|---|---:|---:|---:|---:|
| Llama-160M | 37 | 155.0 | 365.4 | 2.36x |
| Llama-160M | 200 | 143.7 | 281.7 | 1.96x |
| Llama-160M | 800 | 118.6 | 209.9 | 1.77x |
| TinyLlama-1.1B | 37 | 35.7 | 59.6 | 1.67x |
| TinyLlama-1.1B | 200 | 34.4 | 56.2 | 1.63x |
| TinyLlama-1.1B | 800 | 31.9 | 44.6 | 1.40x |

llama.cpp is 1.4x to 2.4x ahead, and the gap closes as the model and the context grow.
Its own spread is wider than this engine's: 266 to 395 tok/s across three invocations at the
160M short-context point, against 154 to 156 here.

The thread-width finding above changes two rows. At the width each model actually prefers,
context 200, this engine reads 179.6 on the 160M model against llama.cpp's 281.7, which is
1.57x, and 53.9 on TinyLlama against 56.2, which is 1.04x. I did not sweep llama.cpp's
thread count, so that is this engine at its best width against llama.cpp at a width I picked
for it. Read the 1.04x as "the remaining gap on the 1.1B model is mostly thread width", not
as parity.

Peak RSS is not comparable and the transcript's numbers should not be quoted as a win.
llama.cpp reserved 2213 MiB on TinyLlama against 1069 MiB here, but it defaulted to its own
context length while this engine was given `--max-seq-len 512`, and the KV cache is sized
from that. Same for the prefill column in the transcript: the reference prompt is 6 tokens,
so llama.cpp's prompt-eval timer swings 3.5x across three runs and means nothing.
