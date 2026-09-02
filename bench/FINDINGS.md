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
| Llama-160M | f32 | 1.00e-6 | 3.34e-5 | 3681, agrees |
| TinyLlama-1.1B | q8 | 8.45e-3 | 0.205 | 3681, agrees |
| TinyLlama-1.1B | f32 | 1.69e-6 | 3.67e-5 | 3681, agrees |

The f32 rows read 9.00e-7 and 1.30e-6 before `matmul_nt` split its dot product across eight
accumulators. The q8 rows did not move by a single digit, because that path never calls
`matmul_nt`; only the f32 arm changed, and only in the direction a reordered sum against a
serially-summed reference would.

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

That f32 arm is also the gate the `matmul_nt` lane split had to clear, since it is the only
arm whose arithmetic changed. All eight 160M prompts, out to a 400-token decode and a
388-token prefill, still produce byte-identical ID streams against the old engine with
`--weights f32` on both sides: `bench/results/tokdiff.task25-f32.txt`. Reordering a
reduction moved the logits by 1.0e-6 relative and did not move a single greedy token.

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
sat between 91.9% and 95.4% across these runs; the harness refuses below 70%.

The f32 row was re-measured on its own after `matmul_nt` gained its lane split, at 91.3% to
93.9% idle, in `bench/results/context-sweep.Llama-160M-Chat-v1.Q8_0.task25.txt`. The two
q8_0 rows are from the earlier run and did not need repeating: that path calls `matmul_q8`
and `bench/harness/tokdiff.sh` returns the same nine of twelve token streams it did before.

```
FLAGS="--weights f32" bench/harness/context-sweep.sh \
  Llama-160M-Chat-v1.Q8_0.gguf "160M f32" f32 32 195 395 795
```

| model | weights | ctx 37 | ctx 200 | ctx 400 | ctx 800 | falloff |
|---|---|---:|---:|---:|---:|---:|
| Llama-160M | q8_0 | 155.0 | 143.7 | 132.6 | 118.6 | -23.5% |
| Llama-160M | f32 | 93.0 | 86.7 | 84.2 | 77.6 | -16.6% |
| TinyLlama-1.1B | q8_0 | 35.7 | 34.4 | 33.5 | 31.9 | -10.6% |

tok/s, median of three. Min and max are within 1.25% of the median at every point but
TinyLlama at ctx 200, where one run read 35.0 against a 34.4 median, 1.7% high, and 160M f32
at ctx 37, where 94.7 against a 93.0 median is 1.8% high on a 0.34 s run.

The f32 row is where the lane split shows up end to end: 48.8, 46.2, 45.1 and 43.4 tok/s
before it. That is 1.91x at ctx 37 and 1.79x at ctx 800, and the multiple shrinks because
attention is untouched and takes a growing share of the step.

So a bare throughput number is worthless here, and the arm that quotes best is the arm that
decays worst. The percentages disagree; the underlying cost does not. Divide the added
milliseconds per token by the 763 tokens of context between the first column and the last:

| model | weights | ms/tok at ctx 37 | ms/tok at ctx 800 | µs per context token |
|---|---|---:|---:|---:|
| Llama-160M | q8_0 | 6.45 | 8.43 | 2.60 |
| Llama-160M | f32 | 10.75 | 12.89 | 2.80 |
| TinyLlama-1.1B | q8_0 | 28.01 | 31.35 | 4.38 |

Those three slopes span 1.6x while the base costs span 4.3x. Attention is f32 in every arm
and linear in context, so quantizing the weights takes work out of the constant term and
leaves the linear one where it was. The 160M Q8_0 arm is 1.67x faster than its f32 arm at a
37-token context and 1.53x faster at 800, and the shrinking multiple is the same fact as the
steeper falloff. Before the lane split those two figures were 3.18x and 2.73x, so most of
what the Q8_0 kernel appeared to be winning was a latency-bound f32 kernel and not the
quantization.

The old engine measured 44% and 24% for these two arms rather than 23.5% and 16.6%. Same
direction, roughly half the magnitude, on a different attention implementation. I did not
chase the difference.

## The decode pool wants fewer threads than the machine has

`DECODE_MAX_THREADS = 16` is a cap carried over from the old engine, where decode peaked at
16 threads on four x86 machines spanning 20 to 128 hardware threads and lost up to half its
throughput past that. It is not a tuned value and it cannot bind on this 10-core laptop, so
decode here runs on all 10. That turns out to be the wrong width for both models.

Widths 1, 2, 4, 6, 8 and 10 forced through `INFERRS_DECODE_THREADS`, three invocations each,
widths and models alternated per run rather than swept one width at a time. n=195, context
200. Transcript: `bench/results/threads.task23.txt`.

```
for t in 1 2 4 6 8 10; do
  INFERRS_DECODE_THREADS=$t "${CARGO_TARGET_DIR:-target}"/release/inferrs generate \
    models/Llama-160M-Chat-v1.Q8_0.gguf --prompt "The capital of France is" \
    -n 195 --max-seq-len 512 --stats 2>&1 | grep '^decode'
done
```

| threads | Llama-160M | TinyLlama-1.1B |
|---:|---:|---:|
| 1 | 108.4 | 15.8 |
| 2 | 150.7 | 28.7 |
| 4 | **179.6** | 44.2 |
| 6 | 176.1 | 51.8 |
| 8 | 170.5 | **53.9** |
| 10 | 143.9 | 34.4 |

tok/s, median of three. Nine of the twelve points reproduced within 0.6 tok/s across the
three runs. The three that did not are all on the 160M model: 2.1 tok/s of spread at t=2,
1.2 at t=10, and 10.2 at t=8, where one run read 178.8 against a 170.5 median. TinyLlama's
widest spread at any width was 0.3.

The default width of 10 costs the 160M model 20% against its optimum of
4 and TinyLlama 36% against its optimum of 8. The two optima are also 2x apart on the
same machine, which is the task-22 caveat made concrete: the optimum moves with model size, not
with core count, so no single constant serves both. The old engine hit the same wall from
the other side, where its first TinyLlama sweep peaked at 32 while the 162M model peaked at
16.

The cliff at t=10 has an obvious suspect. This is an M1 Pro, 8 performance cores plus 2
efficiency cores, and rayon splits a band evenly across whatever width it is given. Two
bands land on cores several times slower than the other eight, and every layer waits for
them. I did not confirm that with per-core timings, so treat it as the likeliest reading of
a 36% drop between t=8 and t=10 rather than as a measured cause.

The old engine's other lesson here is about work thresholds, and this engine only half took it.
Its `AUTO_ROW_PARALLEL_MIN_WORK`, `AUTO_COL_PARALLEL_MIN_WORK` and Q8_0-direct thresholds were
all fitted on this same 8P+2E laptop, and none of them transferred: on the four x86 machines
the default settings ran at the wrong end of the curve and cost up to 2x. `matmul_nt` here
hands every output row to rayon with no threshold and no tunable, which costs something on a
tiny projection and costs nobody a re-tune per machine class. `matmul_q8` is the exception. It still
carries `PAR_MIN_WORK = 1 << 20` from the old repo's sweep, not re-measured for this crate, and
it is the one kernel a Q8_0 decode step actually runs. The threshold that survived is the one
with the least evidence behind it.

Nothing in the engine acts on the sweep above. The cap stays 16 and the default stays "all
cores",
because a constant fitted to one laptop is exactly the failure the 16 exists to avoid.
`INFERRS_DECODE_THREADS=4` is available and is worth 25% on the 160M model here.

## The kernel ladder

`benches/kernels.rs` times three ways to do the same product: a serial dot-product
baseline, `matmul_nt`, and `matmul_q8`. The last two are the kernels a forward pass runs,
one per weight dtype. Three separate release-build invocations, medians below, full
transcript in `bench/results/kernels.lanes.task25.txt`.

```
cargo bench --bench kernels
```

| rung | 1024^3 ms | GFLOP/s | decode ms | GFLOP/s | weight GB/s |
|---|---:|---:|---:|---:|---:|
| naive serial | 893.62 | 2.4 | 41.75 | 2.2 | 4.3 |
| matmul_nt | 81.72 | 26.3 | 1.68 | 53.8 | 107.4 |
| matmul_q8 | 49.45 | 43.4 | 0.69 | 130.6 | 69.4 |

The decode shape is `[1, 4096]` against an `[11008, 4096]` weight. Idle ran 77.9% to 88.9%
across the six invocations. Within-run spread was 1.00x to 1.19x everywhere except one
decode sample of `matmul_nt` at 2.12x, where 1.68 ms is a short enough interval that a
single scheduling event shows up in the ratio.

**The f32 reduction was latency-bound, and the disassembly now says so rather than the
guess this section used to carry.** Dump the *linked* release binary. `cargo rustc --emit
asm` is not usable here: under `lto = "thin"` codegen happens at link time, so the assembly
that flag prints is a pre-link module that does not match what runs. `objdump -d` on
`$CARGO_TARGET_DIR/release/deps/kernels-*` showed the inner loop as

```
fmul.4s v1, v1, v5     ; four products at a time
mov     s5, v1[3]      ; then unpacked straight back to scalars
mov     s17, v1[2]
...
fadd    s0, s0, s1     ; sixteen of these, each waiting on the last
fadd    s0, s0, s18
```

LLVM vectorized the multiplies and could not touch the adds. f32 addition is not
associative, Rust does not enable fast-math, and `sum()` over an iterator is one dependent
chain, so the only legal schedule is one `fadd` per element in order. 1024^3 is 1.07e9 of
them in 876 ms, or 2.6 cycles apiece at 3.2 GHz, which is f32 add latency on a Firestorm
core. The kernel was not slow because of memory or thread count. It was waiting on an adder.

**Eight accumulators is worth 2.29x at 1024^3 and 2.98x at the decode shape.** `LANES = 8`
independent partial sums, summed at the end, give LLVM eight chains it is allowed to
interleave. It emits three vector accumulators, 2 + 4 + 2 lanes wide, one `fadd` per
accumulator per iteration. Arms alternated, three invocations each:

| shape | one accumulator | eight | ratio |
|---|---:|---:|---:|
| `[1024, 1024]` x `[1024, 1024]` | 187.27 ms | 81.72 ms | 2.29x |
| `[1, 4096]` x `[11008, 4096]` | 5.00 ms | 1.68 ms | 2.98x |

Thread count is identical on both arms, so that ratio is the lane split by itself. It is
not only the `--weights f32` path that collects it: F16 tensors are dequantized to f32 at
load and multiplied by this same kernel, so every F16 GGUF pays the old kernel's latency.

**There is still no fused multiply-add.** `fmla` appears nowhere in the binary. Contracting
`a * b + c` into one instruction changes the rounding, so Rust will not do it without
`f32::mul_add`, and the kernel spends an `fmul.4s` and an `fadd.4s` where llama.cpp's NEON
path spends one `vfmaq_f32`. Whether `mul_add` is faster here is unmeasured; on a core
without a hardware FMA it is a libm call and is much slower, so it is not a free swap.

**Rayon is worth 4.77x at 1024^3 and 8.35x at the decode shape**, measured on the
one-accumulator arm where it is the only variable. The larger figure at the smaller shape
is why `matmul_nt` splits output rows rather than input rows: at m = 1 there are no input
rows to split, and the kernel deleted in task 23 chunked 64 of them and so ran
single-threaded on every decode step it was given.

**Q8_0's advantage is bytes, not stream rate.** This table used to be read as showing decode
bandwidth-bound, on the grounds that the q8_0 rung moved 73 GB/s against the naive rung's
4.4. That reading does not survive the lane split: `matmul_nt` now streams its weight at
107.4 GB/s on the same machine, half again what `matmul_q8` reaches, so 69 GB/s is not a
ceiling anyone is hitting. Q8_0 still wins the decode shape by 2.4x, and it wins it on
reading a quarter of the bytes.

The ladder had four rungs before task 23, two of them cache-blocked at `TILE = 64`, and
they are gone because blocking lost: 120.08 ms against 83.52 at 1024^3 and 7.91 against
3.60 at decode, both to a plain stride-1 loop the compiler vectorized without help. The
tiled kernel those rungs timed had no caller in `src/` at all. Transcript for that run is
still in `bench/results/kernels.task23.txt`.

No AVX2 or NEON-intrinsic rung. This machine is aarch64, an x86 rung would never run here,
and the old engine carried a wrong AVX2 kernel for months for exactly that reason.

### What the lane split cost the test suite

Reordering a sum is a real arithmetic change, so `matmul_nt` is no longer bit-identical to a
naive dot product and the two unit tests that asserted it had to go. Picking a tolerance by
running the test and taking a number that passes is how a bound stops being a gate, so the
replacement is derived instead.

Recursive summation of k products has error at most `g(k) * sum|x_p y_p|`, with
`g(k) = k*u / (1 - k*u)` and `u = 2^-24` the f32 unit roundoff (Higham, *Accuracy and
Stability of Numerical Algorithms*, 2nd ed, §3.1). Splitting into LANES chains of k/LANES
each only lowers the constant, to `g(k/LANES + LANES - 1)`, so `g(k)` bounds both kernels.
Each carries its own error against the exact product, so their difference is at most
`2*g(k)`, and `2*g(k) < 2*k*u = k * f32::EPSILON` while `k*u` stays small. The tests assert
that, scaled per output by `sum|a_p w_p|`.

The bound is loose by construction: it is the worst case over adversarial rounding, and the
observed error on the five shapes tested is 0.15% to 1% of it. It catches a kernel that
drops or double-counts terms, which lands three to four orders of magnitude above the bound.
It would not catch a change that made the kernel 30x less accurate while still summing the
right products. Nothing in the suite catches that.

What did *not* need replacing is the property `bench/harness/tokdiff.sh` rests on. Rayon
splits output rows and never the lanes inside one, so a dot product sums in the same order
however many threads take the row, and `the_result_does_not_move_with_thread_count` pins
that directly by running the same product in a 1-thread and an 8-thread pool.

## Load, prefill and peak resident set

`bench/harness/bench.sh` per model per weight arm: a 6-token prompt with `-n 32` for load
and decode, then the 388-token prompt with `-n 1` so the wall clock is prefill. Three
invocations, medians below, transcript in `bench/results/bench.task23.txt`. The two f32 rows
were re-taken after the `matmul_nt` lane split, at 92.3% to 94.1% idle, in
`bench/results/bench.Llama-160M-Chat-v1.Q8_0.task25.txt` and
`bench.tinyllama-1.1b-chat-v1.0.Q8_0.task25.txt`.

| model | weights | load | prefill (388 tok) | peak RSS, short | peak RSS, 388 tok |
|---|---|---:|---:|---:|---:|
| Llama-160M | q8_0 | 0.00s | 192.3 tok/s | 156 MiB | 197 MiB |
| Llama-160M | f32 | 0.08s | 128.3 tok/s | 800 MiB | 840 MiB |
| TinyLlama-1.1B | q8_0 | 0.01s | 39.0 tok/s | 1069 MiB | 1116 MiB |
| TinyLlama-1.1B | f32 | 0.51s | 23.8 tok/s | 5331 MiB | 5377 MiB |

Read down one column at a time. In the 388-token column, Q8_0 direct costs 4.8x less memory
than dequantizing to f32 on TinyLlama and 4.3x less on the 160M model; the short-prompt column
reads 5.0x and 5.1x, because the f32 arm's extra buffer is a fixed cost and the
prompt-dependent part grows on both arms. The load column is not a speedup, though: the q8_0
load is absent rather than fast. Weights are mmapped and never touched at startup, so `load`
times opening a file and parsing a tensor table, and the page faults land on the first forward
pass instead. A load time exists at all only on the f32 arm, which has to allocate and fill a
second buffer before it can start.

Prefill on the f32 arms is 2.38x and 3.01x what it was before the lane split, against 54.0
and 7.9 tok/s. Prefill calls `matmul_nt` at m = 388, so it collects the same change decode
does. The load column is unchanged in what it measures but noisier than the table admits:
TinyLlama f32 read 2.02s, 0.51s and 0.51s across the three invocations, and that first
number is page-in, not dequantization.

The TinyLlama f32 arm peaks at 5377 MiB on a 16 GiB machine and it has been OOM-killed
before. These three runs survived with 6.6 GB reclaimable at the start and the watchdog
attached; the result should not be read as "this configuration is safe to run".

Prefill runs the same kernels at m=388 rather than m=1, and the 388-token q8_0 prefill is
1.24x the 160M model's own single-token decode rate at a comparable context. That is a much
worse batching payoff than the shape suggests, and I have not looked into why.

## Against llama.cpp on the same files

llama.cpp build 8240 (`d088d5b74`) from homebrew, same GGUF files, `-ngl 0` to keep it off
the GPU, greedy, `-t 10`. Three invocations per point, transcript in
`bench/results/llamacpp-ref.task23.txt`.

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

## Three findings from the old engine

These did not happen here. They happened in `mini-rust-inference`, the 11,073-line
implementation this repo is a rewrite of, and they are the reason several of the conventions
in `CLAUDE.md` are phrased the way they are. Nothing in this section was re-measured; the
first two are not even reproducible here, because this engine has no Q4_0 and no x86 kernel.

### A round-trip test that proved nothing

`dequantize_q4_0` wrote quant byte `j`'s low nibble to element `2j` and its high nibble to
`2j + 1`. ggml writes them to `j` and `j + 16`:

```c
/* ggml/src/ggml-quants.c, dequantize_row_q4_0, qk = 32 */
y[i*qk + j       ] = ((x[i].qs[j] & 0x0F) - 8) * d;
y[i*qk + j + qk/2] = ((x[i].qs[j] >>   4) - 8) * d;
```

The output was ggml's values permuted to `[0, 16, 1, 17, ...]`. A real Q4_0 file would have
loaded without a single error and produced garbage logits. Six read paths carried the bug and
every test passed, because the test encoder `create_q4_0_block` used the same convention as
the decoder. That test would have passed for *any* bijection between bytes and elements.

Which is why `tools/gguf_q8_golden.py` in this repo is written from the ggml spec and not
from this crate, and why the dequant tests compare against its output rather than against a
Rust encoder. A round-trip proves self-consistency. Only an independently derived vector
proves conformance. Q4_0 is not implemented here at all, so the specific bug cannot recur,
but the shape of it can.

### Tests that had never executed anywhere

`src/simd/` and `int8_avx2.rs` were `cfg(target_arch = "x86_64")`. Development was entirely
on aarch64, where those files do not compile, let alone run, and CI had never run because
nothing had been pushed. The first job on an x86 cluster failed in seconds:

```
---- ops::matmul::int8_avx2::tests::dot_handles_i8_min_on_one_side_only ----
assertion `left == right` failed: a = -127, b = i8::MIN
  left: -1040384
 right: 1040384
```

The kernel rewrote `a*b` as `abs(a) * sign_epi8(b, a)` so `vpmaddubsw` could take an
unsigned first operand, and `_mm256_sign_epi8` cannot negate `-128`. The documented
out-of-domain case was `a[k] == b[k] == -128`, read off the ISA and never measured, and it
was too narrow. Enumerating all 65,536 `(a, b)` pairs against the instruction semantics gave
exactly 128 wrong ones, and the rule covering exactly those is

> `b[k] == i8::MIN` **and** `a[k] < 0`

`a[k] == -128` alone is fine: `abs` yields `0x80`, which as `u8` is 128, which is what the
unsigned operand wants. `b[k] == -128` with `a[k] >= 0` is fine because nothing is negated.
Only the negation breaks. The earlier tests used uniform vectors, so each one exercised a
single `(a, b)` combination and a whole quadrant of the domain went unchecked.

### A 21x that was retracted

The old README's headline claim was that INT8 beat f32 by 21x at the decode shape
`[1, 4096] x [4096, 11008]`, 4.7 against 100.6 Gelem/s, "because the weight matrix fits in
L2 (512 KB INT8 vs 2 MB f32)". An audit re-ran it on a clean clone. The same shape, with not
one byte of INT8 code changed:

| baseline pairing | f32 | INT8 | ratio |
|---|---:|---:|:---:|
| best kernel per dtype | 21.95 | 90.63 | 4.13x |
| the kernels the INT8 forward path wired up | 21.83 | 20.46 | 0.94x |
| the committed transposed-view pattern | 0.135 | 20.56 | 150x |

The ratio spans 0.94x to 150x depending only on which f32 kernel you call the baseline, so
21x was never a property of INT8. It was a property of a comparison. The 150x row is where
the original number came from: `Tensor::transpose` only rewrote strides, so the matmul's
contiguity gate called `.contiguous()` inside the timed closure, and `.contiguous()` was a
per-element closure with a stride dot product and a `Vec::push`, 45,100,288 times, over a
44 KB-stride gather. 705 to 711 ms of layout fix-up against a 4.1 ms GEMM: 99.4% of the arm
was work the forward pass never performs.

The stated mechanism was wrong twice over. The matrix is 45 MB as INT8 and 180 MB as f32,
and the M1 Pro's whole system level cache is 24 MB, so neither fits anything.

Two defensible numbers survived. 4.13x for the memory argument, demonstrated rather than
asserted: the f32 kernel streamed weights at 43.9 GB/s and the INT8 kernel at 45.3 GB/s, the
same rate to within 3%, so the throughput advantage is the 4.00x byte advantage plus that
3%. And 0.94x for the code that actually shipped, where the parallel INT8 kernel reached
10.2 GB/s, 23% of that ceiling.

What the discipline looks like in practice is unglamorous. It is timing the thing the
forward pass calls rather than the fastest kernel in the crate, naming the baseline in the
same sentence as the ratio, and deleting a README row when the number does not survive. The
audit ended with four retractions out of sixteen claims checked, and the useful part was not
the retraction. It was finding out that the 21x had been measuring a
`transpose().contiguous()` that no inference run performs.

## What is not measured here

- One machine. MacBookPro18,3, M1 Pro, 8 performance cores plus 2 efficiency, 16 GiB,
  macOS. Every number above is aarch64. The old engine's x86 results are the only evidence
  in either repo that any of this transfers, and one of them was a wrong kernel.
- Idle across all the runs above ranged 88.6% to 95.4%. The harness floor is 70%. Numbers
  taken below that are not in this file and should not be added to it.
- Sampling. Everything here is greedy, `--temp 0` equivalent. Top-k and top-p are
  implemented and untimed.
- Batch size above 1 outside prefill. There is no server, no continuous batching, no
  concurrent sessions.
- Q4_0, Q4_K and Q6_K. F32, F16 and Q8_0 are the supported dtypes, so most
  `*-Q4_K_M.gguf` downloads will not load at all.
- Long contexts. The sweep stops at 800 tokens because `bench/harness/watchdog.sh` and a
  16 GiB machine stop it there, and attention being `O(context)` means the interesting part
  of the curve is past where this hardware goes.
- `tests/` has one weakened assertion, deliberately. `forty_tokens` used to require at least
  1.0 tok/s; sibling tests running in parallel in a debug build made that flaky, so it now
  only asserts that the clock advanced. There is no throughput floor enforced anywhere in
  the test suite. The numbers in this file are the only guard against a decode regression.
