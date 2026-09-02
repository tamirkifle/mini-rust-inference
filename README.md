# inferrs

Llama inference on CPU, in Rust, reading unmodified llama.cpp GGUF files. No torch, no
ggml, no BLAS: the dependency list is `memmap2` for the file and `rayon` for the thread
pool, and `Cargo.toml` has nothing else in it. 2,342 lines of code.

```
$ inferrs generate models/Llama-160M-Chat-v1.Q8_0.gguf \
    --prompt 'The capital of France is' -n 60 --stats
 Paris.


Context:
The French capital is Paris. The capital city of France is Paris. The capital city of France is Paris. The capital city of France is Paris.

The capital city of France is Paris. The capital city of France is Paris. The capital city of
load     0.01s
prefill  6 tokens in 0.03s (180.1 tok/s)
decode   60 tokens in 0.39s (152.7 tok/s) at context 65 on 10 threads
peak rss 167.3 MB
```

That is the second of three invocations. The first one read 36.2 tok/s on the prefill line,
because the weights are mmapped and nothing had faulted them in yet, and decode moved
between 145.9 and 155.3 across the three. Nothing below quotes a single run. The repetition
in the text is the 160M model, not the engine.

## What it is

Twelve areas, and they add up to the 2,342 above.

- `src/gguf/`, 485 lines. mmap, header, metadata KV, tensor table, F32/F16/Q8_0 dequant.
- `src/model/`, 352 lines. Binds tensor names to weights, runs the block and the forward.
- `src/main.rs`, 294 lines. Argument parsing and the four subcommands.
- `src/bench.rs`, 249 lines. Host probe, context sweep, and the report `inferrs bench`
  prints.
- `src/compare.rs`, 197 lines. Drives llama.cpp over the same prompts and says where the
  two engines part company.
- `src/tokenizer.rs`, 194 lines. SentencePiece BPE built out of the GGUF metadata, so there
  is no vocab file to ship or to get out of sync.
- `src/ops/`, 170 lines. rmsnorm, softmax, silu/swiglu, rope, and two matmuls: f32 NT, and
  Q8_0 weights against an f32 activation without dequantizing first.
- `src/session.rs`, 129 lines. The decode loop that carries the KV cache between steps.
- `src/attention/`, 125 lines. Grouped-query attention over an f32 KV cache, one
  implementation, no fast path.
- `src/sampling.rs`, 87 lines. Greedy, temperature, top-k, top-p.
- `src/threads.rs`, 50 lines. The capped rayon pool that decode runs in.
- `src/lib.rs`, 10 lines.

446 of those lines, 19% of the crate, are `bench` and `compare`: the two subcommands that
measure the other 1,896. That split is deliberate, and the next section is why.

## Why I built it

Three goals, in the order I cared about them.

Run a real model end to end with no ML dependencies, on files I did not produce. The parser
reads what llama.cpp writes, and the correctness gate is a token and logit diff against
`mini-rust-inference`, an earlier and much larger engine of mine whose own token IDs were
checked against llama.cpp.

Keep it inside the machine's memory by never dequantizing at load. Weights stay Q8_0 and
mmapped and the matmul reads them in place. `--weights f32` exists to make that decision
measurable, not because anything needs it.

Measure honestly enough that the numbers survive being checked later: a median of three
invocations, the machine's idle fraction alongside, and the context length quoted next to
every throughput figure. Full reasoning in `bench/FINDINGS.md`, including the parts that
came out worse than expected.

## Results

One machine for all of it: MacBookPro18,3, M1 Pro, 8 performance cores plus 2 efficiency,
16 GiB, macOS, aarch64. Every figure is a median of three separate process invocations.

Decode throughput against context length, tok/s. Idle 91.3% to 95.4% during these runs. Min
and max sit within 1.25% of the median at every point but TinyLlama at ctx 200 and 160M f32
at ctx 37, where one of the three runs came in 1.7% and 1.8% high.

| model | weights | ctx 37 | ctx 200 | ctx 400 | ctx 800 | falloff |
|---|---|---:|---:|---:|---:|---:|
| Llama-160M | q8_0 | 155.0 | 143.7 | 132.6 | 118.6 | -23.5% |
| Llama-160M | f32 | 93.0 | 86.7 | 84.2 | 77.6 | -16.6% |
| TinyLlama-1.1B | q8_0 | 35.7 | 34.4 | 33.5 | 31.9 | -10.6% |

What not dequantizing is worth. Prefill is a 388-token prompt at `-n 1`, and RSS is the
peak for that run. Idle 93.3% to 94.6%.

| model | weights | load | prefill | peak RSS |
|---|---|---:|---:|---:|
| Llama-160M | q8_0 | 0.00s | 192.3 tok/s | 197 MiB |
| Llama-160M | f32 | 0.08s | 128.3 tok/s | 840 MiB |
| TinyLlama-1.1B | q8_0 | 0.01s | 39.0 tok/s | 1116 MiB |
| TinyLlama-1.1B | f32 | 0.51s | 23.8 tok/s | 5377 MiB |

Against llama.cpp build 8240 (`d088d5b74`) from homebrew, same GGUF files, `-ngl 0` to keep
it off the GPU, greedy, `-t 10` against this engine's default 10. Idle 89.8% to 93.9%.

| model | context | inferrs | llama.cpp | ratio |
|---|---:|---:|---:|---:|
| Llama-160M | 37 | 155.0 | 365.4 | 2.36x |
| Llama-160M | 800 | 118.6 | 209.9 | 1.77x |
| TinyLlama-1.1B | 37 | 35.7 | 59.6 | 1.67x |
| TinyLlama-1.1B | 800 | 31.9 | 44.6 | 1.40x |

llama.cpp is 1.4x to 2.4x ahead and the gap closes as the model and the context grow. Its
own spread across three invocations is wider than this engine's: 266 to 395 tok/s at the
160M short-context point, against 154 to 156 here.

## What I learned

**A bare tok/s figure means nothing here.** Attention is f32 and linear in context, so the
arm that quotes best in the first table is also the one that decays worst. Quantizing the
weights takes work out of the constant term and leaves the linear one alone: the same 763
tokens of context cost 2.60 µs/token on the q8_0 arm against 2.80 µs/token on the f32 arm.

**Not dequantizing is worth 4.8x memory, and the load column measures nothing.** `load` at
0.01s is not a fast load, it is an absent one: mmapped weights are never touched at
startup, so the page faults land in the first forward pass instead. A load time exists at
all only on the f32 arm, which has to allocate and fill a second buffer before it starts.

**The f32 kernel was waiting on an adder, and the ladder says so.** Medians of three
release invocations at the decode shape, `[1, 4096]` against an `[11008, 4096]` weight: a
serial dot-product baseline at 41.75 ms, `matmul_nt` at 1.68 ms, `matmul_q8` at 0.69 ms. At
1024^3 the same order holds, at 893.62, 81.72 and 49.45 ms. Rayon is worth 4.77x to
`matmul_nt` on ten cores and Q8_0 another 2.4x on a quarter of the weight bytes. The
disassembly of the linked binary showed the dot product running one `fadd` per element on a
single dependency chain, 2.6 cycles apiece, because f32 addition is not associative and
LLVM may not split a `sum()`. Eight independent accumulators are worth 2.29x at 1024^3 and
2.98x at the decode shape with the thread count unchanged.

**The default thread width is past the optimum for both models.** Forced through
`INFERRS_DECODE_THREADS`, the 160M model peaks at 4 threads and TinyLlama at 8, so running
both on all 10 costs them 20% and 36%. Two optima 2x apart on one machine is why nothing in
the engine acts on this and why `DECODE_MAX_THREADS = 16` stays a cap rather than a tuned
constant. At its width TinyLlama's gap to llama.cpp closes to 1.04x, which reads as "the
gap is mostly thread width", not as parity.

**Token agreement alone is not a correctness gate.** `bench/harness/tokdiff.sh` runs twelve
greedy prompt/length pairs against the older engine and 9 of 12 match. All three misses are
near-ties: the oracle's own top-2 gap is 0.024 to 0.029 there and our error on those two
logits is 0.20 to 0.22, so Q8_0 activation rounding decides them rather than the model.
What says so is the f32 arm, at 9.0e-7 and 1.3e-6 relative L2 with the argmax agreeing 4
times out of 4. A wrong rope pairing or KV index would not disappear when the weights do.

## What it does not do

- No GPU, no server, no batching above 1 outside prefill, no concurrent sessions.
- F32, F16 and Q8_0 only. Q4_0, Q4_K and Q6_K are not implemented, so most
  `*-Q4_K_M.gguf` downloads will not load at all.
- The tokenizer needs `tokenizer.ggml.scores`. GPT-2-style `merges` vocabularies fail,
  which rules out SmolLM, Qwen, Phi and Llama-3. SmolLM2-135M sits in `models/` as the
  negative test for exactly that.
- Contexts past 800 tokens are untested. The sweep stops there because a 16 GiB machine
  stops it there, and `O(context)` attention means the interesting part is further out.
- Top-k and top-p are implemented and never timed. Every figure above is greedy.
- No throughput floor is enforced in the test suite. `forty_tokens_on_every_model` asserts only that the
  clock advanced, so `bench/FINDINGS.md` is the only guard against a decode regression.
- The harness is macOS-only, and every measurement here came off one laptop.

## Reproducing the numbers

The scripts in `bench/harness/` produced every table above and each writes its transcript
into `bench/results/`. They refuse to run below 70% idle, read CPU from `top -l 2` rather
than `ps`, and alternate A/B arms instead of running three of one and then three of the other.

```
bench/harness/context-sweep.sh Llama-160M-Chat-v1.Q8_0.gguf "160M q8" q8 32 195 395 795
bench/harness/bench.sh Llama-160M-Chat-v1.Q8_0.gguf "160M q8" 32 512 q8
bench/harness/llamacpp-ref.sh Llama-160M-Chat-v1.Q8_0.gguf 32 195 795
cargo bench --bench kernels
```

Run `bench/harness/watchdog.sh` alongside anything that touches TinyLlama at
`--weights f32`. That arm peaks at 5377 MiB on a 16 GiB machine and has been OOM-killed.

The Q8_0 dequant tests compare against `tools/gguf_q8_golden.py`, which is written from the
ggml spec and not from this crate. A round-trip through this crate's own encoder proves
self-consistency and would pass for any bijection between bytes and elements, which is how
the older engine shipped a Q4_0 reader that permuted every block and never failed a test.

## Building

```
cargo build --release
cargo test --all-targets
```

Rust 1.85, no build script, no features. 96 tests, of which the ones needing a GGUF skip
themselves when `models/` is absent, which is what CI does on ubuntu and macos-14. The model
files are not in the repo: `models/` is a gitignored symlink to Llama-160M-Chat-v1,
TinyLlama-1.1B-Chat-v1.0 and SmolLM2-135M, all Q8_0 from Hugging Face.

## License

MIT.
