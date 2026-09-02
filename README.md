# inferrs

Llama inference on CPU, in Rust, reading unmodified llama.cpp GGUF files. No torch, no
ggml, no BLAS: the dependency list is `memmap2` for the file and `rayon` for the thread
pool, and `Cargo.toml` has nothing else in it. 1,795 lines of code.

```
$ inferrs generate models/Llama-160M-Chat-v1.Q8_0.gguf \
    --prompt 'The capital of France is' -n 60 --max-seq-len 512 --stats
 Paris.


Context:
The French capital is Paris. The capital city of France is Paris. The capital city of France is Paris. The capital city of France is Paris.

The capital city of France is Paris. The capital city of France is Paris. The capital city of
load     0.00s
prefill  6 tokens in 0.04s (166.9 tok/s)
decode   60 tokens in 0.40s (150.2 tok/s) at context 65 on 10 threads
peak rss 167.5 MB
```

One invocation, saved in `bench/results/readme-session.task24.txt`. An earlier run of the
same command read 175.8 tok/s, which is why nothing below quotes a single run. The
repetition is the 160M model, not the engine.

## What it is

- `src/gguf/`, 485 lines. mmap, header, metadata KV, tensor table, F32/F16/Q8_0 dequant.
- `src/ops/`, 194 lines. rmsnorm, softmax, silu/swiglu, rope, and three matmuls: f32 NN,
  f32 NT, and Q8_0 weights against an f32 activation without dequantizing first.
- `src/attention/`, 128 lines. Grouped-query attention over an f32 KV cache, one
  implementation, no fast path.
- `src/model/`, 352 lines. Binds tensor names to weights, runs the block and the forward.
- `src/tokenizer.rs`, 194 lines. SentencePiece BPE built out of the GGUF metadata, so there
  is no vocab file to ship or to get out of sync.
- `src/session.rs` and `src/sampling.rs`, 213 lines. The decode loop that carries the KV
  cache between steps, plus greedy, temperature, top-k and top-p.
- `src/main.rs`, `src/threads.rs` and `src/lib.rs`, 229 lines. Argument parsing and the two
  subcommands, plus the capped rayon pool that decode runs in.

Those seven numbers are the whole crate, and they add up to the 1,795 above.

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

Decode throughput against context length, tok/s. Idle 91.9% to 95.4% during these runs. Min
and max sit within 1.25% of the median at every point but TinyLlama at ctx 200, where one of
the three runs came in 1.7% high.

| model | weights | ctx 37 | ctx 200 | ctx 400 | ctx 800 | falloff |
|---|---|---:|---:|---:|---:|---:|
| Llama-160M | q8_0 | 155.0 | 143.7 | 132.6 | 118.6 | -23.5% |
| Llama-160M | f32 | 48.8 | 46.2 | 45.1 | 43.4 | -11.1% |
| TinyLlama-1.1B | q8_0 | 35.7 | 34.4 | 33.5 | 31.9 | -10.6% |

What not dequantizing is worth. Prefill is a 388-token prompt at `-n 1`, and RSS is the
peak for that run. Idle 93.3% to 94.6%.

| model | weights | load | prefill | peak RSS |
|---|---|---:|---:|---:|
| Llama-160M | q8_0 | 0.00s | 192.3 tok/s | 197 MiB |
| Llama-160M | f32 | 0.08s | 54.0 tok/s | 840 MiB |
| TinyLlama-1.1B | q8_0 | 0.01s | 39.0 tok/s | 1116 MiB |
| TinyLlama-1.1B | f32 | 0.92s | 7.9 tok/s | 5362 MiB |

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
tokens of context cost 2.60 µs/token on the q8_0 arm against 3.34 µs/token on the f32 arm.

**Not dequantizing is worth 4.8x memory, and the load column measures nothing.** `load` at
0.01s is not a fast load, it is an absent one: mmapped weights are never touched at
startup, so the page faults land in the first forward pass instead. A load time exists at
all only on the f32 arm, which has to allocate and fill a second buffer before it starts.

**The f32 kernel is the weak one, and the ladder now says so.** Medians of three release
invocations at the decode shape, `[1, 4096]` against an `[11008, 4096]` weight: a serial
dot-product baseline at 40.86 ms, `matmul_nt` at 4.89 ms, `matmul_q8` at 0.65 ms, spread
1.01x to 1.18x within a run. At 1024^3 the same order holds, at 876.70, 188.26 and 52.95
ms. Rayon is worth 4.7x to `matmul_nt` on ten cores and Q8_0 another 3.6x on a quarter of
the weight bytes. What neither f32 rung gets is vectorization: 2.4 GFLOP/s serial, against
the 25.7 GFLOP/s the same loop over a pre-transposed weight measured before that kernel was
deleted for having no caller. An f32 dot accumulating into one scalar cannot be
reassociated, which is the likely reason and is not confirmed against the disassembly.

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
`--weights f32`. That arm peaks at 5362 MiB on a 16 GiB machine and has been OOM-killed.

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
