# inferrs

[![CI](https://github.com/tamirkifle/inferrs/actions/workflows/ci.yml/badge.svg)](https://github.com/tamirkifle/inferrs/actions/workflows/ci.yml)

Llama inference on CPU, in Rust, reading unmodified llama.cpp GGUF files. No torch, no
ggml, no BLAS: the dependency list is `memmap2` for the file and `rayon` for the thread
pool, and `Cargo.toml` has nothing else in it.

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

In the order a prompt moves through them:

- [`src/gguf/`](src/gguf/). mmap, header, metadata KV, tensor table, F32/F16/Q8_0 dequant.
- [`src/tokenizer.rs`](src/tokenizer.rs). SentencePiece BPE built out of the GGUF metadata, so there is no vocab
  file to ship or to get out of sync.
- [`src/model/`](src/model/). Binds tensor names to weights, runs the block and the forward.
- [`src/ops/`](src/ops/). rmsnorm, softmax, silu/swiglu, rope, and two matmuls: f32 NT, and Q8_0 weights
  against an f32 activation without dequantizing first.
- [`src/attention/`](src/attention/). Grouped-query attention over an f32 KV cache, one implementation, no
  fast path.
- [`src/session.rs`](src/session.rs). The decode loop that carries the KV cache between steps.
- [`src/sampling.rs`](src/sampling.rs). Greedy, temperature, top-k, top-p.

The rest is the tooling around that path:

- [`src/main.rs`](src/main.rs). Argument parsing and the four subcommands.
- [`src/bench.rs`](src/bench.rs). Host probe, context sweep, and the report `inferrs bench` prints.
- [`src/compare.rs`](src/compare.rs). Drives llama.cpp over the same prompts and says where the two engines
  part company.
- [`src/threads.rs`](src/threads.rs). The capped rayon pool that decode runs in.

## Why it works this way

Three goals, in priority order.

Run a real model end to end with no ML dependencies, on files this project did not write.
The parser reads what llama.cpp writes, and `inferrs compare` puts the two engines side by
side on the same file.

Keep it inside the machine's memory by never dequantizing at load. Weights stay Q8_0 and
mmapped and the matmul reads them in place. `--weights f32` exists to make that decision
measurable, not because anything needs it.

Measure honestly enough that the numbers survive being checked later. That is why measuring
is a subcommand and not a script run once: `inferrs bench --repeat 3` prints a median and a
spread, and every throughput number below carries the context length it was taken at.

## Results

One machine for all of it: MacBookPro18,3, M1 Pro, 8 performance cores plus 2 efficiency,
16 GiB, macOS 15.7.1, aarch64. Every figure is the median of three separate invocations,
each of which is itself the median of three passes. The machine sat between 74.5% and 82.4%
idle throughout, read from the second sample of `top -l 2`; two invocations that dipped
below 70% were discarded and taken again.

One of the six, verbatim:

```
$ inferrs bench models/Llama-160M-Chat-v1.Q8_0.gguf --repeat 3 -n 64
machine
  cores   10 logical
  memory  17.2 GB total, 4.9 GB free
  os      macos aarch64

model   Llama-160M-Chat-v1.Q8_0.gguf
  load    0.01s
  decode  10 threads

throughput  64 decode steps per row, median of 3 passes, spread is max - min
   prompt  prefill tok/s   spread    context  decode tok/s   spread
       32          217.6    102.6         95         146.8      6.3
      256          219.7      3.6        319         133.7      7.8
      768          215.7      5.4        831         100.8      6.0

peak rss  273.3 MB
```

The 102.6 in the first spread column is the only interesting number on that screen. It is
the first pass of the run paying for the page faults on 165 MiB of mmapped weights; every
row after it holds a spread under 8. Same effect as the cold prefill in the session at the
top of this file, measured a second way.

Both models, Q8_0 weights, decode tok/s:

| model | ctx 95 | ctx 319 | ctx 831 | falloff | peak RSS |
|---|---:|---:|---:|---:|---:|
| Llama-160M | 146.8 | 135.6 | 101.5 | -30.9% | 273 MB |
| TinyLlama-1.1B | 36.7 | 35.6 | 32.8 | -10.6% | 1247 MB |

Across the three invocations the widest any point moved was 5.5% of its median, the 160M at
context 831 reading 100.8 to 106.3. Prefill was flat in prompt length over this range:
215.7 to 219.7 tok/s on the 160M, 43.3 to 44.3 on TinyLlama.

The same 160M file with `--weights f32`, which dequantizes the whole thing at load:

| weights | load | decode ctx 95 | decode ctx 831 | peak RSS |
|---|---:|---:|---:|---:|
| q8_0 | 0.01s | 146.8 | 101.5 | 273 MB |
| f32 | 0.09s | 95.9 | 74.1 | 929 MB |

## Where it agrees with llama.cpp, and where it does not

`inferrs compare` runs four prompts through both engines greedily, off the same GGUF file,
with llama.cpp forced onto the CPU. It checks the two things llama.cpp will actually hand
over: the prompt's token ids, which it prints under `--verbose-prompt`, and the generated
text. Against build 8240 (`d088d5b74`) from homebrew:

```
$ inferrs compare models/Llama-160M-Chat-v1.Q8_0.gguf --ref /opt/homebrew/bin/llama-completion
compare  Llama-160M-Chat-v1.Q8_0.gguf
  reference  /opt/homebrew/bin/llama-completion
  steps      24 per prompt, greedy, CPU only

  prompt                                   prompt tokens continuation
  "The capital of France is"               6/6           identical, 96 chars
  "Once upon a time, in a small village,"  11/11         identical, 93 chars
  "Question: What is 2 + 2? Answer:"       13/13         identical, 44 chars
  "The three primary colors are red,"      8/8           diverges at char 18

  "The three primary colors are red," from char 18
    step 5, inferrs top-2 logit gap there was 0.0137
    reference   The three primary colors are red, blue, and
    inferrs    \n\n\nThe three primary colors are red, blue, a

4/4 prompts tokenize identically, 3/4 continuations agree
```

TinyLlama scores the same 4/4 and 3/4 and diverges on the same prompt, at step 23, with a
top-2 gap of 0.0362. Both misses are near-ties. A gap of 0.01 to 0.04 logits is inside what
Q8_0 activation rounding moves, so those two steps are decided by the quantization rather
than by the model.

Which prompt misses is a property of the file, not of the engine. A second Q8_0
quantization of the same base model, same shapes and same block layout but different
tensor bytes, scores 4/4 and 3/4 as well and misses on `"The capital of France is"`
instead, at a gap of 0.0407. Near-ties are where two Q8_0 files disagree with each other,
never mind with llama.cpp.

That is as close as a direct comparison gets, and it is worth being exact about how close
that is. llama.cpp emits no generated token ids and no logits, so a logit diff against it
is not available at any price. The tighter number comes one hop removed: with `--weights
f32` on both sides, this engine's logits sit 5.8e-7 to 9.4e-6 relative L2 from
`mini-rust-inference`, an earlier and much larger engine by the same author, over 16 decode
steps across two models and two prompts, with the argmax agreeing 16 times out of 16. That
engine's own token ids were checked against llama.cpp. The chain holds, but it has a link
in it, and that link is not an independent implementation: it has the same author as this
one.

## Reading the numbers

**A bare tok/s figure means nothing here, and the falloff percentage is about the wrong
term.** The 160M model loses 30.9% between context 95 and 831; TinyLlama loses 10.6%. That
is not TinyLlama having better attention. In absolute terms the two cost nearly the same
per token of context, 4.13 µs against 4.40 µs, because attention is f32 and linear in
context in both. What differs is what sits underneath: at context 95 a TinyLlama token
takes 27.2 ms in total and a 160M token takes 6.8. A percentage falloff measures the
denominator.

**Not dequantizing is worth 3.4x memory and 1.5x decode, and the load column measures
nothing.** `load 0.01s` is not a fast load, it is an absent one. The weights are mmapped
and untouched at startup, so the page faults land in the first forward pass instead, which
is what the 102.6 tok/s prefill spread and the 36.2 tok/s cold prefill above are both
showing. A load time exists at all only on the f32 arm, which has to allocate and fill a
second buffer of four times the size before it can start.

**Token agreement alone is not a correctness gate.** `inferrs compare` scores 3/4 on both
models, and both misses carry a top-2 logit gap under 0.04, which is the shape a rounding
difference makes. A wrong rope pairing or a wrong KV index does not look like that, and it
would not vanish on the f32 arm, where the logits match the older engine to within 1e-5.

## Tuning the thread count

**The default thread width is past the optimum for both models.** Forced through
`INFERRS_DECODE_THREADS` at context 831, both peak at 6 of this machine's 10: the 160M runs
125.4 tok/s at 6 against 104.0 at 10, TinyLlama 43.2 against 32.8. Using every core costs
them 17% and 24%. Set the variable on the command that runs the model:

```
INFERRS_DECODE_THREADS=6 inferrs generate models/Llama-160M-Chat-v1.Q8_0.gguf \
    --prompt 'The capital of France is' -n 60 --stats
```

The `--stats` line reports the width it decoded at, so a typo in the variable name shows up
there. The engine does not pick the width itself, because the optimum is not a property of
the machine. It moved when the matmul changed, and 6 of 10 is not 6 of 128, so
`DECODE_MAX_THREADS = 16` stays a cap, which keeps a 128-core box from spawning 128 decode
threads, rather than a tuned constant.

## Notes on the kernels

**The f32 kernel was waiting on an adder.** [`cargo bench --bench kernels`](benches/kernels.rs) runs a serial
one-accumulator dot product against the two matmuls the engine ships. Medians of three
release invocations at the decode shape, `[1, 4096]` against an `[11008, 4096]` weight:
41.56 ms, 1.77 ms, 0.68 ms. At 1024³ the same order holds, at 882.81, 74.23 and 44.03 ms.
f32 addition is not associative, so a `sum()` over a dot product compiles to one dependency
chain of `fadd`s at about 2.6 cycles each and LLVM is not allowed to split it; `matmul_nt`
keeps eight accumulators so that it can. The Q8_0 rung takes the last 2.6x by reading a
quarter of the weight bytes: at the decode shape it moves 71.4 GB/s of Q8_0 blocks against
`matmul_nt`'s 101.4 GB/s of f32 and still finishes first, because at batch 1 the weight
bytes are the work.

## What it does not do

- No GPU, no server, no batching above 1 outside prefill, no concurrent sessions.
- F32, F16 and Q8_0 only. Q4_0, Q4_K and Q6_K are not implemented, so most
  `*-Q4_K_M.gguf` downloads will not load at all.
- The tokenizer needs `tokenizer.ggml.scores`. GPT-2-style `merges` vocabularies fail,
  which rules out SmolLM, Qwen, Phi and Llama-3. SmolLM2-135M sits in `models/` as the
  negative test for exactly that.
- No speed comparison against llama.cpp. `inferrs compare` checks agreement, not
  throughput, and the throughput half has no measurement here worth quoting: `llama-bench
  -ngl 0` on this laptop reports a `tg64` below this engine's own decode rate, with a
  ±9 tok/s standard deviation and `MTL,BLAS` in its backend column. Whatever that
  measures, it is not llama.cpp on ten CPU threads, so no ratio is quoted here.
- Contexts past 831 tokens are untested. The sweep stops where a 16 GiB machine stops it,
  and `O(context)` attention means the interesting part is further out.
- Top-k and top-p are implemented and never timed. Every figure above is greedy.
- `inferrs bench` reads total and free RAM from `sysctl` and `vm_stat` on macOS and from
  `/proc/meminfo` on Linux, and prints `unknown` on anything else. Core count, timings and
  peak RSS work everywhere.
- No throughput floor is enforced in the test suite. [`forty_tokens_on_every_model`](tests/generate.rs) asserts
  only that the clock advanced, so a decode regression has to be caught by running
  `inferrs bench` and noticing.
- Nothing stops you running TinyLlama at `--weights f32`, which peaked at 5079.6 MB here
  and would not fit next to much else on a 16 GiB machine.
- Every measurement above came off one laptop.

## Reproducing the numbers

Two commands and a 165 MiB download:

```
cargo build --release
curl -LO https://huggingface.co/afrideva/Llama-160M-Chat-v1-GGUF/resolve/main/llama-160m-chat-v1.q8_0.gguf
target/release/inferrs bench llama-160m-chat-v1.q8_0.gguf --repeat 3 -n 64
target/release/inferrs compare llama-160m-chat-v1.q8_0.gguf --ref $(which llama-completion)
```

A fresh clone ran exactly that. It read 154.3, 142.0 and 104.1 tok/s at the three contexts
against the 146.8, 135.6 and 101.5 in the table above, on a laptop that happened to be
quieter. That difference is the machine, and it is why the table is a median of
three.

Two things about that download. The transcripts above write `inferrs` for
`target/release/inferrs` and name `models/`, a gitignored symlink to local copies, so the
paths differ. And the second command needs a llama.cpp build on your PATH; `brew install
llama.cpp` provides one.

The file behind that URL is a different Q8_0 conversion of the same base model. Same 111
tensors at the same shapes and the same block layout, so the throughput table holds, but it
carries 22 metadata keys against this copy's 38, starts its data section 972000 bytes
further in, and differs in 9.8% of its quantized bytes. Two consequences. `compare` misses
on a different prompt. And if you rename it into `models/` to give the test suite something
to load, the fixtures that pin an offset or a key count skip rather than run: [`tests/models.rs`](tests/models.rs)
and [`tests/golden_q8.rs`](tests/golden_q8.rs) check the file's byte length before they assert anything, and print
the length they wanted. The rest of the suite, tokenizer tables and the logit bound included,
runs against that file and passes.

Neither command checks whether your machine is busy. The spread column is how you find out
that it was. The two figures above that these commands do not cover are the kernel ladder,
which is `cargo bench --bench kernels`, and the thread-width sweep, which is
`INFERRS_DECODE_THREADS=6 inferrs bench <model> --contexts 768 -n 64 --repeat 3`.

The Q8_0 dequant tests compare against [`tools/gguf_q8_golden.py`](tools/gguf_q8_golden.py), which is written from the
ggml spec and not from this crate. A round-trip through this crate's own encoder proves
self-consistency and would pass for any bijection between bytes and elements, which is how
the older engine shipped a Q4_0 reader that permuted every block and never failed a test.

Its output is checked in under [`tests/golden/`](tests/golden/), so `cargo test` needs no Python. Regenerating
that, or the tensor tables under [`tests/data/`](tests/data/), runs the two scripts in [`tools/`](tools/), and both
of those want numpy. The crate has no Python dependency of its own.

## Building

```
cargo build --release
cargo test --all-targets
```

Rust 1.85, no build script, no features. 112 tests, of which the ones needing a GGUF skip
themselves when `models/` is absent or holds a different conversion. That is what
[CI](.github/workflows/ci.yml) does on ubuntu-latest and macos-14, so a green badge means the
crate builds and the 74 unit tests pass, not that the model-backed half ran.

```
INFERRS_REQUIRE_MODELS=1 cargo test --all-targets
```

turns every one of those skips into a failure, which is the only way a broken symlink stops
looking like a pass. The model files are not in the repo: `models/` is a gitignored symlink to
Llama-160M-Chat-v1, TinyLlama-1.1B-Chat-v1.0 and SmolLM2-135M, all Q8_0 from Hugging Face.

## License

MIT.
