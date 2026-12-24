# Limitations

Every performance figure in the README came off one laptop: MacBookPro18,3, M1 Pro, 8
performance cores plus 2 efficiency, 16 GiB, macOS 15.7.1, aarch64. This file says what
those numbers do not establish, and what the engine does not do.

## What it does not do

- No GPU, no server, no batching above 1 outside prefill, no concurrent sessions.
- F32, F16 and Q8_0 only. Q4_0, Q4_K and Q6_K are not implemented, so most
  `*-Q4_K_M.gguf` downloads will not load at all.
- The tokenizer needs `tokenizer.ggml.scores`. GPT-2-style `merges` vocabularies fail,
  which rules out SmolLM, Qwen, Phi and Llama-3. SmolLM2-135M sits in `models/` as the
  negative test for exactly that.
- Contexts past 831 tokens are untested. The sweep stops where a 16 GiB machine stops it,
  and `O(context)` attention means the interesting part is further out.
- Top-k and top-p are implemented and never timed. Every figure quoted is greedy.
- Nothing stops you running TinyLlama at `--weights f32`, which peaked at 5079.6 MB here
  and would not fit next to much else on a 16 GiB machine.
- `inferrs bench` reads total and free RAM from `sysctl` and `vm_stat` on macOS and from
  `/proc/meminfo` on Linux, and prints `unknown` on anything else. Core count, timings and
  peak RSS work everywhere.
- No throughput floor is enforced in the test suite. `forty_tokens_on_every_model` asserts
  only that the clock advanced, so a decode regression has to be caught by running
  `inferrs bench` and noticing.

## What the benchmark numbers do not establish

**A bare tok/s figure means nothing, and the falloff percentage is about the wrong term.**
The 160M model loses 30.9% between context 95 and 831; TinyLlama loses 10.6%. That is not
TinyLlama having better attention. In absolute terms the two cost nearly the same per token
of context, 4.13 µs against 4.40 µs, because attention is f32 and linear in context in both.
What differs is what sits underneath: at context 95 a TinyLlama token takes 27.2 ms in total
and a 160M token takes 6.8. A percentage falloff measures the denominator.

**The load column measures nothing.** `load 0.01s` is not a fast load, it is an absent one.
The weights are mmapped and untouched at startup, so the page faults land in the first
forward pass instead. A load time exists at all only on the f32 arm, which has to allocate
and fill a second buffer of four times the size before it can start.

**The thread-width optimum is not a property of the machine.** It moved when the matmul
changed, and 6 of 10 is not 6 of 128, so `DECODE_MAX_THREADS = 16` stays a cap that keeps a
128-core box from spawning 128 decode threads, rather than a tuned constant. The engine does
not pick the width itself.

**Method, for what it is worth.** Every figure is the median of three separate invocations,
each itself the median of three passes. The machine sat between 74.5% and 82.4% idle
throughout, read from the second sample of `top -l 2`; two invocations that dipped below 70%
were discarded and taken again. Across the three invocations the widest any point moved was
5.5% of its median. Neither `inferrs bench` nor `inferrs compare` checks whether your machine
is busy. The spread column is how you find out that it was.

## What the llama.cpp comparison does and does not establish

`inferrs compare` checks the two things llama.cpp will actually hand over: the prompt's token
ids, which it prints under `--verbose-prompt`, and the generated text. It scores 4/4 and 3/4
on both models against build 8240 (`d088d5b74`).

**Token agreement alone is not a correctness gate.** Both misses carry a top-2 logit gap
under 0.04, which is the shape a rounding difference makes. A wrong rope pairing or a wrong
KV index does not look like that, and it would not vanish on the f32 arm.

**Which prompt misses is a property of the file, not of the engine.** A second Q8_0
quantization of the same base model, with the same shapes and the same block layout but
different tensor bytes, scores 4/4 and 3/4 as well and misses on a different prompt, at a gap of 0.0407. Near-ties
are where two Q8_0 files disagree with each other, never mind with llama.cpp.

**No logit diff against llama.cpp is available at any price.** It emits no generated token
ids and no logits. The tighter number comes one hop removed: with `--weights f32` on both
sides, this engine's logits sit 5.8e-7 to 9.4e-6 relative L2 from `mini-rust-inference`, an
earlier and much larger engine by the same author, over 16 decode steps across two models and
two prompts, with the argmax agreeing 16 times out of 16. That engine's own token ids were
checked against llama.cpp. The chain holds, but it has a link in it, and that link is not an
independent implementation: it has the same author as this one.

**No speed comparison against llama.cpp.** `inferrs compare` checks agreement, not
throughput, and the throughput half has no measurement here worth quoting: `llama-bench
-ngl 0` on this laptop reports a `tg64` below this engine's own decode rate, with a
±9 tok/s standard deviation and `MTL,BLAS` in its backend column. Whatever that measures, it
is not llama.cpp on ten CPU threads, so no ratio is quoted.

## What the test suite does not cover

CI runs on ubuntu-latest and macos-latest, where `models/` does not exist. Of the 112 tests, the
74 unit tests run there and roughly 25 of the 38 integration tests skip. A green badge means
the crate builds and the unit tests pass, not that the model-backed half ran.

```
INFERRS_REQUIRE_MODELS=1 cargo test --all-targets
```

turns every one of those skips into a failure, which is the only way a broken `models/`
symlink stops looking like a pass.

The Q8_0 dequant tests compare against [`tools/gguf_q8_golden.py`](../tools/gguf_q8_golden.py),
which is written from the ggml spec and not from this crate. A round-trip through this crate's
own encoder would prove self-consistency and would pass for any bijection between bytes and
elements, which is how the older engine shipped a Q4_0 reader that permuted every block and
never failed a test.

## If you download the model from the README

The file behind that URL is a different Q8_0 conversion of the same base model. Same 111
tensors at the same shapes and the same block layout, so the throughput table holds, but it
carries 22 metadata keys against this copy's 38, starts its data section 972000 bytes further
in, and differs in 9.8% of its quantized bytes. Two consequences. `compare` misses on a
different prompt. And if you rename it into `models/` to give the test suite something to
load, the fixtures that pin an offset or a key count skip rather than run:
[`tests/models.rs`](../tests/models.rs) and [`tests/golden_q8.rs`](../tests/golden_q8.rs)
check the file's byte length before they assert anything, and print the length they wanted.
The rest of the suite, tokenizer tables and the logit bound included, runs against that file
and passes.
