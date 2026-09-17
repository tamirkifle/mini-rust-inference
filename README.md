# inferrs

[![CI](https://github.com/tamirkifle/inferrs/actions/workflows/ci.yml/badge.svg)](https://github.com/tamirkifle/inferrs/actions/workflows/ci.yml)

A minimalist Llama inference engine written from scratch in Rust, executing unmodified GGUF files directly on the CPU.

`Cargo.toml` lists exactly two dependencies: `memmap2` for file I/O and `rayon` for thread pooling, eight crates once resolved. No PyTorch, no GGML, no BLAS, no build script. The only C the crate calls is a single `getrusage`, for the peak-RSS line.

Everything else is implemented here: memory-mapped I/O, quantized linear algebra kernels, a capped decode thread pool, and a BPE tokenizer built directly from model metadata.

---

## Design Highlights

* **Zero-Dequantization Execution:** Q8_0 weights stay quantized in memory. Result: **3.4x less memory** (273 MB vs. 929 MB) and **1.5x faster decode** vs. f32.
* **Zero-Copy Loading:** `memmap2` maps the file instantly (0.01s). The actual cost is deferred to page faults during the initial cold prefill.
* **Multi-Accumulator Kernels:** Splitting the dot product 8 ways drops the decode matmul from **41.56 ms to 1.77 ms**. Reading Q8_0 blocks in place takes it to **0.68 ms**. Neither uses hand-written SIMD.
* **Zero ML Dependencies:** A complete standalone pipeline (SentencePiece BPE, GQA, RMSNorm, RoPE, SwiGLU, and samplers) without PyTorch or GGML.
* **llama.cpp Agreement:** Differential validation on the same file: **4/4 prompts tokenize identically, 3/4 continuations match exactly**, both misses under 0.04 logits.

---

## Architecture Overview

```mermaid
graph TD
    GGUF[("GGUF file")] -->|"mmap, no copy"| Parse["Header, metadata, tensor table"]
    Parse --> BPE["SentencePiece BPE"]
    Parse --> W[("Q8_0 weights<br/>never dequantized")]

    BPE -->|"token ids"| Norm
    W -.-> Norm

    subgraph block ["Transformer block, x N layers"]
        Norm["RMSNorm, Q/K/V, RoPE"] --> Attn["Grouped-query attention"]
        Attn <--> KV[("f32 KV cache")]
        Attn --> FFN["RMSNorm, SwiGLU feed-forward"]
    end

    FFN --> Logits["Logits"]
    Logits --> Sample{"Sampling"}
    Sample -->|"next token"| Norm
```

* [`src/gguf/`](src/gguf/): Handles file memory mapping, parses the GGUF header, metadata and tensor table, and provides dequantization routines for F32, F16, and Q8_0 tensors.
* [`src/tokenizer.rs`](src/tokenizer.rs): Builds a SentencePiece BPE tokenizer directly from the GGUF metadata, eliminating the need to ship a separate vocabulary file.
* [`src/model/`](src/model/): Binds tensor names to their loaded weights and orchestrates the forward pass through the transformer blocks.
* [`src/ops/`](src/ops/): Implements the core math operations (RMSNorm, softmax, SiLU/SwiGLU, and RoPE) along with two matrix multiplication kernels: an f32 kernel, and one that computes Q8_0 weights directly against f32 activations without dequantizing them first.
* [`src/attention/`](src/attention/): Computes grouped-query attention over an f32 KV cache, using a single implementation with no separate fast path.
* [`src/session.rs`](src/session.rs): Drives the autoregressive decode loop and preserves the KV cache state between token generation steps.
* [`src/sampling.rs`](src/sampling.rs): Provides token selection strategies, supporting greedy decoding, temperature scaling, top-k, and top-p sampling.
* [`src/compare.rs`](src/compare.rs): Runs llama.cpp alongside inferrs on identical prompts to pinpoint exactly where the outputs of the two engines diverge.
* [`src/bench.rs`](src/bench.rs): Probes the host system hardware and runs context length sweeps to generate the `inferrs bench` performance reports.

---

## Benchmarks

All figures use Q8_0 weights and greedy sampling, and each one is the median of three separate invocations, every one of those itself the median of three passes.

| Model | ctx 95 | ctx 319 | ctx 831 | Falloff | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Llama-160M-Chat-v1** (Q8_0) | 146.8 tok/s | 135.6 tok/s | 101.5 tok/s | -30.9% | 273 MB |
| **TinyLlama-1.1B-Chat** (Q8_0) | 36.7 tok/s | 35.6 tok/s | 32.8 tok/s | -10.6% | 1,247 MB |

* **Stable prefill:** Speed holds steady across the prompt lengths swept, 32 to 768 tokens: ~218 tok/s on the 160M, ~44 tok/s on TinyLlama. No point moved more than 5.5% of its median across the three invocations.
* **The Q8_0 advantage:** Reading weights in place, instead of dequantizing to f32 at load, uses **3.4x less memory** and decodes **1.5x faster**:

| Weights | Load | Decode ctx 95 | Decode ctx 831 | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| q8_0 | 0.01s | 146.8 tok/s | 101.5 tok/s | 273 MB |
| f32 | 0.09s | 95.9 tok/s | 74.1 tok/s | 929 MB |

For the hardware findings, including why 6 threads beat 10 and why the Q8_0 kernel wins at batch size one, see [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

*Benchmarked on a MacBookPro18,3 (M1 Pro, 8P + 2E cores), 16 GiB, macOS 15.7.1, aarch64, 10 decode threads. The machine held between 74.5% and 82.4% idle throughout.*

---

## Validation Against llama.cpp

The `compare` subcommand runs four prompts through both `inferrs` and `llama.cpp` (forced onto the CPU) with greedy sampling, off the same GGUF file, and reports where the two engines part company. Measured against homebrew's build 8240 (`d088d5b74`).

```bash
cargo run --release -- compare llama-160m-chat-v1.q8_0.gguf --ref $(which llama-completion)
```

**Results, on both models:**

* **Tokenization:** all four prompts produce identical prompt token IDs, 4/4.
* **Generation:** three of four continuations match character for character, over 24 decode steps each.
* **Quantization variance:** the single divergence on each model stems from a negligible top-2 logit gap, 0.0137 on the 160M and 0.0362 on TinyLlama. Both fall entirely within expected Q8_0 rounding margins, meaning the divergence is driven by the quantization format, not the engine itself.

*Note: because `llama.cpp` does not expose raw generated token IDs or logits via its CLI, a direct automated logit diff is not possible. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for details on what was measured instead and the constraints of that approach.*

---

## Quick Start

### Build and test

Compile the engine and run the test suite. Tests requiring a GGUF file will safely skip themselves if you have not downloaded a model yet.

```bash
cargo build --release
cargo test --all-targets
```

### Run inference

Download a Q8_0 model and run a generation pass. The `--stats` flag appends a summary of load time, prefill and decode throughput, and peak memory.

```bash
curl -LO https://huggingface.co/afrideva/Llama-160M-Chat-v1-GGUF/resolve/main/llama-160m-chat-v1.q8_0.gguf

cargo run --release -- generate llama-160m-chat-v1.q8_0.gguf \
    --prompt 'The capital of France is' -n 60 --stats
```

### Benchmarks and parity checks

Sweep across context lengths to reproduce the benchmark tables:

```bash
cargo run --release -- bench llama-160m-chat-v1.q8_0.gguf --repeat 3 -n 64
```

Run identical prompts through `llama.cpp` and diff the outputs. This requires a `llama.cpp` build on your PATH (`brew install llama.cpp` provides one):

```bash
cargo run --release -- compare llama-160m-chat-v1.q8_0.gguf --ref $(which llama-completion)
```

---

## Limitations

For hardware support, quantization constraints, and context boundaries, see [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

---

## License

MIT.
