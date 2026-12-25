# inferrs

[![CI](https://github.com/tamirkifle/mini-rust-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/tamirkifle/mini-rust-inference/actions/workflows/ci.yml)

A minimal Llama inference engine written from scratch in Rust to run unmodified GGUF models directly on the CPU.

The project uses just two dependencies: `memmap2` to memory-map weights and `rayon` for multithreading. No PyTorch, no GGML, and no BLAS.

The rest is written from scratch: GGUF parsing, quantized matrix multiplication, a decode path capped at 16 threads (the threads are rayon's), and a SentencePiece BPE tokenizer built straight from the model metadata.

---

## Design Highlights

* **Runs Q8_0 weights directly in memory:** Keeps weights quantized rather than unpacking to f32 at load time, using **3.4x less memory** (273 MB vs. 929 MB) and decoding **1.5x faster**.
* **Instant mmap loading:** Maps model files instantly (~0.01s), deferring actual page loads to OS page faults during the initial prompt prefill.
* **Fast CPU matrix math:** On one thread, splitting each dot product across 8 accumulators took the decode matmul from **41.45 ms to 5.38 ms**, and ten threads took it to **1.58 ms**. Computing directly on Q8_0 blocks brings it down to **0.66 ms** without external BLAS or SIMD intrinsics.
* **Self-contained pipeline:** Implements the full inference stack (BPE tokenizer, GQA, RMSNorm, RoPE, SwiGLU, and samplers) without external ML libraries.
* **Verified against llama.cpp:** Matches `llama.cpp` token-for-token on prompt encoding (4/4) and produces exact character-for-character generation on 3/4 test prompts, on each of two models; both misses are near-ties, with the top two logits less than 0.04 apart.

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

* [`src/gguf/`](src/gguf/): Handles file memory mapping, parses the GGUF header, metadata, and tensor table, and handles dequantization routines for F32, F16, and Q8_0 tensors.
* [`src/tokenizer.rs`](src/tokenizer.rs): Builds a SentencePiece BPE tokenizer directly from GGUF metadata, eliminating the need to ship a separate vocabulary file.
* [`src/model/`](src/model/): Binds tensor names to weights and runs the forward pass through the transformer blocks.
* [`src/ops/`](src/ops/): Core math operations (RMSNorm, softmax, SiLU/SwiGLU, RoPE) along with two matrix multiplication kernels: standard f32, and direct Q8_0 block dot products against f32 activations without unpacking.
* [`src/attention/`](src/attention/): Grouped-query attention over an f32 KV cache with causal masking.
* [`src/session.rs`](src/session.rs): Drives the autoregressive decode loop and manages KV cache state between generation steps.
* [`src/sampling.rs`](src/sampling.rs): Token selection strategies supporting greedy decoding, temperature scaling, top-k, and top-p sampling.
* [`src/compare.rs`](src/compare.rs): Runs llama.cpp alongside inferrs on identical prompts and shows the first place their text differs, with inferrs's own gap between its top two logits there.
* [`src/bench.rs`](src/bench.rs): Hardware probing and context length sweeps for throughput benchmarking.

---

## Benchmarks

All numbers measured with Q8_0 weights using greedy sampling (median of 3 runs of 3 passes each).

| Model | ctx 95 | ctx 319 | ctx 831 | Falloff | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Llama-160M-Chat-v1** (Q8_0) | 146.8 tok/s | 135.6 tok/s | 101.5 tok/s | -30.9% | 273 MB |
| **TinyLlama-1.1B-Chat** (Q8_0) | 36.7 tok/s | 35.6 tok/s | 32.8 tok/s | -10.6% | 1,247 MB |

* **Consistent prefill:** Throughput stays steady across prompt lengths from 32 to 768 tokens: ~218 tok/s on Llama-160M and ~44 tok/s on TinyLlama.
* **The Q8_0 advantage:** Reading weights in place, instead of dequantizing to f32 at load, uses **3.4x less memory** and decodes **1.5x faster**:

| Weights | Load | Decode ctx 95 | Decode ctx 831 | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| q8_0 | 0.01s | 146.8 tok/s | 101.5 tok/s | 273 MB |
| f32 | 0.09s | 95.9 tok/s | 74.1 tok/s | 929 MB |

For detailed hardware benchmarks, including thread scaling and why the Q8_0 kernel wins at batch size 1, see [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

*Measured on an M1 Pro MacBook Pro (8P + 2E cores, 16 GB RAM, macOS 15.7.1) using 10 decode threads.*

---

## Validation Against llama.cpp

The `compare` subcommand runs test prompts through both `inferrs` and `llama.cpp` (CPU mode, greedy sampling) on the same GGUF file and reports where the prompt token IDs or the generated text differ. Tested against llama.cpp build 8240 (`d088d5b74`).

```bash
cargo run --release -- compare llama-160m-chat-v1.q8_0.gguf --ref $(which llama-completion)
```

**Results on both test models:**

* **Tokenization:** All 4 test prompts produce identical token IDs (4/4).
* **Generation:** 3 of 4 continuations match character-for-character over 24 decode steps.
* **Rounding differences:** The single divergent token on each model came down to tiny top-2 logit differences (0.0137 on 160M, 0.0362 on TinyLlama), well within normal Q8_0 quantization and floating-point reassociation margins.

*Note: Because `llama.cpp` does not expose raw output logits via its CLI, token matching is parsed from stdout. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for details on the comparison setup.*

---

## Quick Start

### Build and test

Compile the project and run the test suite (tests that need local model files will skip automatically if none are downloaded):

```bash
cargo build --release
cargo test --all-targets
```

### Run inference

Download a Q8_0 model and run generation. The `--stats` flag outputs load time, prefill/decode throughput, and peak memory usage:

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

Run test prompts against `llama.cpp` and diff the output (requires `llama-completion` on your PATH, e.g. via `brew install llama.cpp`):

```bash
cargo run --release -- compare llama-160m-chat-v1.q8_0.gguf --ref $(which llama-completion)
```

---

## Limitations

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for supported quantization types, hardware constraints, and context limits.

---

## History

Until December 2026 this repository showed commit dates that did not match when the work was done. The history now has the real dates. This is a September 2026 rewrite of an engine I started in January 2026.

---

## License

MIT.
