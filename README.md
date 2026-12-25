# inferrs

[![CI](https://github.com/tamirkifle/mini-rust-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/tamirkifle/mini-rust-inference/actions/workflows/ci.yml)

A minimal Llama inference engine written from scratch in Rust to run unmodified GGUF models directly on the CPU.

The project has one dependency, `memmap2`, to memory-map weights. No PyTorch, no GGML, and no BLAS.

The rest is written from scratch: GGUF parsing, quantized matrix multiplication, the thread team it runs on, and a SentencePiece BPE tokenizer built straight from the model metadata.

---

## Design Highlights

* **Runs Q8_0 weights directly in memory:** Keeps weights quantized rather than unpacking to f32 at load time, using **3.8x less memory** (244 MB vs. 916 MB) and decoding **2.3x to 3.0x faster**.
* **Instant mmap loading:** Maps model files instantly (~0.01s), deferring actual page loads to OS page faults during the initial prompt prefill.
* **Fast CPU matrix math:** On one thread, splitting each dot product across 8 accumulators took the decode matmul from **41.49 ms to 5.43 ms**, and eight threads took it to **1.56 ms**. Computing directly on Q8_0 blocks, four output rows per pass in NEON, AVX2 or AVX-512 VNNI, brings it down to **0.46 ms** without external BLAS.
* **Threads that wait by spinning:** A decode step is dozens of kernels of 20 to 400 microseconds. Handing one to eight threads costs 6 microseconds here, where rayon took 65 to 71.
* **Self-contained pipeline:** Implements the full inference stack (BPE tokenizer, GQA, RMSNorm, RoPE, SwiGLU, and samplers) without external ML libraries.
* **Verified against llama.cpp:** Matches `llama.cpp` token-for-token on prompt encoding (4/4) and produces exact character-for-character generation on 3/4 test prompts with Llama-160M and 2/4 with TinyLlama. All three misses are near-ties, with the top two logits less than 0.04 apart.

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
        Attn <--> KV[("f16 KV cache")]
        Attn --> FFN["RMSNorm, SwiGLU feed-forward"]
    end

    FFN --> Logits["Logits"]
    Logits --> Sample{"Sampling"}
    Sample -->|"next token"| Norm
```

* [`src/gguf/`](src/gguf/): Handles file memory mapping, parses the GGUF header, metadata, and tensor table, and handles dequantization routines for F32, F16, and Q8_0 tensors.
* [`src/tokenizer.rs`](src/tokenizer.rs): Builds a SentencePiece BPE tokenizer directly from GGUF metadata, eliminating the need to ship a separate vocabulary file.
* [`src/model/`](src/model/): Binds tensor names to weights and runs the forward pass through the transformer blocks.
* [`src/ops/`](src/ops/): Core math operations (RMSNorm, softmax, SiLU/SwiGLU, RoPE) along with two matrix multiplications: standard f32, and direct Q8_0 block dot products without unpacking, with kernels for NEON, AVX2 and VNNI.
* [`src/attention/`](src/attention/): Grouped-query attention over a half-precision KV cache that stores each head's rows together, with causal masking.
* [`src/threads.rs`](src/threads.rs): The thread team. Workers spin between kernels and park when a session goes idle.
* [`src/session.rs`](src/session.rs): Drives the autoregressive decode loop and manages KV cache state between generation steps.
* [`src/sampling.rs`](src/sampling.rs): Token selection strategies supporting greedy decoding, temperature scaling, top-k, and top-p sampling.
* [`src/compare.rs`](src/compare.rs): Runs llama.cpp alongside inferrs on identical prompts and shows the first place their text differs, with inferrs's own gap between its top two logits there.
* [`src/bench.rs`](src/bench.rs): Hardware probing and context length sweeps for throughput benchmarking.

---

## Benchmarks

All numbers measured with Q8_0 weights using greedy sampling (median of 3 runs of 3 passes each).

| Model | ctx 95 | ctx 319 | ctx 831 | Falloff | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Llama-160M-Chat-v1** (Q8_0) | 521.1 tok/s | 475.7 tok/s | 369.6 tok/s | -29.1% | 244 MB |
| **TinyLlama-1.1B-Chat** (Q8_0) | 82.1 tok/s | 79.8 tok/s | 73.5 tok/s | -10.5% | 1,235 MB |

* **Prefill:** 1,882 to 2,206 tok/s on Llama-160M and 281 to 331 tok/s on TinyLlama, for prompts of 32 to 768 tokens.
* **The Q8_0 advantage:** Reading weights in place, instead of dequantizing to f32 at load, uses **3.8x less memory** and decodes **2.3x to 3.0x faster** on Llama-160M:

| Weights | Load | Decode ctx 95 | Decode ctx 831 | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| q8_0 | 0.01s | 521.1 tok/s | 369.6 tok/s | 244 MB |
| f32 | 0.09s | 174.1 tok/s | 163.8 tok/s | 916 MB |

For detailed hardware benchmarks, including where a token's time goes, llama.cpp on the same files, and two x86 servers, see [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

*Measured on an M1 Pro MacBook Pro (8P + 2E cores, 16 GB RAM, macOS 15.7.1) using 8 threads, one per performance core. The machine was 83% to 87% idle before each run.*

---

## Validation Against llama.cpp

The `compare` subcommand runs test prompts through both `inferrs` and `llama.cpp` (CPU mode, greedy sampling) on the same GGUF file and reports where the prompt token IDs or the generated text differ. Tested against llama.cpp build 8240 (`d088d5b74`).

```bash
cargo run --release -- compare llama-160m-chat-v1.q8_0.gguf --ref $(which llama-completion)
```

**Results on the two test models:**

* **Tokenization:** All 4 test prompts produce identical token IDs (4/4).
* **Generation:** 3 of 4 continuations match character-for-character over 24 decode steps on Llama-160M, and 2 of 4 on TinyLlama.
* **Rounding differences:** Each miss starts at a token where the top two logits are almost equal: 0.0397 apart on Llama-160M, 0.0076 and 0.0018 on TinyLlama. TinyLlama matched 3 of 4 before attention went to eight accumulators and a half-precision cache. With f32 weights those two changes move the logits by 1e-6 and 5e-4 relative L2.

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
