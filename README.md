# inferrs

Llama inference on CPU, in Rust, reading unmodified llama.cpp GGUF files. No torch, no
ggml, no BLAS, no ONNX: the dependency list is `memmap2` for the file and `rayon` for the
thread pool, and `Cargo.toml` has nothing else in it. 1,925 lines of code.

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

## Why I built it

Three goals, in the order I cared about them.

Run a real model end to end with no ML dependencies, on files I did not produce. The parser
reads what llama.cpp writes, and correctness is a token and logit diff against a
known-good engine rather than against my own encoder.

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

Decode throughput against context length, tok/s. Idle 91.9% to 95.4% during these runs, and
min and max were within 1.5% of the median at every point.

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
