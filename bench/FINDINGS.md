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
