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
