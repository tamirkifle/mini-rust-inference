# README transcript, 2026-09-02 03:37, one invocation
# CPU usage: 3.87% user, 2.97% sys, 93.15% idle 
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
