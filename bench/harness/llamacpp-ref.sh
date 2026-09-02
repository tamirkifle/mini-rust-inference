#!/usr/bin/env bash
# llama.cpp decode and prefill on the SAME model file, the SAME prompt and the
# SAME -n, so the README's "1.9x off llama.cpp" is a like-for-like number.
#
#   usage: llamacpp-ref.sh <model> <n1> [n2 ...]
#   env:   TAG=<label>   appended to the output filename
#
# -ngl 0 keeps it on the CPU; without it llama.cpp offloads to the GPU where one
# exists and the comparison stops meaning anything.  --temp 0 --top-k 1 makes it
# greedy, matching this engine's default.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/common.sh
require_quiet

MODEL=$(model_path "$1"); shift
command -v llama-completion >/dev/null || die "llama-completion not on PATH"
OUT=$OUT_DIR/llamacpp-ref.$(basename "${MODEL%.gguf}").${TAG:-ref}.txt
warn_clobber "$OUT"
THREADS=${LCPP_THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}

{
run_header "llama.cpp reference — $(basename "$MODEL"), -t $THREADS"
echo "ref cmd: llama-completion -m <model> -p 'The capital of France is' -n <N> --temp 0 --top-k 1 --seed 1 --no-warmup -ngl 0 -t $THREADS -no-cnv"
for N in "$@"; do
  for R in 1 2 3; do
    guarded "$SCRATCH/lc.out" "$SCRATCH/lc.err" \
      llama-completion -m "$MODEL" -p "The capital of France is" -n "$N" \
        --temp 0 --top-k 1 --seed 1 --no-warmup -ngl 0 -t "$THREADS" -no-cnv
    if [ $? -ne 0 ]; then echo "n=$N run=$R FAILED"; continue; fi
    awk -v n=$N -v r=$R '/eval time/ && /tokens per second/ {
        if (match($0, /[0-9.]+ tokens per second/)) tps=substr($0,RSTART,RLENGTH-19)
        if ($0 ~ /prompt eval/) p=tps; else d=tps }
      /^HARNESS_MAXRSS_MIB/{rss=sprintf("%.0f",$2)}
      END{printf "  n=%-4s run=%s  decode=%8s tok/s  prefill=%8s  rss=%5s MiB\n",n,r,d,p,rss}' \
      "$SCRATCH/lc.err"
  done
done
run_footer
} | tee "$OUT"
