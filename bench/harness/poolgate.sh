#!/usr/bin/env bash
# Bit-identical-logits gate for the decode thread cap.
#
#   usage: poolgate.sh <baseline-binary> [tag]
#   env:   NEW_BIN   the post-change binary (default the release build)
#
# Pool width changes how many bands the parallel kernels split into and nothing
# else, and a band split never reorders a k-ascending accumulation chain.  So
# the bar here is stronger than tokdiff.sh's: every forced width must reproduce
# the baseline's logits to the last bit.
#
# The default cap cannot bind on a machine with fewer than 16 cores, which is
# every machine this repo is developed on, so INFERRS_DECODE_THREADS is the only
# way to run the capped path at all.
#
# No idle gate -- this reports pass/fail, so machine load cannot corrupt it.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/common.sh

OLD=$1
[ -x "$OLD" ] || die "usage: poolgate.sh <baseline-binary> [tag]"
LLM_BIN=${NEW_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/inferrs}
require_bin
TAG=${2:-poolgate}
OUT=$OUT_DIR/poolgate.$TAG.txt
warn_clobber "$OUT"
WIDTHS=${WIDTHS:-"default 1 2 3 5 7"}
PASS=0; FAIL=0

dump() {  # dump <binary> <logit-file> <model> <prompt> <n>
  guarded "$SCRATCH/g.out" "$SCRATCH/g.err" "$1" generate "$3" \
    --prompt "$4" -n "$5" --max-seq-len 1024 --dump-logits "$2"
}

one() {  # one <model> <label> <prompt> <n>
  local w
  if ! dump "$OLD" "$SCRATCH/base.logits" "$1" "$3" "$4"; then
    printf '  %-22s BASELINE_FAILED\n' "$2"; FAIL=$((FAIL+1)); return
  fi
  for w in $WIDTHS; do
    if [ "$w" = default ]; then unset INFERRS_DECODE_THREADS
    else export INFERRS_DECODE_THREADS=$w; fi
    dump "$LLM_BIN" "$SCRATCH/new.logits" "$1" "$3" "$4"
    if cmp -s "$SCRATCH/base.logits" "$SCRATCH/new.logits"; then
      printf '  %-22s t=%-7s IDENTICAL\n' "$2" "$w"; PASS=$((PASS+1))
    else
      printf '  %-22s t=%-7s DIFFERS-OR-FAILED\n' "$2" "$w"; FAIL=$((FAIL+1))
    fi
  done
  unset INFERRS_DECODE_THREADS
}

A=$(model_path "${MODEL_A:-Llama-160M-Chat-v1.Q8_0.gguf}")
B=$(model_path "${MODEL_B:-tinyllama-1.1b-chat-v1.0.Q8_0.gguf}")

{
run_header "decode pool width gate: baseline $(basename "$OLD") vs $(basename "$LLM_BIN")"
one "$A" "160M" "The capital of France is" 200
one "$A" "160M deep-ctx" "Photosynthesis is a process that" 400
one "$B" "TinyLlama" "The three primary colors are red," 120
echo "PASS=$PASS FAIL=$FAIL"
run_footer
} | tee "$OUT"
