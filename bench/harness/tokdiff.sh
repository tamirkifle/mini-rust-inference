#!/usr/bin/env bash
# Raw greedy token-ID diff between two builds of this engine.  This is the
# correctness gate that every performance change ships with, in the same pass:
# build the pre-change binary in a separate worktree with its own
# CARGO_TARGET_DIR, then diff token IDs over the suite below.
#
#   usage: tokdiff.sh <baseline-binary> [tag] [skipbig]
#   env:   NEWFLAGS / OLDFLAGS   extra flags per arm, e.g. OLDFLAGS="--weights f32"
#          LLM_BIN               the new binary (default target/release/llm)
#
# No idle gate: this reports pass/fail, so machine load cannot corrupt it.
#
# Deep-context prompts are in the suite on purpose.  A change to the KV-cache
# read path behaves differently at depth than it does at token 8, so a suite of
# short prompts passes while the change is wrong.
#
# Where the arithmetic genuinely changes -- quantized weights instead of
# dequantized ones -- bit-identity is the wrong gate and this script will report
# DIFFERS correctly.  Use xcheck.sh plus logit-error.sh there instead.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/common.sh
require_bin

OLD=$1
[ -x "$OLD" ] || die "usage: tokdiff.sh <baseline-binary> [tag] [skipbig]"
NEW=$LLM_BIN
TAG=${2:-tokdiff}
SKIPBIG=${3:-no}
NEWFLAGS=${NEWFLAGS:-}
OLDFLAGS=${OLDFLAGS:-}
A=$(model_path "${MODEL_A:-Llama-160M-Chat-v1.Q8_0.gguf}")
B=$(model_path "${MODEL_B:-tinyllama-1.1b-chat-v1.0.Q8_0.gguf}")
OUT=$OUT_DIR/tokdiff.$TAG.txt
warn_clobber "$OUT"
PASS=0; FAIL=0

run_guarded() {
  local bin=$1 model=$2 prompt=$3 n=$4 msl=$5 flags=$6
  guarded "$SCRATCH/g.out" "$SCRATCH/g.err" \
    "$bin" generate "$model" --prompt "$prompt" -n "$n" --max-seq-len "$msl" --token-ids $flags
  if [ $? -ne 0 ]; then echo "RUN_FAILED"; else tail -1 "$SCRATCH/g.out"; fi
}

one() {
  local model=$1 label=$2 prompt=$3 n=$4 msl=${5:-512}
  local o nw
  o=$(run_guarded "$OLD" "$model" "$prompt" "$n" "$msl" "$OLDFLAGS")
  nw=$(run_guarded "$NEW" "$model" "$prompt" "$n" "$msl" "$NEWFLAGS")
  printf -- '--- %s n=%s msl=%s "%s"\n' "$label" "$n" "$msl" "$(printf '%s' "$prompt" | cut -c1-46)"
  printf '  base: %s\n' "$o"
  printf '  new : %s\n' "$nw"
  case "$o" in RUN_FAILED*) FAIL=$((FAIL+1)); echo "  DIFFERS-OR-FAILED"; return;; esac
  if [ "$o" = "$nw" ]; then echo "  IDENTICAL"; PASS=$((PASS+1))
  else echo "  DIFFERS-OR-FAILED"; FAIL=$((FAIL+1)); fi
}

{
run_header "token-ID gate: baseline $(basename "$OLD") ('$OLDFLAGS') vs $(basename "$NEW") ('$NEWFLAGS')"

one "$A" "160M" "The capital of France is" 32
one "$A" "160M" "The three primary colors are red," 32
one "$A" "160M" "Once upon a time, in a small village," 32
one "$A" "160M" "Question: What is 2 + 2? Answer:" 32
one "$A" "160M long-prefill" "$(cat "$LONG_PROMPT_FILE")" 8
# 200 and 400 generated tokens exercise the KV-cache reads at depth.
one "$A" "160M deep-ctx" "The three primary colors are red," 200 1024
one "$A" "160M deep-ctx" "Once upon a time, in a small village," 400 1024
# 388-token prefill then 64 more: long prefix and deep decode together.
one "$A" "160M prefill+deep" "$(cat "$LONG_PROMPT_FILE")" 64 1024

if [ "$SKIPBIG" != "skipbig" ]; then
  one "$B" "TinyLlama" "Photosynthesis is the process by which plants convert" 8
  one "$B" "TinyLlama known near-tie" "The capital of France is" 12
  one "$B" "TinyLlama deep-ctx" "The quick brown fox jumps over the lazy" 64
  one "$B" "TinyLlama deep-ctx" "Water boils at 100 degrees" 200 512
fi

echo "PASS=$PASS FAIL=$FAIL"
run_footer
} | tee "$OUT"
