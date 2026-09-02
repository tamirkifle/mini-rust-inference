#!/usr/bin/env bash
# Decode throughput against context length.  Produces the first README table.
#
#   usage: context-sweep.sh <model> <label> <tag> <n1> [n2 ...]
#   env:   FLAGS="--weights f32"   extra flags passed to the engine
#
# The prompt is 6 tokens, so the context at the end of an `-n N` run is ~N+6.
# This sweep exists because a bare tok/s figure is meaningless here: attention
# is still f32 and still O(context), so the number falls off as N grows.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/common.sh
require_bin
require_quiet

MODEL=$(model_path "$1"); LABEL=$2; TAG=$3; shift 3
FLAGS=${FLAGS:-}
OUT=$OUT_DIR/context-sweep.$(basename "${MODEL%.gguf}").$TAG.txt
warn_clobber "$OUT"

{
run_header "$LABEL — $(basename "$MODEL"), decode vs context, flags='$FLAGS'"

for N in "$@"; do
  MSL=$((N+64)); [ "$MSL" -lt 512 ] && MSL=512
  for RUN in 1 2 3; do
    guarded "$SCRATCH/c.out" "$SCRATCH/c.err" \
      "$LLM_BIN" generate "$MODEL" --prompt "The capital of France is" \
        -n "$N" --max-seq-len "$MSL" --stats $FLAGS
    if [ $? -ne 0 ]; then echo "n=$N run=$RUN FAILED"; tail -3 "$SCRATCH/c.err"; continue; fi
    awk -v n=$N -v run=$RUN 'BEGIN{r=0;u=0;s=0}
      /^decode:/{sub(/^decode: */,"");dec=$0}
      /^HARNESS_REAL_S/{r=$2} /^HARNESS_USER_S/{u=$2} /^HARNESS_SYS_S/{s=$2}
      /^HARNESS_MAXRSS_MIB/{rss=sprintf("%.0f MiB",$2)}
      END{printf "n=%-4s run=%s decode=%s rss=%s cores=%.2f\n",n,run,dec,rss,(r>0?(u+s)/r:0)}' \
      "$SCRATCH/c.err"
  done
done

run_footer
} | tee "$OUT"
