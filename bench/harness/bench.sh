#!/usr/bin/env bash
# Load time, decode throughput, prefill throughput and peak resident set, for
# one model.  Produces the second README table.
#
#   usage: bench.sh <model> <label> [n_decode] [max_seq_len] [tag]
#   env:   FLAGS="--weights f32"   extra flags passed to the engine
#
# Three separate process invocations, not three iterations inside one process:
# the load path and the page-in behaviour are part of what is being measured.
# Report the median and the spread, never a single run.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/common.sh
require_bin
require_quiet

MODEL=$(model_path "$1"); LABEL=$2; NDEC=${3:-32}; MSL=${4:-512}; TAG=${5:-bench}
FLAGS=${FLAGS:-}
LONG=$(cat "$LONG_PROMPT_FILE")
OUT=$OUT_DIR/bench.$(basename "${MODEL%.gguf}").$TAG.txt
warn_clobber "$OUT"

{
run_header "$LABEL — $(basename "$MODEL"), n_decode=$NDEC max_seq_len=$MSL flags='$FLAGS'"

for RUN in 1 2 3; do
  # A: short prompt.  Isolates load and decode; the 6-token prompt keeps prefill
  # off the critical path so `decode` is not diluted by it.
  guarded "$SCRATCH/a.out" "$SCRATCH/a.err" \
    "$LLM_BIN" generate "$MODEL" --prompt "The capital of France is" \
      -n "$NDEC" --max-seq-len "$MSL" --stats $FLAGS
  if [ $? -ne 0 ]; then echo "run $RUN A: FAILED"; tail -2 "$SCRATCH/a.err"; continue; fi

  # B: the 388-token prompt with -n 1.  Decode is one token, so the wall clock
  # is prefill.
  guarded "$SCRATCH/b.out" "$SCRATCH/b.err" \
    "$LLM_BIN" generate "$MODEL" --prompt "$LONG" -n 1 --max-seq-len "$MSL" --stats $FLAGS
  if [ $? -ne 0 ]; then echo "run $RUN B: FAILED"; tail -2 "$SCRATCH/b.err"; continue; fi

  awk -v run=$RUN 'BEGIN{r=0;u=0;s=0}
    /^load /{load=$2}
    /^decode /{sub(/^decode  */,"");dec=$0}
    /^HARNESS_REAL_S/{r=$2} /^HARNESS_USER_S/{u=$2} /^HARNESS_SYS_S/{s=$2}
    /^HARNESS_MAXRSS_MIB/{rss=sprintf("%.0f MiB",$2)}
    END{printf "run %s A: load=%s | decode=%s | rss=%s | cores=%.2f\n",run,load,dec,rss,(r>0?(u+s)/r:0)}' \
    "$SCRATCH/a.err"
  awk -v run=$RUN 'BEGIN{r=0;u=0;s=0}
    /^prefill /{sub(/^prefill  */,"");pf=$0}
    /^HARNESS_REAL_S/{r=$2} /^HARNESS_USER_S/{u=$2} /^HARNESS_SYS_S/{s=$2}
    /^HARNESS_MAXRSS_MIB/{rss=sprintf("%.0f MiB",$2)}
    END{printf "run %s B: prefill=%s | rss=%s | cores=%.2f\n",run,pf,rss,(r>0?(u+s)/r:0)}' \
    "$SCRATCH/b.err"
done

run_footer
} | tee "$OUT"
