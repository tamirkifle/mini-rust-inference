#!/usr/bin/env bash
# Shared plumbing for the measurement scripts.  Source it; do not run it.
#
# Portable across macOS and Linux, and written for bash 3.2 so the version
# Apple ships still works.  Rocky 9 and most cluster images do not install zsh.
#
# Every path is an override with a repo-relative default, so the harness works
# from a fresh clone:
#
#   LLM_BIN     the engine binary          default $CARGO_TARGET_DIR/release/inferrs
#   MODELS      directory of GGUF files    default <repo>/models
#   OUT_DIR     where reports are written  default <repo>/bench/results
#   WATCHDOG    memory guard               default <harness>/watchdog.sh
#   IDLE_FLOOR  percent; 0 disables        default 70

HARNESS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$(dirname "$HARNESS")")

LLM_BIN=${LLM_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/inferrs}
MODELS=${MODELS:-$ROOT/models}
OUT_DIR=${OUT_DIR:-$ROOT/bench/results}
WATCHDOG=${WATCHDOG:-$HARNESS/watchdog.sh}
LONG_PROMPT_FILE=${LONG_PROMPT_FILE:-$HARNESS/prompt_long.txt}
IDLE_FLOOR=${IDLE_FLOOR:-70}

PLATFORM=$(uname -s)
PAGE_BYTES=$(getconf PAGESIZE 2>/dev/null || echo 4096)

# GNU time, not the shell builtin.  macOS ships BSD time at the same path with
# a different flag and a different output format; both are handled below.
if [ "$PLATFORM" = "Darwin" ]; then TIME_FLAG=-l; else TIME_FLAG=-v; fi

SCRATCH=${SCRATCH_DIR:-${TMPDIR:-/tmp}}/inferrs-harness.$$
mkdir -p "$SCRATCH" "$OUT_DIR"
trap 'rm -rf "$SCRATCH"' EXIT INT TERM

die() { printf '%s\n' "$*" >&2; exit 1; }

require_bin() {
  [ -x "$LLM_BIN" ] || die "no engine binary at $LLM_BIN (cargo build --release)"
  # Fail loudly.  An unrunnable watchdog does not stop the run, it just leaves
  # every invocation unguarded, and the f32 arms are the ones that OOM.
  [ -x "$WATCHDOG" ] || die "watchdog not executable: $WATCHDOG"
  [ -x /usr/bin/time ] || die "/usr/bin/time missing; the harness needs it, not the shell builtin"
}

# Resolve a model argument: a path if it exists, else a name under $MODELS.
model_path() {
  [ -e "$1" ] && { printf '%s\n' "$1"; return; }
  [ -e "$MODELS/$1" ] && { printf '%s\n' "$MODELS/$1"; return; }
  die "no such model: $1 (looked in $MODELS)"
}

# Memory that can be handed out without thrashing, in MB.
#
# Linux computes this for us: MemAvailable is the kernel's own estimate of what
# is obtainable without swapping, which is exactly the quantity the macOS branch
# reconstructs by hand from free + inactive + speculative + purgeable.
pool() {
  if [ "$PLATFORM" = "Darwin" ]; then
    vm_stat | awk -v pb="$PAGE_BYTES" '
      /Pages free/{gsub(/\./,"");f=$3}
      /Pages inactive/{gsub(/\./,"");i=$3}
      /Pages speculative/{gsub(/\./,"");s=$3}
      /Pages purgeable/{gsub(/\./,"");p=$3}
      END{printf "%d MB", (f+i+s+p)*pb/1048576}'
  else
    awk '/^MemAvailable:/{printf "%d MB", $2/1024}' /proc/meminfo
  fi
}

swap_free_mb() {
  if [ "$PLATFORM" = "Darwin" ]; then
    sysctl -n vm.swapusage | sed -E 's/.*free = ([0-9.]+)M.*/\1/' | cut -d. -f1
  else
    awk '/^SwapFree:/{printf "%d", $2/1024}' /proc/meminfo
  fi
}

# Instantaneous idle percentage.
#
# `ps` reports %CPU averaged since process start, which is useless here.  macOS
# needs the SECOND sample of `top -l 2`; Linux gets it from a /proc/stat delta.
idle_pct() {
  if [ "$PLATFORM" = "Darwin" ]; then
    top -l 2 -n 0 -s 1 2>/dev/null | grep "^CPU usage" | tail -1 |
      sed -E 's/.*, ([0-9.]+)% idle.*/\1/'
  else
    awk '/^cpu /{t=0;for(i=2;i<=NF;i++)t+=$i;print t, $5}' /proc/stat > "$SCRATCH/.stat1"
    sleep 1
    awk '/^cpu /{t=0;for(i=2;i<=NF;i++)t+=$i;print t, $5}' /proc/stat > "$SCRATCH/.stat2"
    awk 'NR==FNR{t0=$1;i0=$2;next}{dt=$1-t0; di=$2-i0; printf "%.1f", (dt>0)?100*di/dt:0}' \
      "$SCRATCH/.stat1" "$SCRATCH/.stat2"
  fi
}

idle() { printf 'CPU idle: %s%%' "$(idle_pct)"; }

# Refuse to measure on a machine that is not ours.
#
# The parallel kernels swing about 1.9x with load, and a run taken at 50% idle
# looks exactly like a regression.  A TinyLlama sweep at an 806-token context
# returned 28.1, 18.4 and 13.5 tok/s across three invocations for that reason.
#
# Under Slurm the question is different.  Host-wide idle is meaningless on a
# shared node, and cores are already bound by ConstrainCores; what matters is
# whether the rest of the node is ours, because L3 and memory bandwidth are NOT
# constrained by the cgroup and decode is bandwidth-bound.  So there we check
# for a whole-node allocation instead.
require_quiet() {
  [ "$IDLE_FLOOR" = "0" ] && return 0
  if [ -n "$SLURM_JOB_ID" ]; then
    local mine total
    # Compare in SLURM's own units, not Linux logical CPUs. Under
    # CR_CORE_MEMORY, SLURM counts CORES: a Xeon Platinum 8276 node is 56 cores
    # and 112 threads, so a whole-node allocation reads 56 while
    # /proc/cpuinfo reads 112. Mixing the two rejects a correct allocation.
    mine=${SLURM_CPUS_ON_NODE:-}
    total=$(scontrol show node "${SLURMD_NODENAME:-$(hostname)}" 2>/dev/null |
            tr ' ' '\n' | awk -F= '/^CPUTot=/{print $2; exit}')
    if [ -z "$mine" ] || [ -z "$total" ]; then
      # No scontrol, or SLURM did not export the count. Fall back to physical
      # cores, which is still the right denominator -- unique (physical id,
      # core id) pairs, not the `processor` lines.
      mine=$(nproc 2>/dev/null || echo 0)
      total=$(awk -F': ' '
        /^physical id/{p=$2} /^core id/{print p":"$2}' /proc/cpuinfo 2>/dev/null |
        sort -u | grep -c . )
      [ "$total" -gt 0 ] 2>/dev/null || total=$(grep -c '^processor' /proc/cpuinfo)
    fi
    if [ "$mine" -lt "$total" ]; then
      die "allocated $mine of $total SLURM cpus on $(hostname).
Decode is memory-bandwidth-bound and the cgroup does not constrain L3 or
bandwidth, so a co-tenant will corrupt exactly what is being measured.

--exclusive alone does not necessarily widen the CPU allocation -- on this
cluster it left NumCPUs=1 -- so also pass the node's full core count:
    --cpus-per-task=$total --mem=0 --gres=none
bench/cluster/nodes.sh prints the core count per node type, and
bench/cluster/probe-alloc.sh finds which flag combination works here.

Or set IDLE_FLOOR=0 to measure anyway and treat the throughput as unusable."
    fi
    return 0
  fi
  local pct
  pct=$(idle_pct); pct=${pct%%.*}
  if [ "${pct:-0}" -lt "$IDLE_FLOOR" ]; then
    die "machine is ${pct}% idle, floor is ${IDLE_FLOOR}%.
Quit other applications and wait, or re-run with IDLE_FLOOR=0 to measure anyway."
  fi
}

# Turn the platform's `time` output into canonical lines, so no downstream awk
# has to know which OS it is on.  The formats differ in every way that matters:
# macOS prints max RSS in BYTES and wall/user/sys on one line; GNU prints max
# RSS in KILOBYTES and elapsed as [h:]mm:ss.
_normalize_time() {
  local err=$1
  if [ "$PLATFORM" = "Darwin" ]; then
    awk '
      /maximum resident set size/ { printf "HARNESS_MAXRSS_MIB %.1f\n", $1/1048576 }
      / real / { printf "HARNESS_REAL_S %s\nHARNESS_USER_S %s\nHARNESS_SYS_S %s\n", $1, $3, $5 }
    ' "$err" > "$err.norm"
  else
    # Take the LAST whitespace field, not a colon split: GNU time's elapsed line
    # is "Elapsed (wall clock) time (h:mm:ss or m:ss): 0:00.35" and the label
    # itself contains colons, so -F': *' lands in the wrong field.
    awk '
      /Maximum resident set size/ { printf "HARNESS_MAXRSS_MIB %.1f\n", $NF/1024 }
      /User time \(seconds\)/     { printf "HARNESS_USER_S %s\n", $NF }
      /System time \(seconds\)/   { printf "HARNESS_SYS_S %s\n", $NF }
      /Elapsed \(wall clock\)/    { n=split($NF,a,":");
                                    s=(n==3)?a[1]*3600+a[2]*60+a[3]:(n==2?a[1]*60+a[2]:a[1]);
                                    printf "HARNESS_REAL_S %.2f\n", s }
    ' "$err" > "$err.norm"
  fi
  cat "$err.norm" >> "$err"
  rm -f "$err.norm"
}

# Run a command under GNU/BSD time with the watchdog attached, writing stdout to
# $1 and stderr (where the timing lines land) to $2.  Returns the command's exit
# status, and appends canonical HARNESS_* lines to the stderr file.
#
# The watchdog must kill the process TREE: $! here is /usr/bin/time, which forks
# the engine as a child, so killing $! alone reaps the timer and orphans a
# multi-gigabyte engine.  That happened, and drove free swap to 0.00 MB.
guarded() {
  local out=$1 err=$2; shift 2
  ( /usr/bin/time $TIME_FLAG "$@" > "$out" 2> "$err" ) &
  local pid=$!
  "$WATCHDOG" $pid & local wd=$!
  wait $pid; local rc=$?
  kill $wd 2>/dev/null
  _normalize_time "$err"
  return $rc
}

# Header every report carries, so a number is never separated from the machine
# state it was taken under.
run_header() {
  printf '### %s\n' "$1"
  printf 'date: %s   host: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(hostname)"
  if [ "$PLATFORM" = "Darwin" ]; then
    printf 'cpu : %s, %s cpu\n' "$(sysctl -n hw.model)" "$(sysctl -n hw.ncpu)"
  else
    # ARM /proc/cpuinfo has no "model name" line; fall back to the part number
    # or the uname arch rather than printing an empty field.
    _cpu=$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)
    [ -n "$_cpu" ] || _cpu=$(awk -F': ' '/^CPU part/{print "ARM part "$2; exit}' /proc/cpuinfo)
    [ -n "$_cpu" ] || _cpu=$(uname -m)
    printf 'cpu : %s, %s of %s cores%s\n' \
      "$_cpu" "$(nproc)" "$(grep -c '^processor' /proc/cpuinfo)" \
      "${SLURM_JOB_ID:+, slurm job $SLURM_JOB_ID}"
    _simd=$(grep -o -w -E 'avx512f|avx2|avx|fma|f16c|sse4_2|asimd|neon' /proc/cpuinfo | sort -u | tr '\n' ' ')
    printf 'simd: %s\n' "${_simd:-none detected}"
  fi
  # Repo-relative, and never the developer's home directory: these headers are
  # committed to bench/results/ and an absolute path there leaks a username.
  printf 'bin : %s\n' "$(printf '%s' "$LLM_BIN" | sed -e "s|^$ROOT/||" -e "s|^$HOME|~|")"
  printf 'idle before      : %s\n' "$(idle)"
  printf 'reclaimable before: %s   swap free: %s MB\n' "$(pool)" "$(swap_free_mb)"
}

# Writing over an existing report is usually a deliberate re-run, but it is also
# how a whole set of results quietly disappears -- two models, one tag, and the
# second run overwrites the first. Say so.
warn_clobber() {
  [ -f "$1" ] && printf 'note: overwriting %s\n' "$1" >&2
  return 0
}

run_footer() {
  printf 'idle after       : %s\n' "$(idle)"
  printf 'reclaimable after: %s\n' "$(pool)"
}
