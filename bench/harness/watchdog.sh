#!/usr/bin/env bash
# Memory watchdog.  usage: watchdog.sh <pid>
#
# Polls while <pid> lives and kills it, and everything it forked, if the machine
# runs out of room.  Portable across macOS and Linux.
#
# It is needed on BOTH, for different reasons.  On a laptop there is no isolation
# at all: `--weights f32` on a 1.1B model peaks near 5.5 GB on a 16 GiB machine
# and has been OOM-killed repeatedly.  On the target Slurm cluster
# ConstrainRAMSpace=no, so `--mem` is a scheduling hint that nothing enforces --
# there is no cgroup limit to catch an overrun, and a runaway job degrades the
# node for everyone on it.
#
# Gate on AVAILABLE memory, not on free swap.  Free swap is the obvious floor and
# it is the wrong one: macOS will pin free swap at a few hundred MB against a
# 13 GB swapfile while free + inactive + speculative + purgeable still holds
# 6.4 GB.  A swap-gated watchdog in that state kills every run on sight.
#
# The free-swap floor is kept, but as a CONJUNCTION.  Both floors must be
# breached to trigger a kill.  Or'ing them puts the swap floor back in charge on
# its own, which is the bug: a 620 MiB run on the 160M model was killed at
# 2322 MB available because free swap read 112 MB.  Nothing was at risk.
# Thrashing is the state where memory is gone AND swap is gone; either alone is
# bookkeeping.
#
# On Linux, MemAvailable is the kernel's own estimate of the same quantity the
# macOS branch reconstructs by hand.
PID=$1
POOL_FLOOR_MB=${POOL_FLOOR_MB:-1200}
SWAP_FLOOR_MB=${SWAP_FLOOR_MB:-120}
POLL=${WATCHDOG_POLL:-0.1}

PLATFORM=$(uname -s)
PAGE_BYTES=$(getconf PAGESIZE 2>/dev/null || echo 4096)

avail_mb() {
  if [ "$PLATFORM" = "Darwin" ]; then
    vm_stat | awk -v pb="$PAGE_BYTES" '
      /Pages free/{gsub(/\./,"");f=$3}
      /Pages inactive/{gsub(/\./,"");i=$3}
      /Pages speculative/{gsub(/\./,"");s=$3}
      /Pages purgeable/{gsub(/\./,"");p=$3}
      END{printf "%d", (f+i+s+p)*pb/1048576}'
  else
    awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo
  fi
}

swap_mb() {
  if [ "$PLATFORM" = "Darwin" ]; then
    sysctl -n vm.swapusage | sed -E 's/.*free = ([0-9.]+)M.*/\1/' | cut -d. -f1
  else
    awk '/^SwapFree:/{printf "%d", $2/1024}' /proc/meminfo
  fi
}

# Kill the whole tree.  Callers run the workload as
#   ( /usr/bin/time -l $BIN ... ) & PID=$!
# so $PID is /usr/bin/time and the engine is its child.  `kill -9 $PID` reaps
# the timer and leaves the engine running.  That is how a 5 GB orphan survived a
# kill and drove free swap to 0.00 MB.
kill_tree() {
  local p=$1 k
  for k in $(pgrep -P "$p" 2>/dev/null); do kill_tree "$k"; done
  kill -9 "$p" 2>/dev/null
}

while kill -0 "$PID" 2>/dev/null; do
  A=$(avail_mb); S=$(swap_mb)
  if [ "${A:-0}" -lt "$POOL_FLOOR_MB" ] && [ "${S:-0}" -lt "$SWAP_FLOOR_MB" ]; then
    printf 'WATCHDOG: killing %s and descendants (available %s MB, swap free %s MB)\n' \
      "$PID" "$A" "$S" >&2
    kill_tree "$PID"
    exit 9
  fi
  sleep "$POLL"
done
