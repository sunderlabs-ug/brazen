#!/bin/zsh
# Waits for a quiet machine, then runs bench_vs_mujoco.py once with the given output path.
# Quiet: no other python process whose command line holds "train", "bench", "parity" or "screen",
# 1-minute load below QUIET_LOAD (default 6) and memory free above 40 %. Polls every 60 s.
# If MAX_WAIT_S is set (default 0 = wait for ever) it runs anyway after that long, and the JSON
# records the load; a result from a loaded machine is not a timing claim.
# Usage: bench/run_when_quiet.sh OUT.json [extra bench args]   (run from an env with brazen installed)
set -u
OUT=$1; shift
BENCH=${0:A:h}
QUIET_LOAD=${QUIET_LOAD:-6}; MAX_WAIT_S=${MAX_WAIT_S:-0}
log() { print -r -- "$(date '+%F %T') $*"; }
start=$(date +%s)
while true; do
  load=$(sysctl -n vm.loadavg | awk '{print $2}')
  free=$(memory_pressure | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')
  busy=$(pgrep -fl python | grep -E 'train|bench|parity|screen' | grep -v -E "bench_vs_mujoco|run_when_quiet|$$" || true)
  if [[ -z $busy ]] && (( ${load%.*} < QUIET_LOAD )) && (( free > 40 )); then log "quiet: load $load, free $free %"; break; fi
  if (( MAX_WAIT_S > 0 && $(date +%s) - start > MAX_WAIT_S )); then log "no quiet window after ${MAX_WAIT_S}s; running anyway (load $load, free $free %, busy: $busy)"; break; fi
  log "waiting: load $load, free $free %, busy: ${busy:-none}"; sleep 60
done
python -W ignore $BENCH/bench_vs_mujoco.py --out $OUT "$@"
log "bench exit $?"
