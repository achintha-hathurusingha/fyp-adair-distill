#!/usr/bin/env bash
# Sequential arm runner for devon: wait for a given PID to exit, then run each
# arm in turn.
#
# NO PATTERN MATCHING ANYWHERE. `pkill -f` is banned project-wide because its
# pattern has matched the issuing shell's own command line and killed an SSH
# session -- and that failure recurred on 2026-09-08 when `pgrep -f
# queue_s21.sh` matched the very command that was running it. This script waits
# on an explicit numeric PID with `kill -0` and never inspects a process list.
#
# Usage: queue_chain.sh <PID-to-wait-for>
set -u
cd /home/minura/fyp-adair-distill || exit 1

WAIT_PID="${1:?need a PID to wait for}"
LOG=/tmp/queue_chain.log

echo "$(date '+%F %T')  waiting on pid $WAIT_PID" | tee -a "$LOG"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 300; done
echo "$(date '+%F %T')  pid $WAIT_PID gone; settling 120s" | tee -a "$LOG"
sleep 120

source ~/miniforge3/etc/profile.d/conda.sh
conda activate adair-distill

# S21-DLW first: it targets derain, which is the larger and better-measured
# gap. S26-GML second: its dehaze target needs SSIM co-reporting to adjudicate,
# and a sub-1 dB dehaze move is not resolvable at one seed anyway.
for SPEC in "S21-DLW:runs/s21_dlw" "S26-GML:runs/s26_gml"; do
  ARM="${SPEC%%:*}"
  OUT="${SPEC##*:}"
  echo "$(date '+%F %T')  === $ARM -> $OUT ===" | tee -a "$LOG"
  taskset -c 0-7,12-31 python -m src.train.train --arm "$ARM" --out-root "$OUT" \
      >> "$LOG" 2>&1
  RC=$?
  echo "$(date '+%F %T')  === $ARM exited rc=$RC ===" | tee -a "$LOG"
done

echo "$(date '+%F %T')  chain complete" | tee -a "$LOG"
