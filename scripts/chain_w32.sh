#!/usr/bin/env bash
# Wait for BOTH resumed devon arms to exit, then finish S11-W32-KD (78k -> 90k).
#
# PIDs are passed in explicitly and were read from `nvidia-smi
# --query-compute-apps`, then confirmed against /proc/<pid>/cmdline to map to the
# right arm. NO pattern matching anywhere: on 2026-09-08 a /proc scan in this
# project resolved a transient PID and fired the chain ~2 minutes early, and a
# `pgrep -f` matched the very shell running it. Both are why `pkill -f` is banned.
set -u
cd /home/minura/fyp-adair-distill || exit 1

A="${1:?need the S22 pid}"
B="${2:?need the S21 pid}"
LOG=/tmp/chain_w32.log

echo "$(date '+%F %T')  waiting on pids $A and $B" | tee -a "$LOG"
while kill -0 "$A" 2>/dev/null || kill -0 "$B" 2>/dev/null; do sleep 300; done
echo "$(date '+%F %T')  both gone; settling 120s" | tee -a "$LOG"
sleep 120

CK=$(ls -td runs/s11_w32_kd/*/*/ | head -1)last.pth
if [ ! -f "$CK" ]; then
    echo "$(date '+%F %T')  ABORT: checkpoint not found at $CK" | tee -a "$LOG"
    exit 1
fi

source ~/miniforge3/etc/profile.d/conda.sh
conda activate adair-distill
echo "$(date '+%F %T')  resuming S11-W32-KD from $CK" | tee -a "$LOG"
exec taskset -c 0-7,12-31 python -m src.train.train --arm S11-W32-KD \
    --resume "$CK" \
    --resume-reason "stopped at 78k on 2026-09-09 to free devon for S27-TGR; resumed to reach the 90k target and complete the capacity x KD cell" \
    >> "$LOG" 2>&1
