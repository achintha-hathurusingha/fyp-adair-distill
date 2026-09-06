#!/bin/bash
# Wait for a running arm to finish, then launch the next one. Unattended overnight queue.
#
#   queue_next.sh <WAIT_ARM> <WAIT_DIR> <NEXT_ARM> <NEXT_SEED> <NEXT_OUTROOT> <CONDA_ENV>
#
# Sequential rather than concurrent: two arms on one GPU roughly halve each other's
# throughput, so the in-flight arm reaches 90k sooner and the queued one then runs solo.
#
# It REFUSES to launch if the arm it waited on did not reach 90k. A crashed or killed run
# must not silently trigger the next job, because whatever ended it may still be present.
#
# Process detection is PID/pattern based with an explicit self-exclusion ([s] trick).
# `pkill -f` is BANNED in this project: its pattern has matched the issuing shell's own
# command line and killed the wrong process, including an SSH session.
set -u
WAIT_ARM="$1"; WAIT_DIR="$2"; NEXT_ARM="$3"; NEXT_SEED="$4"; NEXT_OUT="$5"; ENVN="$6"
LOG=/tmp/queue_${NEXT_ARM}.log
cd /home/minura/fyp-adair-distill || exit 1

echo "$(date '+%F %T') watcher armed: waiting for $WAIT_ARM, then $NEXT_ARM seed $NEXT_SEED" >> "$LOG"

for i in $(seq 1 2400); do            # up to ~40 h
  if ! ps -eo args | grep -q "[s]rc.train.train --arm $WAIT_ARM"; then
    sleep 30                          # let the final checkpoint flush
    d=$(ls -td $WAIT_DIR/*/* 2>/dev/null | head -1)
    it=$(grep -aoE "it +[0-9]+" "$d/train.log" 2>/dev/null | tail -1 | grep -oE "[0-9]+")
    echo "$(date '+%F %T') $WAIT_ARM gone; last iteration = ${it:-unknown}" >> "$LOG"
    if [ "${it:-0}" -lt 89000 ]; then
      echo "$(date '+%F %T') REFUSING to launch $NEXT_ARM: $WAIT_ARM stopped at ${it:-0}, not 90k." >> "$LOG"
      exit 2
    fi
    source ~/miniforge3/etc/profile.d/conda.sh && conda activate "$ENVN"
    nohup python -m src.train.train --arm "$NEXT_ARM" --seed "$NEXT_SEED" \
          --out-root "$NEXT_OUT" > /tmp/${NEXT_ARM}_s${NEXT_SEED}.log 2>&1 &
    disown
    echo "$(date '+%F %T') launched $NEXT_ARM seed $NEXT_SEED -> $NEXT_OUT" >> "$LOG"
    exit 0
  fi
  sleep 60
done
echo "$(date '+%F %T') watcher timed out after ~40h" >> "$LOG"
exit 1
