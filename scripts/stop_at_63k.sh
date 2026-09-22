#!/usr/bin/env bash
# Stop S11-W16-DEEP cleanly once it reaches 63,000 -- the iteration where
# S11-W24 and S11-W32 were stopped, so all three share an LR trajectory
# (90k cosine, 70% through, lr 2.202e-04) as well as an iteration count.
#
# Waits for the 63k CHECKPOINT to be written before signalling, so last.pth
# holds exactly 63,000 rather than a partial interval.
#
# Launches nothing. Kills only the arm named here, by the PID that owns its
# --out-root. Bounded so it cannot sit forever.
set -u
cd /home/minura/fyp-adair-distill || exit 1
PY=/home/minura/miniforge3/envs/adair-distill/bin/python3.11
OUT=runs/s11_w16_deep
LOG=/home/minura/w16d_stopper.log
TARGET=63000
MAX_WAIT_H=12

say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
say "watching $OUT for iteration $TARGET (max ${MAX_WAIT_H}h)"
deadline=$(( $(date +%s) + MAX_WAIT_H * 3600 ))

while [ "$(date +%s)" -lt "$deadline" ]; do
    H=$(find "$OUT" -name history.json 2>/dev/null | head -1)
    if [ -n "$H" ]; then
        IT=$("$PY" -c "import json;h=json.load(open('$H'));print(h[-1]['iteration'] if h else 0)" 2>/dev/null || echo 0)
        if [ "${IT:-0}" -ge "$TARGET" ]; then
            say "reached iteration $IT; stopping"
            P=$(pgrep -f "out-root $OUT" | head -1)
            if [ -n "$P" ]; then
                kill -TERM "$P"
                sleep 20
                if kill -0 "$P" 2>/dev/null; then kill -9 "$P"; say "SIGKILL needed"; fi
                say "stopped pid $P at iteration $IT"
            else
                say "already exited"
            fi
            say "stopper exiting. It launches nothing."
            exit 0
        fi
    fi
    sleep 120
done
say "gave up after ${MAX_WAIT_H}h without reaching $TARGET; arm left running"
