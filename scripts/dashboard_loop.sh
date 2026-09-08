#!/usr/bin/env bash
# Regenerate the dashboard every 5 minutes for as long as this runs.
#
# The page already carries <meta http-equiv="refresh" content="90">, so the
# browser reloads itself -- but until now nothing regenerated the FILE, so it
# reloaded the same stale HTML. That is why the tiles could read 15,000 while
# training was at 24,000.
#
# Writes its own PID to /tmp/dashboard_loop.pid. To stop it:
#     kill "$(cat /tmp/dashboard_loop.pid)"
# NEVER `pkill -f dashboard_loop` -- on 2026-09-08 a `pgrep -f` in this project
# matched the very shell command running it, which is the same failure that got
# `pkill -f` banned outright.
set -u
cd /home/minura/fyp-adair-distill || exit 1
echo $$ > /tmp/dashboard_loop.pid
PY=/home/minura/venvs/sots-audit/bin/python
LOG=/tmp/dashboard_loop.log

while true; do
    if OUT=$("$PY" scripts/dashboard.py 2>&1); then
        echo "$(date '+%F %T')  $OUT" >> "$LOG"
    else
        echo "$(date '+%F %T')  REGEN FAILED: $OUT" >> "$LOG"
    fi
    # keep the log from growing without bound
    tail -n 400 "$LOG" > "$LOG.tmp" 2>/dev/null && mv "$LOG.tmp" "$LOG"
    sleep 300
done
