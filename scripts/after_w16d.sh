#!/usr/bin/env bash
# Launch S2.2 (B0V2-KD-FEAT-COND-DECFILM) once S11-W16-DEEP has stopped at 63k.
#
#   * waits for W16-DEEP specifically, NOT for the card to be empty --
#     DERAIN-ONLY-KD is running to 90k and must be left alone.
#   * launches ONE arm and exits. Not a queue. Stopping what it starts must not
#     produce another arm.
#   * never kills anything.
#   * preflights through the real loader before launching.
#   * bounded, so it cannot sit forever.
set -u
cd /home/minura/fyp-adair-distill || exit 1
PY=/home/minura/miniforge3/envs/adair-distill/bin/python3.11
LOG=/home/minura/s22_scheduler.log
ARM=B0V2-KD-FEAT-COND-DECFILM
OUT=runs/b0v2_kd_feat_cond_decfilm
MAX_WAIT_H=6

say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
say "waiting for S11-W16-DEEP to finish (max ${MAX_WAIT_H}h); DERAIN-ONLY-KD left running"
deadline=$(( $(date +%s) + MAX_WAIT_H * 3600 ))

while [ "$(date +%s)" -lt "$deadline" ]; do
    if ! pgrep -f "out-root runs/s11_w16_deep" > /dev/null; then
        say "S11-W16-DEEP has stopped; proceeding"
        break
    fi
    sleep 120
done

if pgrep -f "out-root runs/s11_w16_deep" > /dev/null; then
    say "gave up after ${MAX_WAIT_H}h; W16-DEEP still running, NOT launching"
    exit 1
fi

say "preflight"
if ! "$PY" - <<'PYEOF' >> "$LOG" 2>&1
import sys, yaml, os
sys.path.insert(0, ".")
from pathlib import Path
from src.data.build import _list_images
d = yaml.safe_load(open("configs/train/b0v2_kd_feat_cond_decfilm.yaml"))
root = Path(d["data"].get("val_root") or d["data"].get("root", "data"))
bad = []
for t, rel in d["eval"]["val_tasks"].items():
    p = root / rel
    probe = (p / "input") if (p / "input").is_dir() else p
    n = len(_list_images(probe))
    print(f"    VAL {t:<8} {n:5d}")
    if n == 0: bad.append(t)
for t, spec in d["data"]["tasks"].items():
    for v in (spec.values() if isinstance(spec, dict) else [spec]):
        p = root / v
        probe = (p / "input") if (p / "input").is_dir() else p
        n = len(_list_images(probe))
        print(f"    TRAIN {t:<6} {n:6d}")
        if n == 0: bad.append(t)
tp = "weights_stable/models/adair3d.ckpt"
print(f"    TEACHER {'present' if os.path.exists(tp) else 'MISSING'}")
if not os.path.exists(tp): bad.append("teacher")
if bad: raise SystemExit(f"PREFLIGHT FAILED: {bad}")
print("    preflight PASS")
PYEOF
then
    say "PREFLIGHT FAILED -- not launching"
    exit 1
fi

say "launching $ARM"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate adair-distill
setsid nohup python -m src.train.train --arm "$ARM" --out-root "$OUT" \
    > /tmp/s22_decfilm.log 2>&1 < /dev/null &
disown
sleep 60
if pgrep -f "out-root $OUT" > /dev/null; then
    P=$(pgrep -f "out-root $OUT" | head -1)
    say "$ARM running (pid $P)"
    D=$(find "$OUT" -maxdepth 2 -type d -name "*_seed*" | head -1)
    [ -n "$D" ] && cp reports/reparam_gate/s2_2_decfilm_prereg.md "$D/PREREG.md" \
        && say "PREREG copied into $D"
else
    say "$ARM FAILED TO START"
    tail -20 /tmp/s22_decfilm.log >> "$LOG" 2>&1
fi
say "scheduler exiting. It queues nothing."
