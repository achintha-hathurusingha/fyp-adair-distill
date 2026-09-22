#!/usr/bin/env bash
# Resume every stopped arm from exactly where it stopped.
#
# Safe to run more than once: an arm already running is skipped, never
# duplicated. Each arm keeps its ORIGINAL schedule (total_iters from its own
# config) -- passing --iters would rewrite the cosine curve and make the run
# incomparable to its own earlier checkpoints.
#
# Preflights each arm through the real loader before launching, and refuses to
# start one whose last.pth is missing rather than silently restarting from 0.
set -u
cd /home/minura/fyp-adair-distill || exit 1
PY=/home/minura/miniforge3/envs/adair-distill/bin/python3.11
LOG=/home/minura/resume_all.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

ARMS=(
  "DERAIN-ONLY-KD:runs/derain_only_kd:0"
  "DERAIN-ONLY-KD:runs/derain_only_kd_s1:1"
  "B0V2-KD-FEAT-COND-DECFILM:runs/b0v2_kd_feat_cond_decfilm:0"
)

say "resume_all starting"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate adair-distill

for spec in "${ARMS[@]}"; do
    ARM="${spec%%:*}"; rest="${spec#*:}"; OUT="${rest%%:*}"; SEED="${rest##*:}"

    # already running? skip -- never start a second copy
    if pgrep -f "out-root ${OUT}\b" > /dev/null 2>&1; then
        say "SKIP $ARM ($OUT): already running"
        continue
    fi

    D=$(find "$OUT" -maxdepth 2 -type d -name "*_seed*" 2>/dev/null | head -1)
    if [ -z "$D" ] || [ ! -f "$D/last.pth" ]; then
        say "SKIP $ARM ($OUT): no last.pth -- resuming would restart from 0"
        continue
    fi

    IT=$("$PY" -c "import torch;print(torch.load('$D/last.pth',map_location='cpu',weights_only=False)['iteration'])" 2>/dev/null)
    say "resuming $ARM from $D/last.pth at iteration ${IT:-?}"

    setsid nohup python -m src.train.train \
        --arm "$ARM" --out-root "$OUT" --seed "$SEED" \
        --resume "$D/last.pth" \
        --resume-reason "operator stop/resume $(date '+%F %T')" \
        > "/tmp/$(basename "$OUT")_resume.log" 2>&1 < /dev/null &
    disown
    sleep 25
    P=$(pgrep -f "out-root ${OUT}\b" | head -1)
    if [ -n "$P" ]; then
        say "  $ARM running (leader $P)"
    else
        say "  $ARM FAILED TO START -- see /tmp/$(basename "$OUT")_resume.log"
        tail -15 "/tmp/$(basename "$OUT")_resume.log" | tee -a "$LOG"
    fi
done

say "resume_all done"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader | sed 's/^/gpu: /' | tee -a "$LOG"
