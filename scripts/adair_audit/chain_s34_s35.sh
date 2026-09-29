#!/usr/bin/env bash
# Run S35 after S34 finishes, then archive both students into Minura's workspace.
#
# Serial by instruction and by necessity: this box is shared. At the time of
# writing S34 held 7.7 GB and a teammate's fine-tune job held 13.3 GB of a 23.5 GB
# card, so a concurrent S35 OOMed. This waits for BOTH a free training slot and
# enough headroom, and never touches a process it did not start.
set -u
cd /home/minura/FYP/Workspace/Achintha/fyp-adair-distill
PY=/home/minura/miniforge3/envs/adair-distill/bin/python
LOG=runs/adair_v79/chain.log
NEED_MIB=9000                       # S35 at batch 8 x accum 4; measured peak ~8.4 GB

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "waiting for S34-PAFB-V2 (pid ${S34_PID:-unknown}) to finish"
while pgrep -f "train --arm S34-PAFB-V2" >/dev/null; do sleep 120; done
say "S34 process exited"

S34_DIR=$(ls -dt /home/minura/fyp-adair-distill/runs/1p5b/S34-PAFB-V2/*/ 2>/dev/null | head -1)
if [ -z "$S34_DIR" ] || [ ! -f "$S34_DIR/metrics.json" ]; then
  say "ERROR: S34 produced no metrics.json -- not launching S35. Inspect runs/adair_v79/s34_train.log"
  exit 1
fi
say "S34 completed: $S34_DIR  best_psnr=$($PY -c "import json;print(json.load(open('$S34_DIR/metrics.json'))['best_psnr'])")"

say "waiting for ${NEED_MIB} MiB of free VRAM (other users' jobs are respected, never killed)"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge "$NEED_MIB" ] && break
  sleep 180
done
say "VRAM free: ${FREE} MiB -- launching S35-KD-FREQTEACHER"
$PY -m src.train.train --arm S35-KD-FREQTEACHER --seed 0 >> runs/adair_v79/s35_train.log 2>&1
say "S35 exited with code $?"

say "archiving both students into Minura's workspace"
$PY -m scripts.adair_audit.archive_students >> "$LOG" 2>&1
say "chain complete"
