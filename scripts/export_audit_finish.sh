#!/bin/bash
# Finishes the deployability audit once the three AI Hub compiles land.
# collect() submits the profile job for any compile that has succeeded, then
# harvests latency + the compute-unit split; running it repeatedly is safe --
# every id is persisted, so nothing is ever resubmitted.
cd /home/minura/fyp-adair-distill
PY=/home/minura/venvs/sots-audit/bin/python
for i in $(seq 1 240); do
  $PY scripts/export_audit_ten.py collect
  if $PY -c "
import json,sys
d=json.load(open('reports/export_audit_ten.json'))
need=[m for m in ('DFPIR','HOGformer','BioIR')
      if not (d[m].get('aihub',{}).get('latency_ms') or d[m].get('aihub',{}).get('error'))]
sys.exit(1 if need else 0)
"; then break; fi
  sleep 300
done
$PY scripts/export_audit_ten.py finalize
$PY scripts/export_audit_ten.py report
