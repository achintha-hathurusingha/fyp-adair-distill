"""spec_scan_arms.py -- enumerate EVERY run on disk and report its training tasks.
Answers: does any denoise-only or dehaze-only specialist exist?"""
import sys, glob, yaml
from pathlib import Path
REPO = Path("/home/minura/fyp-adair-distill")
rows = []
for cfgp in sorted(REPO.glob("runs/*/*/*/config.yaml")):
    try:
        c = yaml.safe_load(open(cfgp))
    except Exception as e:
        rows.append((str(cfgp.relative_to(REPO)), f"UNREADABLE {e}", "", "", "")); continue
    tasks = c.get("data", {}).get("tasks") or c.get("tasks") or {}
    tl = sorted(tasks.keys()) if isinstance(tasks, dict) else tasks
    val = c.get("eval", {}).get("val_tasks") or {}
    leak = [f"{k}:{v}" for k, v in val.items() if "demo" in str(v)]
    ck = cfgp.parent/"last.pth"
    rows.append((str(cfgp.parent.relative_to(REPO)), ",".join(tl) if tl else "?",
                 c.get("model", {}).get("width"), c.get("config_source"),
                 ("LEAK:"+";".join(leak)) if leak else "clean"))
print(f"{'run':<66}{'tasks':<26}{'w':>4}  {'leak':<10} source")
for r in rows:
    print(f"{r[0]:<66}{r[1]:<26}{str(r[2]):>4}  {r[4]:<10} {r[3]}")
single = [r for r in rows if r[1] and "," not in r[1] and r[1] != "?"]
print("\n\n===== SINGLE-TASK ARMS ON DISK =====")
for r in single:
    print(f"  {r[1]:<12} {r[0]}  (width {r[2]})")
from collections import Counter
print("\ntask-set census:", Counter(r[1] for r in rows))
