"""Summarise block_proxy_*.json -> block_proxy_summary.json (deltas vs NAF seed 0, same iteration)."""
import json, glob
from pathlib import Path
H = Path(__file__).resolve().parent
runs = {Path(f).stem.replace("block_proxy_", ""): json.load(open(f)) for f in sorted(glob.glob(str(H / "block_proxy_*.json")))
        if "summary" not in f}
ref = {h["it"]: h for h in runs["NAF"]["hist"]}
rows = []
for name, r in runs.items():
    last = r["hist"][-1]; h1k = next((h for h in r["hist"] if h["it"] == 1000), None)
    rows.append({"arm": name, "params": r["params"], "gate_sat": r.get("hsb_gate_sat_mean"),
                 "dn@1k": round(h1k["dn"], 3), "dr@1k": round(h1k["dr"], 3),
                 "dn@3k": round(last["dn"], 3), "dr@3k": round(last["dr"], 3),
                 "d_dn@1k": round(h1k["dn"] - ref[1000]["dn"], 3), "d_dr@1k": round(h1k["dr"] - ref[1000]["dr"], 3),
                 "d_dn@3k": round(last["dn"] - ref[last["it"]]["dn"], 3), "d_dr@3k": round(last["dr"] - ref[last["it"]]["dr"], 3),
                 "mid_absmax": round(last["mid_absmax"], 2), "nonfinite": r["nonfinite_steps"]})
(H / "block_proxy_summary.json").write_text(json.dumps(rows, indent=1))
print(f"{'arm':12s} {'params':>7s} {'dn@1k':>7s} {'dr@1k':>7s} {'dn@3k':>7s} {'dr@3k':>7s} {'Δdn1k':>6s} {'Δdr1k':>6s} {'Δdn3k':>6s} {'Δdr3k':>6s} sat")
for r in rows:
    print(f"{r['arm']:12s} {r['params']:7d} {r['dn@1k']:7.2f} {r['dr@1k']:7.2f} {r['dn@3k']:7.2f} {r['dr@3k']:7.2f} {r['d_dn@1k']:+6.2f} {r['d_dr@1k']:+6.2f} {r['d_dn@3k']:+6.2f} {r['d_dr@3k']:+6.2f} {r['gate_sat']}")
