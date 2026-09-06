"""Inventory of every model WE trained: what it tested, where its checkpoint is, what it scored.

Built by walking runs/, reading each run's own saved config (not the authored YAML -- the
config builder silently drops unknown top-level keys, which is how a loss once stayed inert
for a whole run), and joining against the clean re-scores.
"""
import glob
import json
import os

os.chdir("/home/minura/fyp-adair-distill")

# what each arm was for. Kept here rather than parsed, because "the idea" is not in the config.
IDEA = {
    "B0V3":            "baseline: StudentV3 architecture, GT-only, 3 tasks",
    "B0V2-KD-FEAT":    "NAFNet backbone + response&feature KD -- architecture control for B0V3",
    "B0V3-KD-FEAT":    "StudentV3 + response&feature KD from AdaIR -- the w16 workhorse",
    "B0V3-KD-FEAT-LN": "as above but LayerNorm at full resolution -- isolates the norm swap",
    "B0V3-DFMG":       "frequency mining via the Plancherel identity (conv-square-pool)",
    "B0V3-DFMG-DFC":   "DFMG + degradation-frequency-curve loss (the loss was INERT: config key dropped)",
    "B0V3-DFMG-BANK":  "DFMG with a fixed oriented basis (DCFNet-style) -- regressed derain",
    "B0V3-DFMG-V2":    "basis bank + DFC supervision; identical to BANK once the dropped key was found",
    "S11-W24":         "width 24, GT-only -- the control that separates width from width x KD",
    "S11-W24-KD":      "width 24 + KD -- the project's strongest student (seeds 0,1,2)",
    "S11-W32":         "width 32, GT-only -- capacity sweep",
    "S11-W16-DEEP":    "deeper not wider, GT-only -- capacity sweep",
    "S12-SBG":         "separable band gate + self-distillation from our own w24 student",
    "S13-DW":          "derain sampling weight 2.0 (25/50/25) -- RECIPE only, no arch change",
    "S14-DWF":         "S13 + per-task decoder FiLM -- stopped at 15k, degraded derain",
    "S15-NOSTRIP":     "strip-pooling gate REMOVED -- breaks the DCP/strip confound",
    "S16-NODCP":       "dark-channel prior REMOVED -- the other half of that confound",
    "DERAIN-ONLY-W16": "single-task derain, GT-only -- measures task interference",
    "DERAIN-ONLY-KD":  "single-task derain + KD -- KD is neutral in isolation",
    "DERAIN-W50":      "50% derain share, GT-only -- the first evidence sampling matters",
    "M-DEHAZE":        "single-task dehaze baseline (early phase)",
    "M-DEHAZE-KD":     "single-task dehaze + KD (early phase)",
}

scores = {}
for f in ("reports/clean_eval_rescore.json", "reports/arm_rescores.json"):
    try:
        for k, v in json.load(open(f)).items():
            c = v.get("clean", v)
            if c.get("psnr_dehaze"):
                scores.setdefault(k.split(" (")[0].strip(), c)
    except Exception:
        pass


def norm(s):
    return s.upper().replace(" ", "").replace("-", "").replace("_", "")


def match(arm, seed):
    """EXACT match only. A fuzzy prefix match previously assigned B0V3-KD-FEAT's scores
    to every arm beginning 'B0V3' -- a wrong number is worse than a blank."""
    want_seed = norm("%s seed%s" % (arm, seed))
    want = norm(arm)
    for k, v in scores.items():
        base = k.split(" (")[0].strip()
        if norm(base) == want_seed:
            return v
    for k, v in scores.items():
        base = k.split(" (")[0].split(" seed")[0].strip()
        if norm(base) == want:
            return v
    return None


rows = []
for h in glob.glob("runs/*/*/*/history.json"):
    d = os.path.dirname(h)
    base = os.path.basename(d)
    arm = base.split("_seed")[0]
    seed = base.split("_seed")[-1].split("_")[0] if "_seed" in base else "?"
    try:
        hist = json.load(open(h))
        it = hist[-1].get("iteration") or 0
    except Exception:
        continue
    if it < 3000 or arm in ("src", "__pycache__"):
        continue
    ck = os.path.join(d, "last.pth")
    if not os.path.exists(ck):
        continue
    try:
        cfg = open(os.path.join(d, "config.yaml")).read()
        leaked = "demo" in cfg.split("val_tasks")[-1][:300]
    except Exception:
        leaked = None
    rows.append(dict(arm=arm, seed=seed, iters=it, ckpt=ck, leaked=leaked,
                     size_mb=os.path.getsize(ck) / 1e6))

rows.sort(key=lambda r: (r["arm"], r["seed"]))
print("| arm | seed | iters | idea | clean dn/dr/dh | eval | checkpoint |")
print("|---|---|---:|---|---|---|---|")
for r in rows:
    s = match(r["arm"], r["seed"])
    sc = ("%.3f / %.3f / %.3f" % (s["psnr_denoise"], s["psnr_derain"], s["psnr_dehaze"])
          if s else "--")
    ev = "LEAKED" if r["leaked"] else ("clean" if r["leaked"] is False else "?")
    print("| %s | %s | %s | %s | %s | %s | `%s` (%.0f MB) |"
          % (r["arm"], r["seed"], "{:,}".format(r["iters"]),
             IDEA.get(r["arm"], "--"), sc, ev, r["ckpt"], r["size_mb"]))
print()
print("total runs with a checkpoint: %d, %.1f GB"
      % (len(rows), sum(r["size_mb"] for r in rows) / 1000))
