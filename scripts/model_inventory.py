"""Inventory of every model WE trained: what it tested, where its checkpoint is, what it scored.

Built by walking runs/, reading each run's own saved config (not the authored YAML -- the
config builder silently drops unknown top-level keys, which is how a loss once stayed inert
for a whole run), and joining against the clean re-scores.
"""
import glob
import json
import os

import yaml

os.chdir("/home/minura/fyp-adair-distill")

# what each arm was for. Kept here rather than parsed, because "the idea" is not in the config.
IDEA = {
    "B0V3":            "baseline: StudentV3 architecture, GT-only, 3 tasks",
    "B0V2-KD-FEAT":    "NAFNet backbone + response&feature KD -- architecture control for B0V3",
    "B0V3-KD-FEAT":    "StudentV3 + response&feature KD from AdaIR -- the w16 workhorse",
    "B0V3-KD-FEAT-LN": "as above but LayerNorm at full resolution -- isolates the norm swap",
    "B0V3-DFMG":       "frequency mining via the Plancherel identity (conv-square-pool)",
    "B0V3-DFMG-DFC":   "DFMG + degradation-frequency-curve loss (DFC loss DID run: dfc_last logged and decreasing)",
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


# Which arms have any seed-qualified score key. If an arm has one, then an unqualified
# key belongs to a SPECIFIC seed, and must not be lent to the arm's other seeds.
SEEDED = set()
for _k in scores:
    _b = _k.split(" (")[0].strip()
    if " seed" in _b:
        SEEDED.add(norm(_b.split(" seed")[0]))


def match(arm, seed, seeds_present):
    """Attach a score only when it demonstrably belongs to THIS run.

    Two earlier versions of this got it wrong in ways that produced plausible numbers:
    a prefix match lent B0V3-KD-FEAT's scores to every B0V3* arm, and an arm-level
    fallback labelled S11-W24-KD seed 2 -- still training at 69k -- with seed 0's
    final scores. Blank is the correct output when we cannot prove ownership.
    """
    for k, v in scores.items():
        if norm(k.split(" (")[0].strip()) == norm("%s seed%s" % (arm, seed)):
            return v
    if str(seed) != "0":
        return None       # unqualified keys are seed 0 here; a named seed needs a named key
    for k, v in scores.items():
        if norm(k.split(" (")[0].split(" seed")[0].strip()) == norm(arm):
            return v
    return None


def eval_roots(cfg):
    """Every root this run actually validated on, read from its own saved config.

    Two config schemas exist in runs/: the current `eval.val_tasks: {task: root}`
    mapping, and an older single-task `eval.val_root: <root>`. An earlier version of
    this scanned the 300 characters after the literal string "val_tasks", which for
    old-schema configs (no such string) degenerated into matching the word "demo"
    anywhere in the first 300 characters of the file. That marked six M-DEHAZE* arms
    `clean` when they had in fact validated on test/dehaze/demo, and marked
    M-DEHAZE / M-DERAIN `LEAKED` only because "(gap demo)" appears in their
    free-text description. Parse the config instead of pattern-matching near it.
    """
    out = []

    def rec(o):
        if isinstance(o, dict):
            vt = o.get("val_tasks")
            if isinstance(vt, dict):
                out.extend(str(v) for v in vt.values())
            vr = o.get("val_root")
            if isinstance(vr, str):
                out.append(vr)
            for v in o.values():
                rec(v)
        elif isinstance(o, list):
            for v in o:
                rec(v)

    rec(cfg)
    return out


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
        ev = eval_roots(yaml.safe_load(open(os.path.join(d, "config.yaml"))))
        leaked = any("demo" in r for r in ev) if ev else None
    except Exception:
        leaked = None
    rows.append(dict(arm=arm, seed=seed, iters=it, ckpt=ck, leaked=leaked,
                     size_mb=os.path.getsize(ck) / 1e6))

# Arms with no hand-written idea get one DERIVED from their own saved config: the keys
# that differ from their family baseline. That is what the arm actually tested, and unlike
# a guess from the name it is checkable.
BASE = {"B0V3": "B0V3", "S1": "B0V3", "S3": "B0V3", "B0V2": "B0V2", "B0": "B0V3",
        "M-": "M-DEHAZE", "DERAIN": "DERAIN-ONLY-W16"}
SKIP = {"seed", "out_root", "run_name", "exp_name", "tag", "notes", "output_dir",
        "arm", "config_source", "name", "resume", "resume_from", "ckpt_dir"}


def flat(d, pre=""):
    o = {}
    for k, v in (d or {}).items():
        kk = pre + str(k)
        if isinstance(v, dict):
            o.update(flat(v, kk + "."))
        else:
            o[kk] = v
    return o


def load_cfg(path):
    try:
        return flat(yaml.safe_load(open(path)))
    except Exception:
        return {}


cfg_by_arm = {}
for r in rows:
    cfg_by_arm.setdefault(r["arm"], load_cfg(os.path.join(os.path.dirname(r["ckpt"]),
                                                          "config.yaml")))


def derived_idea(arm):
    # the run's own config usually states its purpose; that beats any diff or guess
    mine0 = cfg_by_arm.get(arm) or {}
    for k in ("description", "desc", "purpose"):
        for kk, vv in mine0.items():
            if kk.split(".")[-1] == k and isinstance(vv, str) and len(vv) > 8:
                return vv.strip()
    base = None
    for pre, b in sorted(BASE.items(), key=lambda kv: -len(kv[0])):
        if arm.startswith(pre) and b in cfg_by_arm and b != arm:
            base = cfg_by_arm[b]
            break
    mine = cfg_by_arm.get(arm) or {}
    if not base or not mine:
        return "--"
    diff = [k for k in sorted(set(base) | set(mine))
            if k.split(".")[-1] not in SKIP and base.get(k) != mine.get(k)]
    if not diff:
        return "config identical to its baseline"
    show = ", ".join("%s=%s" % (k.split(".")[-1], mine.get(k)) for k in diff[:4])
    return "(from config) " + show + (" ...+%d more" % (len(diff) - 4) if len(diff) > 4 else "")


rows.sort(key=lambda r: (r["arm"], r["seed"]))
print("| arm | seed | iters | idea | clean dn/dr/dh | eval | checkpoint |")
print("|---|---|---:|---|---|---|---|")
for r in rows:
    grp = [q for q in rows if q["arm"] == r["arm"] and q["seed"] == r["seed"]]
    top = max(q["iters"] for q in grp)
    owner = sorted([q for q in grp if q["iters"] == top],
                   key=lambda q: (q["leaked"] is not False, q["ckpt"]))[0]
    seeds_present = {q["seed"] for q in rows if q["arm"] == r["arm"]}
    s = match(r["arm"], r["seed"], seeds_present) if r["ckpt"] == owner["ckpt"] else None
    sc = ("%.3f / %.3f / %.3f" % (s["psnr_denoise"], s["psnr_derain"], s["psnr_dehaze"])
          if s else "--")
    ev = "LEAKED" if r["leaked"] else ("clean" if r["leaked"] is False else "?")
    print("| %s | %s | %s | %s | %s | %s | `%s` (%.0f MB) |"
          % (r["arm"], r["seed"], "{:,}".format(r["iters"]),
             IDEA.get(r["arm"]) or derived_idea(r["arm"]), sc, ev, r["ckpt"], r["size_mb"]))
print()
print("total runs with a checkpoint: %d, %.1f GB"
      % (len(rows), sum(r["size_mb"] for r in rows) / 1000))
