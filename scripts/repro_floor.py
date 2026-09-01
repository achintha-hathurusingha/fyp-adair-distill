"""Measure the reproducibility floor from EVERY same-arm same-seed run pair.

The 0.109 dB figure that started this rests on ONE pair (b0v3_kd_feat vs
s33_ctrl_live). A single |d| draw has CV 0.756, so one observation of 0.109 is
consistent with an underlying value roughly between 0.03 and 0.25 -- the exact
single-draw problem this project has logged repeatedly. If "nondeterminism
dominates seed" is going to be asserted, it needs more than one draw.

The run corpus holds several same-arm same-seed pairs. For each:
  * confirm the configs are equivalent (ignoring eval/val_tasks and paths, which
    do not affect training weights)
  * compare psnr at every MATCHED iteration
  * report mean |d| per pair, and pooled

Pairs where one run is a resume of the other would show |d| = 0 and are reported
as such rather than silently averaged in.
"""
import glob, json, os, itertools, collections
import numpy as np
import yaml

IGNORE_TOP = {"eval", "experiment", "arm", "config_source", "description"}


def norm_cfg(c):
    return {k: v for k, v in c.items() if k not in IGNORE_TOP}


runs = collections.defaultdict(list)
for p in glob.glob("runs/*/*/*/config.yaml"):
    d = os.path.dirname(p)
    sf, hf = os.path.join(d, "seed.txt"), os.path.join(d, "history.json")
    if not (os.path.exists(sf) and os.path.exists(hf)):
        continue
    try:
        h = json.load(open(hf)); c = yaml.safe_load(open(p))
    except Exception:
        continue
    if len(h) < 3:
        continue
    runs[(p.split("/")[2], open(sf).read().strip())].append(
        (p.split("/")[1], {e["iteration"]: e for e in h}, c, d))

print(f"{'arm':<20}{'runs':>6}{'matched its':>13}{'mean |d| psnr':>15}{'max':>9}  note")
print("-" * 84)
alld = []
for (arm, seed), rs in sorted(runs.items()):
    if len(rs) < 2:
        continue
    for (n1, h1, c1, _), (n2, h2, c2, _) in itertools.combinations(rs, 2):
        common = sorted(i for i in (set(h1) & set(h2))
                        if "psnr" in h1[i] and "psnr" in h2[i])
        if len(common) < 3:
            continue
        cfg_same = norm_cfg(c1) == norm_cfg(c2)
        d = [abs(h1[i]["psnr"] - h2[i]["psnr"]) for i in common]
        note = "" if cfg_same else "CONFIG DIFFERS (excluded)"
        if max(d) < 1e-9:
            note = "identical -> resume, not an independent run (excluded)"
        elif cfg_same:
            alld.extend(d)
        print(f"{arm:<20}{len(rs):>6}{len(common):>13}{np.mean(d):>15.4f}"
              f"{max(d):>9.4f}  {note}")

print()
if alld:
    a = np.array(alld)
    sigma = a.mean() / 1.1284
    print(f"POOLED over {len(a)} matched-iteration comparisons from independent")
    print(f"same-seed run pairs with equivalent configs:")
    print(f"  mean |d|            {a.mean():.4f} dB")
    print(f"  median              {np.median(a):.4f}")
    print(f"  implied sigma       {sigma:.4f}")
    print(f"  one-run 95% band    +/-{1.96 * np.sqrt(2) * sigma:.4f} dB")
    print()
    print(f"  vs the single-pair figure that started this:   0.109")
    print(f"  vs the late-window 'seed' floor:               0.108")
else:
    print("no independent same-seed pairs with equivalent configs")
