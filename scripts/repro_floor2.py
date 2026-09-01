"""Reproducibility floor, measured on a metric that does not depend on eval.

FIRST ATTEMPT WAS WRONG. It excluded `eval` when comparing configs -- correct,
since val_tasks does not affect training weights -- and then compared `psnr`,
which DEPENDS on eval. For the B0V3-KD-FEAT pair (one validating on the leaked
demo sets, one on clean) that returned 1.76 dB, which is the leak offset, not
nondeterminism. Pooling it gave 1.51 dB, a meaningless number.

TRAINING LOSS is the right quantity: it is computed on the training batches, is
independent of val_tasks entirely, and is the direct measure of whether two runs
followed the same trajectory. psnr is only comparable between runs that share an
eval set, so those are reported separately.
"""
import glob, json, os, itertools, collections
import numpy as np
import yaml

IGNORE_TOP = {"eval", "experiment", "arm", "config_source", "description"}


def norm_cfg(c):
    return {k: v for k, v in c.items() if k not in IGNORE_TOP}


def val_sets(c):
    return json.dumps((c.get("eval") or {}).get("val_tasks"), sort_keys=True)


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
        (p.split("/")[1], {e["iteration"]: e for e in h}, c))

print("TRAINING LOSS divergence between independent same-seed runs")
print("(eval-independent, so the leak offset cannot contaminate it)\n")
print(f"{'arm':<18}{'n its':>7}{'mean rel |d|':>14}{'first it':>10}{'rel |d| there':>15}  eval sets")
print("-" * 92)
rows = []
for (arm, seed), rs in sorted(runs.items()):
    for (n1, h1, c1), (n2, h2, c2) in itertools.combinations(rs, 2):
        common = sorted(i for i in (set(h1) & set(h2))
                        if "loss" in h1[i] and "loss" in h2[i])
        if len(common) < 3 or norm_cfg(c1) != norm_cfg(c2):
            continue
        rel = [abs(h1[i]["loss"] - h2[i]["loss"]) / max(h1[i]["loss"], 1e-12)
               for i in common]
        if max(rel) < 1e-12:
            continue                       # resume, not an independent run
        same_eval = "SAME" if val_sets(c1) == val_sets(c2) else "differ"
        print(f"{arm:<18}{len(common):>7}{np.mean(rel):>14.2e}{common[0]:>10}"
              f"{rel[0]:>15.2e}  {same_eval}")
        rows.append((arm, common, h1, h2, same_eval))

print()
print("PSNR divergence, ONLY for pairs sharing an eval set")
print(f"{'arm':<18}{'n its':>7}{'mean |d|':>11}{'max':>9}")
print("-" * 46)
pool = []
for arm, common, h1, h2, same_eval in rows:
    if same_eval != "SAME":
        print(f"{arm:<18}{'-':>7}{'skipped':>11}{'':>9}  eval sets differ, psnr not comparable")
        continue
    d = [abs(h1[i]["psnr"] - h2[i]["psnr"]) for i in common
         if "psnr" in h1[i] and "psnr" in h2[i]]
    if d:
        pool.extend(d)
        print(f"{arm:<18}{len(d):>7}{np.mean(d):>11.4f}{max(d):>9.4f}")

print()
if pool:
    a = np.array(pool); sig = a.mean() / 1.1284
    print(f"POOLED mean |d| {a.mean():.4f} dB over {len(a)} comparisons"
          f"  ->  one-run 95% band +/-{1.96*np.sqrt(2)*sig:.4f}")
else:
    print("NO same-seed pair in the corpus shares an eval set, so the")
    print("reproducibility floor CANNOT be measured on psnr from existing runs.")
    print("Training-loss divergence above is the only direct evidence available.")
