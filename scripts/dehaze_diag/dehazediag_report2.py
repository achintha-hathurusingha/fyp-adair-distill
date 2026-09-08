"""dehazediag_report2.py -- cross-seed analysis from /tmp/dehazediag_seeds.json."""
from __future__ import annotations

import json
import numpy as np

D = json.load(open("/tmp/dehazediag_seeds.json"))
print("checkpoints:")
for k, v in D["ckpts"].items():
    print(f"  {k:<16} iter {v['iteration']}  params {v['n_params']:,}  {v['path']}")

ARMS = {"S11-W24-KD": ["S11-W24-KD_s0", "S11-W24-KD_s1", "S11-W24-KD_s2"],
        "B0V3": ["B0V3_s0", "B0V3_s1", "B0V3_s2"]}
SETS = ["dehaze", "derain", "denoise_s25"]


def col(tag, sname, key):
    return np.array([r[key] for r in D["rows"][f"{tag}|{sname}"]])


def names(tag, sname):
    return [r["name"] for r in D["rows"][f"{tag}|{sname}"]]


print("\n" + "=" * 104)
print("A. SET MEANS AND CROSS-SEED SD, under three metrics")
print("=" * 104)
print(f"{'arm':<12}{'set':<12}{'metric':<12}" + "".join(f"{s:>10}" for s in
                                                        ["seed0", "seed1", "seed2"])
      + f"{'mean':>10}{'SD':>10}{'range':>10}")
summary = {}
for arm, tags in ARMS.items():
    for sname in SETS:
        for metric in ["psnr_raw", "psnr_offset", "psnr_affine"]:
            vals = np.array([col(t, sname, metric).mean() for t in tags])
            sd = vals.std(ddof=1)
            summary[(arm, sname, metric)] = (vals, sd)
            print(f"{arm:<12}{sname:<12}{metric:<12}"
                  + "".join(f"{v:10.4f}" for v in vals)
                  + f"{vals.mean():10.4f}{sd:10.4f}{vals.max()-vals.min():10.4f}")
        print()

print("=" * 104)
print("B. HOW MUCH CROSS-SEED VARIANCE DOES THE GLOBAL-DC CORRECTION REMOVE?")
print("=" * 104)
print(f"{'arm':<12}{'set':<12}{'SD raw':>10}{'SD off':>10}{'SD aff':>10}"
      f"{'var removed by DC':>20}{'by affine':>12}")
for arm in ARMS:
    for sname in SETS:
        sr = summary[(arm, sname, 'psnr_raw')][1]
        so = summary[(arm, sname, 'psnr_offset')][1]
        sa = summary[(arm, sname, 'psnr_affine')][1]
        print(f"{arm:<12}{sname:<12}{sr:10.4f}{so:10.4f}{sa:10.4f}"
              f"{1-(so/sr)**2:20.3f}{1-(sa/sr)**2:12.3f}")

print("\n" + "=" * 104)
print("C. DOES THE SEED'S MEAN GLOBAL OFFSET b PREDICT ITS DEHAZE PSNR?")
print("=" * 104)
for sname in SETS:
    print(f"\n  --- {sname} ---")
    xs, ys = [], []
    for arm, tags in ARMS.items():
        for t in tags:
            b = col(t, sname, "b")
            p = col(t, sname, "psnr_raw").mean()
            xs.append(np.abs(b).mean())
            ys.append(p)
            print(f"    {t:<16} mean b {b.mean():+.5f} ({b.mean()*255:+.2f}/255)"
                  f"  mean|b| {np.abs(b).mean():.5f}  PSNR {p:.4f}")
    xs, ys = np.array(xs), np.array(ys)
    print(f"    corr(mean|b|, PSNR) over all 6 ckpts = {np.corrcoef(xs, ys)[0,1]:+.4f}")
    # within-arm (removes the arm/capacity effect)
    for arm, tags in ARMS.items():
        b = np.array([np.abs(col(t, sname, "b")).mean() for t in tags])
        p = np.array([col(t, sname, "psnr_raw").mean() for t in tags])
        print(f"    within {arm:<12} corr = {np.corrcoef(b, p)[0,1]:+.4f}  "
              f"(n=3, descriptive only)")

print("\n" + "=" * 104)
print("D. PAIRED PER-IMAGE SEED DIFFERENCES -- is a seed gap carried by a few images?")
print("=" * 104)
for arm, tags in ARMS.items():
    for sname in SETS:
        print(f"\n  --- {arm} / {sname} ---")
        for i in range(3):
            for j in range(i + 1, 3):
                a, b_ = tags[i], tags[j]
                assert names(a, sname) == names(b_, sname)
                d = col(a, sname, "psnr_raw") - col(b_, sname, "psnr_raw")
                do = col(a, sname, "psnr_offset") - col(b_, sname, "psnr_offset")
                n = len(d)
                se = d.std(ddof=1) / np.sqrt(n)
                order = np.argsort(-np.abs(d))
                top10 = np.abs(d[order[:max(1, n // 10)]]).sum() / np.abs(d).sum()
                nm = names(a, sname)
                print(f"    s{i}-s{j}: mean {d.mean():+.4f}  med {np.median(d):+.4f}  "
                      f"SD {d.std(ddof=1):.4f}  SE {se:.4f}  t {d.mean()/se:+6.2f}  "
                      f"frac|d| in worst 10% imgs {top10:.3f}  "
                      f"[{d.min():+.2f},{d.max():+.2f}]")
                print(f"            after DC correction: mean {do.mean():+.4f}  "
                      f"SD {do.std(ddof=1):.4f}  "
                      f"t {do.mean()/(do.std(ddof=1)/np.sqrt(n)):+6.2f}   "
                      f"sign(+) frac {float((d>0).mean()):.3f}")
                if sname == "dehaze" and i == 0 and j == 1:
                    print("            top-5 |d| images: " + ", ".join(
                        f"{nm[k]} {d[k]:+.2f}" for k in order[:5]))

print("\n" + "=" * 104)
print("E. WHAT n WOULD A PAIRED PER-IMAGE TEST NEED / GIVE?")
print("   SE of the paired mean difference, per set, averaged over the 3 seed pairs")
print("=" * 104)
for arm, tags in ARMS.items():
    for sname in SETS:
        ses = []
        for i in range(3):
            for j in range(i + 1, 3):
                d = col(tags[i], sname, "psnr_raw") - col(tags[j], sname, "psnr_raw")
                ses.append(d.std(ddof=1) / np.sqrt(len(d)))
        n = len(col(tags[0], sname, "psnr_raw"))
        print(f"  {arm:<12}{sname:<12} n={n:4d}  paired SE {np.mean(ses):.4f} dB  "
              f"-> MDE (80% power, alpha .05) {2.8*np.mean(ses):.4f} dB")
