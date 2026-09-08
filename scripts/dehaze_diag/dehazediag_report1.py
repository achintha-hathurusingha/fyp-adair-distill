"""dehazediag_report1.py -- distributional analysis of /tmp/dehazediag_affine.json."""
from __future__ import annotations

import json
import re
import numpy as np

D = json.load(open("/tmp/dehazediag_affine.json"))
print("ckpt", D["ckpt"], "iter", D["iteration"], "notes", D.get("notes"))
sets = D["sets"]


def stats(a):
    a = np.asarray(a, dtype=float)
    q1, q2, q3 = np.percentile(a, [25, 50, 75])
    return dict(n=len(a), mean=a.mean(), sd=a.std(ddof=1), med=q2,
                iqr=q3 - q1, q1=q1, q3=q3, mn=a.min(), mx=a.max())


def fmt(s):
    return (f"n={s['n']:4d} mean={s['mean']:8.4f} sd={s['sd']:7.4f} "
            f"med={s['med']:8.4f} IQR={s['iqr']:7.4f} "
            f"[{s['mn']:.4f}, {s['mx']:.4f}]")


print("\n" + "=" * 100)
print("1. PER-IMAGE PSNR DISTRIBUTION (raw), and effect of the DC / affine correction")
print("=" * 100)
for k in ["raw:dehaze", "raw:derain", "raw:denoise_s15", "raw:denoise_s25",
          "raw:denoise_s50"]:
    rows = sets[k]
    p = np.array([r["psnr_raw"] for r in rows])
    po = np.array([r["psnr_offset"] for r in rows])
    poc = np.array([r["psnr_offset_perchan"] for r in rows])
    pa = np.array([r["psnr_affine"] for r in rows])
    print(f"\n--- {k} ---")
    print("  raw       ", fmt(stats(p)))
    print("  +offset   ", fmt(stats(po)))
    print("  +perchan  ", fmt(stats(poc)))
    print("  +affine   ", fmt(stats(pa)))
    d = po - p
    da = pa - p
    print(f"  GAIN from global offset : mean {d.mean():+.4f}  med {np.median(d):+.4f}"
          f"  IQR {np.percentile(d,75)-np.percentile(d,25):.4f}"
          f"  [{d.min():+.4f}, {d.max():+.4f}]")
    print(f"  GAIN from affine        : mean {da.mean():+.4f}  med {np.median(da):+.4f}"
          f"  [{da.min():+.4f}, {da.max():+.4f}]")
    dcf = np.array([r["dc_frac_of_mse"] for r in rows])
    print(f"  DC fraction of MSE      : mean {dcf.mean():.4f}  med {np.median(dcf):.4f}"
          f"  q1 {np.percentile(dcf,25):.4f} q3 {np.percentile(dcf,75):.4f}"
          f"  max {dcf.max():.4f}")
    lf16 = np.array([r["lowfreq_frac_16"] for r in rows])
    lf64 = np.array([r["lowfreq_frac_64"] for r in rows])
    print(f"  low-freq frac of resid  : 16px {lf16.mean():.4f}   64px {lf64.mean():.4f}")
    b = np.array([r["dc_offset_b"] for r in rows])
    print(f"  optimal offset b        : mean {b.mean():+.5f} sd {b.std(ddof=1):.5f}"
          f"  med {np.median(b):+.5f}  |b| med {np.median(np.abs(b)):.5f}"
          f"  [{b.min():+.5f}, {b.max():+.5f}]   (in [0,1] units; x255 -> "
          f"{np.median(np.abs(b))*255:.2f} levels)")
    a_ = np.array([r["affine_a"] for r in rows])
    print(f"  optimal gain a          : mean {a_.mean():.4f} sd {a_.std(ddof=1):.4f}"
          f"  [{a_.min():.4f}, {a_.max():.4f}]")
    # trimmed mean
    order = np.argsort(p)
    k5 = int(np.ceil(0.05 * len(p)))
    print(f"  mean dropping worst 5%  : {p[order[k5:]].mean():.4f} "
          f"(drops {k5} imgs, +{p[order[k5:]].mean()-p.mean():+.4f})")
    print(f"  mean dropping worst 10% : {p[order[int(np.ceil(0.10*len(p))):]].mean():.4f}")
    worst = [(rows[i]["name"], p[i]) for i in order[:6]]
    best = [(rows[i]["name"], p[i]) for i in order[-4:]]
    print("  worst 6 :", ", ".join(f"{n} {v:.2f}" for n, v in worst))
    print("  best 4  :", ", ".join(f"{n} {v:.2f}" for n, v in best))

print("\n" + "=" * 100)
print("2. HAZE PARAMETERS vs PER-IMAGE PSNR (sots_clean)")
print("=" * 100)
rows = sets["raw:dehaze"]
pat = re.compile(r"^(\d+)_([\d.]+)_([\d.]+)$")
A, BETA, P, B, MC, MI = [], [], [], [], [], []
bad = []
for r in rows:
    m = pat.match(r["name"])
    if not m:
        bad.append(r["name"])
        continue
    A.append(float(m.group(2)))
    BETA.append(float(m.group(3)))
    P.append(r["psnr_raw"])
    B.append(r["dc_offset_b"])
    MC.append(r["mean_clean"])
    MI.append(r["mean_input"])
A, BETA, P, B = map(np.array, (A, BETA, P, B))
MC, MI = np.array(MC), np.array(MI)
print(f"parsed {len(A)} / {len(rows)} filenames; unparsed: {bad[:5]}")
print(f"A     values: {sorted(set(A.tolist()))}")
print(f"beta  values: {sorted(set(BETA.tolist()))}")


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


print(f"\ncorr(beta, psnr)      = {corr(BETA, P):+.4f}")
print(f"corr(A,    psnr)      = {corr(A, P):+.4f}")
print(f"corr(mean_clean, psnr)= {corr(MC, P):+.4f}")
print(f"corr(mean_input, psnr)= {corr(MI, P):+.4f}")
print(f"corr(beta, |b|)       = {corr(BETA, np.abs(B)):+.4f}")
print(f"corr(beta, b)         = {corr(BETA, B):+.4f}")
print(f"corr(A, b)            = {corr(A, B):+.4f}")
# R^2 of a 2-var linear model
X = np.column_stack([np.ones_like(BETA), BETA, A])
coef, *_ = np.linalg.lstsq(X, P, rcond=None)
pred = X @ coef
r2 = 1 - ((P - pred) ** 2).sum() / ((P - P.mean()) ** 2).sum()
print(f"\nR^2 of PSNR ~ 1 + beta + A : {r2:.4f}   coefs {coef}")
X2 = np.column_stack([np.ones_like(BETA), BETA, A, MC])
coef2, *_ = np.linalg.lstsq(X2, P, rcond=None)
r22 = 1 - ((P - X2 @ coef2) ** 2).sum() / ((P - P.mean()) ** 2).sum()
print(f"R^2 of PSNR ~ 1 + beta + A + mean_clean : {r22:.4f}")

print("\nPSNR by beta bucket:")
for bv in sorted(set(BETA.tolist())):
    s = P[BETA == bv]
    print(f"  beta={bv:<5} n={len(s):4d}  mean {s.mean():7.3f}  sd {s.std(ddof=1):6.3f}"
          f"  med {np.median(s):7.3f}  [{s.min():.2f}, {s.max():.2f}]")
print("\nPSNR by A bucket:")
for av in sorted(set(A.tolist())):
    s = P[A == av]
    print(f"  A={av:<6} n={len(s):4d}  mean {s.mean():7.3f}  sd {s.std(ddof=1):6.3f}")

print("\n" + "=" * 100)
print("3. SENSITIVITY OF SET-MEAN PSNR TO A UNIFORM GLOBAL BRIGHTNESS SHIFT")
print("   MSE(delta) = (mse_raw - b^2) + (b - delta)^2, exact modulo clipping")
print("=" * 100)
hdr = "  delta(/255) " + "".join(f"{d:>10}" for d in
                                 ["-2", "-1", "-0.5", "0", "+0.5", "+1", "+2"])
print(hdr)
for k in ["raw:dehaze", "raw:derain", "raw:denoise_s25"]:
    rows = sets[k]
    mse = np.array([r["mse_raw"] for r in rows])
    b = np.array([r["dc_offset_b"] for r in rows])
    var = mse - b ** 2
    line = f"  {k:<12}"
    base = None
    for dv in [-2, -1, -0.5, 0, 0.5, 1, 2]:
        d = dv / 255.0
        m = var + (b - d) ** 2
        val = float(np.mean(-10 * np.log10(m)))
        if dv == 0:
            base = val
        line += f"{val:10.4f}"
    print(line)
    line = f"  {'  (delta dB)':<12}"
    for dv in [-2, -1, -0.5, 0, 0.5, 1, 2]:
        d = dv / 255.0
        m = var + (b - d) ** 2
        val = float(np.mean(-10 * np.log10(m))) - base
        line += f"{val:+10.4f}"
    print(line)

print("\n" + "=" * 100)
print("4. IMAGE SIZES")
print("=" * 100)
for k in ["raw:dehaze", "raw:derain", "raw:denoise_s25"]:
    rows = sets[k]
    shp = sorted({(r["h"], r["w"]) for r in rows})
    px = np.array([r["h"] * r["w"] for r in rows], dtype=float)
    print(f"  {k:<14} distinct shapes {len(shp)}  e.g. {shp[:4]}  "
          f"px mean {px.mean():.0f} min {px.min():.0f} max {px.max():.0f}")

print("\n" + "=" * 100)
print("5. RAW vs EMA weights")
print("=" * 100)
for s in ["dehaze", "derain", "denoise_s25"]:
    pr = np.mean([r["psnr_raw"] for r in sets[f"raw:{s}"]])
    pe = np.mean([r["psnr_raw"] for r in sets[f"ema:{s}"]])
    print(f"  {s:<12} raw {pr:.4f}   ema {pe:.4f}   diff {pe-pr:+.4f}")
