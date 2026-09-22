"""S0.4c -- why does a MORE CONSTRAINED family beat the full linear ceiling?

Band gains are a strict subset of the full linear filter (piecewise-constant real
H over B radial bands, versus arbitrary complex H per frequency). So S0.4's
STATIC arm CANNOT legitimately exceed S0.1's full linear ceiling -- yet it does:
+0.78 dB over input versus S0.1's +0.22 on real rain, 3.5x.

One of the two measurements is wrong, or they are not the same quantity. Two
candidate causes, and this separates them by running the SAME static arm under
S0.1's corpus and split:

  corpus   S0.4 used Rain100L TEST (100 pairs); S0.1 used RainTrainL (200)
  holdout  S0.1 fit on 150 and scored 50 held out; S0.4 fit and scored the same

Reported four ways so the cause is identifiable rather than inferred.
"""
from __future__ import annotations

import glob
import os

import numpy as np
from PIL import Image

CORPORA = {
    "Rain100L-test": ("data/test/derain/rain100L/input",
                      "data/test/derain/rain100L/target"),
    "RainTrainL":    ("data/Train/Derain/input",
                      "data/Train/Derain/target"),
}


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, m):
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * k[..., None], axes=(0, 1))) for k in m]


def collect(in_dir, gt_dir, B, limit=None):
    out = []
    for p in sorted(glob.glob(os.path.join(in_dir, "*")))[:limit]:
        gt = os.path.join(gt_dir, os.path.basename(p))
        if not os.path.exists(gt):
            continue
        x, y = load(p), load(gt)
        if x.shape != y.shape:
            continue
        F = np.stack([b.ravel() for b in bands(x, radial_masks(*x.shape[:2], B))], 1)
        out.append((x, y, F))
    return out


def evaluate(name, in_dir, gt_dir, B, split):
    data = collect(in_dir, gt_dir, B)
    n = len(data)
    if n == 0:
        print(f"  {name:<16} no data"); return
    I = 1e-9 * np.eye(B)
    if split:                       # S0.1 protocol: fit on first 75%, score rest
        k = int(n * 0.75)
        fit, score = data[:k], data[k:]
    else:                           # S0.4 protocol: fit and score the same set
        fit = score = data
    A = sum(F.T @ F for _, _, F in fit)
    c = sum(F.T @ y.ravel() for _, y, F in fit)
    a = np.linalg.solve(A + I, c)
    base = out = 0.0
    for x, y, F in score:
        base += psnr(x, y)
        out += psnr(np.clip((F @ a).reshape(x.shape), 0, 1), y)
    nb = len(score)
    print(f"  {name:<16} {'held-out' if split else 'in-sample':<10} "
          f"n_fit={len(fit):<4} n_score={nb:<4} input {base/nb:7.3f}  "
          f"static {out/nb:7.3f}  gain {out/nb - base/nb:+7.3f}")


print("=" * 92)
print("S0.4c  static band-gain arm under both corpora and both protocols  (B=24)")
print("=" * 92)
print("  S0.1 reference: full linear ceiling on REAL rain = +0.22 dB")
print("  band gains are a SUBSET of the full linear filter, so gain must be <= that")
print()
for cname, (i, g) in CORPORA.items():
    if not os.path.isdir(i):
        print(f"  {cname:<16} missing"); continue
    for split in (False, True):
        evaluate(cname, i, g, 24, split)
print()
print("  If RainTrainL/held-out lands near +0.22, the discrepancy is corpus+protocol")
print("  and S0.4b's design already corrects it. If not, one measurement is wrong.")
