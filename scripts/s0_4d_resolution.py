"""S0.4d -- is the ceiling discrepancy a RESOLUTION artifact?

S0.4c ruled out corpus and holdout: RainTrainL held-out (S0.1's own corpus and
split) gives +0.789 dB from a band-gain family that is a strict SUBSET of the
full linear filter S0.1 bounds at +0.22. A subset cannot beat its superset, so
the two numbers must not be the same quantity.

scripts/oriented_ceiling.py:82 sets PATCH = 128 and :94 center_crops every image.
So S0.1 measures on 128x128 CENTRE CROPS. S0.4 measured at native resolution
(Rain100L 481x321). This runs the identical static band-gain arm at both scales
on the same corpus and split, so scale is the only variable.

If the 128-crop arm collapses toward +0.22, both measurements are correct and
S0.1's ceiling simply does not describe full-resolution behaviour -- which
matters, because the deployed model runs at full resolution and S3.3's +0.07 kill
criterion is justified by reference to that ceiling.
"""
from __future__ import annotations

import glob
import os

import numpy as np
from PIL import Image

IN_D, GT_D = "data/Train/Derain/input", "data/Train/Derain/target"


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def center_crop(a, n):
    h, w = a.shape[:2]
    if h < n or w < n:
        return None
    t, l = (h - n) // 2, (w - n) // 2
    return a[t:t + n, l:l + n]


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, m):
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * k[..., None], axes=(0, 1))) for k in m]


def run(B, crop):
    data = []
    for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
        g = os.path.join(GT_D, os.path.basename(p))
        if not os.path.exists(g):
            continue
        x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
        y = np.asarray(Image.open(g).convert("RGB"), dtype=np.float64) / 255.0
        if x.shape != y.shape:
            continue
        if crop:
            x, y = center_crop(x, crop), center_crop(y, crop)
            if x is None:
                continue
        F = np.stack([b.ravel() for b in bands(x, radial_masks(*x.shape[:2], B))], 1)
        data.append((x, y, F))
    n = len(data)
    k = int(n * 0.75)
    fit, sc = data[:k], data[k:]
    A = sum(F.T @ F for _, _, F in fit)
    c = sum(F.T @ y.ravel() for _, y, F in fit)
    a = np.linalg.solve(A + 1e-9 * np.eye(B), c)
    base = out = 0.0
    for x, y, F in sc:
        base += psnr(x, y)
        out += psnr(np.clip((F @ a).reshape(x.shape), 0, 1), y)
    m = len(sc)
    return n, m, base / m, out / m


print("=" * 84)
print("S0.4d  same static band-gain arm, RainTrainL, 150/50 split, two SCALES")
print("=" * 84)
print("  S0.1 measures on 128x128 centre crops (oriented_ceiling.py:82,94)")
print("  and reports the full linear ceiling on real rain as +0.22 dB")
print()
print(f"  {'scale':<14}{'B':>3}{'n':>6}{'n_score':>9}{'input':>9}{'static':>9}{'gain':>9}")
for crop, lab in ((128, "128x128 crop"), (None, "native")):
    for B in (8, 16, 24):
        n, m, b, o = run(B, crop)
        print(f"  {lab:<14}{B:>3}{n:>6}{m:>9}{b:>9.3f}{o:>9.3f}{o - b:>+9.3f}")
print()
print("  If the crop rows land near +0.22 and native stays near +0.79, both")
print("  measurements are right and S0.1's ceiling is a 128-crop quantity that")
print("  does not bound full-resolution behaviour.")
