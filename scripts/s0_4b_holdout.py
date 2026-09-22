"""S0.4b -- is the adaptive gain a real per-image property, or fitted noise?

S0.4 fit B gains per image against that image's OWN ground truth and scored on
the same pixels. The gap grew monotonically with B (+0.652 at B=4 to +1.036 at
B=24), which is exactly what fitting more free parameters to the answer looks
like. S0.1 guarded against precisely this -- it held out 50 pairs and found the
unconstrained frequency filter OVERFITS relative to a small spatial kernel.

So this splits each image spatially: fit alpha on the TOP half, score on the
BOTTOM half. Image-level properties (rain density, streak contrast) are shared
across halves, so a genuine per-image property transfers. Per-pixel noise does
not.

  ADAPTIVE-insample  fit on bottom, scored on bottom  -> the S0.4 number
  ADAPTIVE-holdout   fit on TOP,    scored on bottom  -> what is actually available
  STATIC             one global alpha, scored on bottom

If holdout collapses toward static, the S0.4 gap was fitting capacity and the
route is not supported. If it holds up, adaptivity is a real image-level signal
and a gate could in principle predict it.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
from PIL import Image

RAIN_IN = "data/test/derain/rain100L/input"
RAIN_GT = "data/test/derain/rain100L/target"


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1)
    e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, masks):
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1))) for m in masks]


def run(B):
    ins = sorted(glob.glob(os.path.join(RAIN_IN, "*")))
    A_tot = np.zeros((B, B)); c_tot = np.zeros(B); rows = []
    for p in ins:
        gt = os.path.join(RAIN_GT, os.path.basename(p))
        if not os.path.exists(gt):
            continue
        x, y = load(p), load(gt)
        if x.shape != y.shape:
            continue
        h = x.shape[0]; half = h // 2
        xb = bands(x, radial_masks(*x.shape[:2], B))
        # top half = fitting region, bottom half = scoring region
        Ftop = np.stack([b[:half].ravel() for b in xb], axis=1)
        Fbot = np.stack([b[half:].ravel() for b in xb], axis=1)
        ytop = y[:half].ravel(); ybot = y[half:].ravel()
        A_tot += Fbot.T @ Fbot; c_tot += Fbot.T @ ybot
        rows.append((x, y, half, Ftop, Fbot, ytop, ybot))
    n = len(rows)
    a_static = np.linalg.solve(A_tot + 1e-9 * np.eye(B), c_tot)
    base = ins_ = hold = st = 0.0
    I = 1e-9 * np.eye(B)
    for x, y, half, Ftop, Fbot, ytop, ybot in rows:
        shp = y[half:].shape
        a_in = np.linalg.solve(Fbot.T @ Fbot + I, Fbot.T @ ybot)   # in-sample
        a_ho = np.linalg.solve(Ftop.T @ Ftop + I, Ftop.T @ ytop)   # fit on top
        gt_b = y[half:]
        base += psnr(x[half:], gt_b)
        ins_ += psnr(np.clip((Fbot @ a_in).reshape(shp), 0, 1), gt_b)
        hold += psnr(np.clip((Fbot @ a_ho).reshape(shp), 0, 1), gt_b)
        st += psnr(np.clip((Fbot @ a_static).reshape(shp), 0, 1), gt_b)
    return n, base / n, st / n, hold / n, ins_ / n


print("=" * 78)
print("S0.4b  is adaptive band gain a real image property, or fitted noise?")
print("       fit alpha on TOP half, score on BOTTOM half (all scored on bottom)")
print("=" * 78)
print(f"  {'B':>3} {'n':>4} {'input':>8} {'STATIC':>8} {'HOLDOUT':>8} {'INSAMPLE':>9}"
      f" {'hold-stat':>10} {'insamp-stat':>12} {'surviving':>10}")
for B in (4, 6, 8, 12, 16, 24):
    n, b, s, h, i = run(B)
    surv = (h - s) / (i - s) * 100 if (i - s) > 1e-9 else 0.0
    print(f"  {B:>3} {n:>4} {b:>8.3f} {s:>8.3f} {h:>8.3f} {i:>9.3f}"
          f" {h - s:>+10.3f} {i - s:>+12.3f} {surv:>9.0f}%")
print()
print("  HOLDOUT-STATIC is the honest ceiling: gains an oracle could reach")
print("  WITHOUT having seen the pixels it is scored on.")
print("  'surviving' = what fraction of the in-sample gap survives the split.")
