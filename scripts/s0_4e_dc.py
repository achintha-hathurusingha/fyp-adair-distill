"""S0.4e -- is the residual ceiling discrepancy the DC/mean degree of freedom?

fyp-6e's hypothesis, flagged not asserted: the lowest radial band contains DC, so
fitting alpha_0 permits a global brightness correction, and rain is additive and
bright.

The mechanism turns out to be on S0.1's side. oriented_ceiling.py:133 —

    def apply_response(img, resp):
        '''Apply a frequency response per channel, mean-preserved ...'''
        mu = x.mean()
        out = real(ifft2(fft2(x - mu) * resp)) + mu

S0.1's "full linear filter" is applied MEAN-PRESERVED: DC is pinned, not free.
The band-gain family has a free DC gain. So neither family is a subset of the
other — S0.1's can shape every frequency but cannot move the mean; S0.4's can
move the mean but only in B piecewise-constant steps. "A subset cannot beat its
superset" never applied, because it was never a subset.

This is s0_4d verbatim with ONE variable changed: DC pinned to S0.1's convention.
If the pinned arm collapses toward +0.22, both measurements were always correct
and the discrepancy is entirely the mean degree of freedom.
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


def run(B, crop, pin_dc):
    """pin_dc=False reproduces s0_4d exactly. pin_dc=True adopts S0.1's
    mean-preserved convention: decompose x-mu, fit against y-mu, add mu back."""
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
        if pin_dc:
            mu = x.mean(axis=(0, 1), keepdims=True)      # per channel, as S0.1
            F = np.stack([b.ravel() for b in
                          bands(x - mu, radial_masks(*x.shape[:2], B))], 1)
            data.append((x, y, F, mu))
        else:
            F = np.stack([b.ravel() for b in
                          bands(x, radial_masks(*x.shape[:2], B))], 1)
            data.append((x, y, F, None))
    n = len(data)
    k = int(n * 0.75)
    fit, sc = data[:k], data[k:]
    A = sum(F.T @ F for _, _, F, _ in fit)
    if pin_dc:
        c = sum(F.T @ (y - mu).ravel() for _, y, F, mu in fit)
    else:
        c = sum(F.T @ y.ravel() for _, y, F, _ in fit)
    a = np.linalg.solve(A + 1e-9 * np.eye(B), c)
    base = out = 0.0
    for x, y, F, mu in sc:
        base += psnr(x, y)
        rec = (F @ a).reshape(x.shape) + (mu if pin_dc else 0.0)
        out += psnr(np.clip(rec, 0, 1), y)
    m = len(sc)
    return n, m, base / m, out / m


print("=" * 88)
print("S0.4e  static band-gain arm, RainTrainL, same 75/25 split as s0_4d")
print("       ONE variable vs s0_4d: DC free (s0_4d) vs DC pinned (S0.1 convention)")
print("=" * 88)
print("  S0.1 measures 128x128 centre crops, mean-preserved, ceiling +0.22 dB")
print()
print(f"  {'DC':<11}{'scale':<14}{'B':>3}{'input':>9}{'static':>9}{'gain':>9}")
res = {}
for pin, plab in ((False, "free"), (True, "PINNED")):
    for crop, lab in ((128, "128x128 crop"), (None, "native")):
        for B in (8, 16, 24):
            n, m, b, o = run(B, crop, pin)
            res[(pin, lab, B)] = o - b
            print(f"  {plab:<11}{lab:<14}{B:>3}{b:>9.3f}{o:>9.3f}{o - b:>+9.3f}")
    print()

print("  DC degree of freedom is worth (free - pinned):")
for lab in ("128x128 crop", "native"):
    for B in (8, 16, 24):
        d = res[(False, lab, B)] - res[(True, lab, B)]
        print(f"    {lab:<14} B={B:<3} {d:+.3f} dB")
print()
print("  RECONCILIATION TEST: pinned @ 128x128 crop vs S0.1's +0.22 dB")
for B in (8, 16, 24):
    v = res[(True, "128x128 crop", B)]
    verdict = "CONSISTENT" if v <= 0.30 else "STILL EXCEEDS"
    print(f"    B={B:<3} {v:+.3f} dB  -> {verdict}")
