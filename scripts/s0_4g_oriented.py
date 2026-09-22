"""S0.4g -- does an ORIENTED band gate carry per-image signal radial cannot see?

S0.4f killed the radial band gate: with DC pinned the adaptive advantage is
-0.046 dB, i.e. the whole apparent +0.510 was a global mean shift the network
already has for free.

But radial masks are ROTATIONALLY INVARIANT BY CONSTRUCTION. They cannot encode
orientation at any magnitude, and rain's per-image variation is largely in
orientation (real RainTrainL spans 60-120 deg, circular sd 13.2) and density. So
S0.4f was structurally blind to the axis most likely to carry the signal.

This swaps radial rings for ANGULAR WEDGES -- the orientation analogue -- holding
everything else fixed: DC pinned to S0.1's mean-preserved convention, alpha fitted
on each image's TOP half and scored on the BOTTOM, same corpus, same B values.

PRE-REGISTERED READING BANDS (fixed before this was run, agreed with the analysis
session and committed to the plan):
    >= +0.20   real per-image orientation signal; S3.4 returns on oriented bands
    +0.10..+0.20   unresolved; needs the oriented STATIC ceiling before deciding
    <  +0.10   route closes on BOTH geometries; write the negative and stop
+0.20 is the early-window derain seed floor (0.192): an effect a trained arm could
not resolve is not worth 98,544 params against a 3.482 dB gap.
"""
from __future__ import annotations

import glob
import os

import numpy as np
from PIL import Image

IN_D, GT_D = "data/test/derain/rain100L/input", "data/test/derain/rain100L/target"


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def angular_masks(h, w, B):
    """B angular wedges over [0, pi). Hermitian symmetry of a real signal's FFT
    makes theta and theta+pi the same band, so wedges are mirrored."""
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    th = np.mod(np.arctan2(fy, fx), np.pi)          # [0, pi)
    edges = np.linspace(0.0, np.pi, B + 1)
    edges[-1] += 1e-9
    masks = [((th >= edges[i]) & (th < edges[i + 1])) for i in range(B)]
    # DC has no orientation; park it in band 0 (it is pinned out anyway)
    masks[0] = masks[0] | ((fy == 0) & (fx == 0))
    return masks


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands_pinned(x, masks):
    """DC pinned: filter the zero-mean signal, S0.1's convention."""
    mu = x.mean(axis=(0, 1), keepdims=True)
    X = np.fft.fft2(x - mu, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1))) for m in masks], mu


def run(B, maskfn):
    rows = []
    A_tot = np.zeros((B, B)); c_tot = np.zeros(B)
    for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
        g = os.path.join(GT_D, os.path.basename(p))
        if not os.path.exists(g):
            continue
        x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
        y = np.asarray(Image.open(g).convert("RGB"), dtype=np.float64) / 255.0
        if x.shape != y.shape:
            continue
        xb, mu = bands_pinned(x, maskfn(*x.shape[:2], B))
        half = x.shape[0] // 2
        Ftop = np.stack([b[:half].ravel() for b in xb], 1)
        Fbot = np.stack([b[half:].ravel() for b in xb], 1)
        off = np.broadcast_to(mu, x.shape)
        ytop = (y - off)[:half].ravel(); ybot = (y - off)[half:].ravel()
        A_tot += Fbot.T @ Fbot; c_tot += Fbot.T @ ybot
        rows.append((x, y, half, Ftop, Fbot, ytop, ybot, off))
    I = 1e-9 * np.eye(B)
    a_st = np.linalg.solve(A_tot + I, c_tot)
    base = st = ho = 0.0
    for x, y, half, Ftop, Fbot, ytop, ybot, off in rows:
        shp = y[half:].shape; ob = off[half:]; gt = y[half:]
        a_ho = np.linalg.solve(Ftop.T @ Ftop + I, Ftop.T @ ytop)
        base += psnr(x[half:], gt)
        st += psnr(np.clip((Fbot @ a_st).reshape(shp) + ob, 0, 1), gt)
        ho += psnr(np.clip((Fbot @ a_ho).reshape(shp) + ob, 0, 1), gt)
    n = len(rows)
    return n, base / n, st / n, ho / n


# partition sanity: wedges must cover every frequency exactly once
for B in (4, 8):
    tot = sum(m.astype(int) for m in angular_masks(64, 64, B))
    assert tot.min() == 1 and tot.max() == 1, f"angular partition broken at B={B}"
print("  partition check: angular wedges cover each frequency exactly once  OK\n")

print("=" * 84)
print("S0.4g  ORIENTED (angular) vs RADIAL band gate, DC PINNED, held out")
print("=" * 84)
print(f"  {'geometry':<10}{'B':>3}{'input':>9}{'STATIC':>9}{'HOLDOUT':>9}{'hold-stat':>11}")
res = {}
for name, fn in (("radial", radial_masks), ("ORIENTED", angular_masks)):
    for B in (4, 8, 16, 24):
        n, b, s, h = run(B, fn)
        res[(name, B)] = h - s
        print(f"  {name:<10}{B:>3}{b:>9.3f}{s:>9.3f}{h:>9.3f}{h - s:>+11.3f}")
print()
print("  PRE-REGISTERED: >=+0.20 S3.4 returns | +0.10..+0.20 unresolved | <+0.10 closed")
for B in (4, 8, 16, 24):
    o = res[("ORIENTED", B)]
    v = "RETURNS" if o >= 0.20 else ("unresolved" if o >= 0.10 else "CLOSED")
    print(f"    B={B:<3} oriented {o:+.3f}   radial {res[('radial', B)]:+.3f}   -> {v}")
