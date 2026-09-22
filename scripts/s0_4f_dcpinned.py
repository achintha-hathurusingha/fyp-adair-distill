"""S0.4f -- how much of the ADAPTIVE advantage is mean-shift rather than shaping?

S0.4b measured held-out adaptive-minus-static at +0.510 dB with DC FREE, so alpha_0
could move the image mean. S0.4e then decomposed the STATIC arm and found the mean
degree of freedom worth +0.371 of its +0.789 -- nearly half.

That matters because a trained network does NOT need a band gate to shift the
mean: StudentV3 has 1x1 convs and biases throughout, so global brightness is
already free to it. Any oracle gain that is really mean correction is NOT
something the gate would ADD.

So this repeats S0.4b with ONE variable changed: DC pinned to S0.1's
mean-preserved convention (subtract the mean, gate, add it back), which makes
alpha_0 unable to move brightness.

  survives  -> the adaptive advantage is genuine per-image spectral SHAPING
  collapses -> the gate is largely re-deriving what the network already has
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


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, masks, pin_dc):
    """Band images. With pin_dc, filter the ZERO-MEAN signal (S0.1's convention)."""
    if pin_dc:
        mu = x.mean(axis=(0, 1), keepdims=True)
        X = np.fft.fft2(x - mu, axes=(0, 1))
    else:
        mu = 0.0
        X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1))) for m in masks], mu


def run(B, pin_dc):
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
        xb, mu = bands(x, radial_masks(*x.shape[:2], B), pin_dc)
        half = x.shape[0] // 2
        Ftop = np.stack([b[:half].ravel() for b in xb], 1)
        Fbot = np.stack([b[half:].ravel() for b in xb], 1)
        # with DC pinned the reconstruction adds mu back, so fit against y - mu
        off = (np.broadcast_to(mu, x.shape) if pin_dc else np.zeros_like(x))
        ytop = (y - off)[:half].ravel(); ybot = (y - off)[half:].ravel()
        A_tot += Fbot.T @ Fbot; c_tot += Fbot.T @ ybot
        rows.append((x, y, half, Ftop, Fbot, ytop, ybot, off))
    I = 1e-9 * np.eye(B)
    a_st = np.linalg.solve(A_tot + I, c_tot)
    base = st = ho = ins = 0.0
    for x, y, half, Ftop, Fbot, ytop, ybot, off in rows:
        shp = y[half:].shape
        ob = off[half:]
        a_in = np.linalg.solve(Fbot.T @ Fbot + I, Fbot.T @ ybot)
        a_ho = np.linalg.solve(Ftop.T @ Ftop + I, Ftop.T @ ytop)
        gt = y[half:]
        base += psnr(x[half:], gt)
        st += psnr(np.clip((Fbot @ a_st).reshape(shp) + ob, 0, 1), gt)
        ho += psnr(np.clip((Fbot @ a_ho).reshape(shp) + ob, 0, 1), gt)
        ins += psnr(np.clip((Fbot @ a_in).reshape(shp) + ob, 0, 1), gt)
    n = len(rows)
    return n, base / n, st / n, ho / n, ins / n


print("=" * 86)
print("S0.4f  adaptive-vs-static held out, DC FREE vs DC PINNED   (Rain100L)")
print("=" * 86)
print(f"  {'DC':<8}{'B':>3}{'input':>9}{'STATIC':>9}{'HOLDOUT':>9}{'INSAMP':>9}"
      f"{'hold-stat':>11}{'stat-input':>11}")
res = {}
for pin, lab in ((False, "free"), (True, "PINNED")):
    for B in (4, 8, 16, 24):
        n, b, s, h, i = run(B, pin)
        res[(lab, B)] = (h - s, s - b)
        print(f"  {lab:<8}{B:>3}{b:>9.3f}{s:>9.3f}{h:>9.3f}{i:>9.3f}"
              f"{h - s:>+11.3f}{s - b:>+11.3f}")
print()
print("  ADAPTIVE ADVANTAGE (hold-stat), the number that decides S3.4:")
for B in (4, 8, 16, 24):
    f, p = res[("free", B)][0], res[("PINNED", B)][0]
    print(f"    B={B:<3} free {f:+.3f}   pinned {p:+.3f}   "
          f"survives {p / f * 100 if f else 0:5.1f}%   vs 0.192 floor {p / 0.192:4.1f}x")
