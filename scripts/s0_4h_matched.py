"""S0.4h -- was my static baseline fitted on the pixels it was scored on?

s0_4b/f/g accumulated the STATIC normal equations from the BOTTOM halves:

    A_tot += Fbot.T @ Fbot ;  c_tot += Fbot.T @ ybot

and scored on the bottom. The ADAPTIVE arm was fitted on the TOP half and scored
on the bottom. So static saw its own scoring pixels and adaptive did not -- an
asymmetry that advantages static and makes adaptive-minus-static UNDERSTATE
adaptivity.

This runs both arms fitted on TOP, scored on BOTTOM, changing nothing else, and
reports the reported vs matched delta side by side.
"""
from __future__ import annotations
import glob, os
import numpy as np
from PIL import Image

IN_D, GT_D = "data/test/derain/rain100L/input", "data/test/derain/rain100L/target"


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0, 1, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def angular_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    th = np.mod(np.arctan2(fy, fx), np.pi)
    e = np.linspace(0, np.pi, B + 1); e[-1] += 1e-9
    m = [((th >= e[i]) & (th < e[i + 1])) for i in range(B)]
    m[0] = m[0] | ((fy == 0) & (fx == 0))
    return m


def bands_pinned(x, masks):
    mu = x.mean(axis=(0, 1), keepdims=True)
    X = np.fft.fft2(x - mu, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * k[..., None], axes=(0, 1))) for k in masks], mu


def run(B, maskfn):
    rows = []
    Abot = np.zeros((B, B)); cbot = np.zeros(B)
    Atop = np.zeros((B, B)); ctop = np.zeros(B)
    for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
        g = os.path.join(GT_D, os.path.basename(p))
        if not os.path.exists(g):
            continue
        x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.
        y = np.asarray(Image.open(g).convert("RGB"), np.float64) / 255.
        if x.shape != y.shape:
            continue
        xb, mu = bands_pinned(x, maskfn(*x.shape[:2], B))
        half = x.shape[0] // 2
        Ft = np.stack([b[:half].ravel() for b in xb], 1)
        Fb = np.stack([b[half:].ravel() for b in xb], 1)
        off = np.broadcast_to(mu, x.shape)
        yt = (y - off)[:half].ravel(); yb = (y - off)[half:].ravel()
        Abot += Fb.T @ Fb; cbot += Fb.T @ yb
        Atop += Ft.T @ Ft; ctop += Ft.T @ yt
        rows.append((x, y, half, Ft, Fb, yt, off))
    I = 1e-9 * np.eye(B)
    a_bot = np.linalg.solve(Abot + I, cbot)      # static fitted on SCORED half
    a_top = np.linalg.solve(Atop + I, ctop)      # static fitted on HELD-OUT half
    sb = st = ad = 0.0
    for x, y, half, Ft, Fb, yt, off in rows:
        shp = y[half:].shape; ob = off[half:]; gt = y[half:]
        a_ho = np.linalg.solve(Ft.T @ Ft + I, Ft.T @ yt)
        sb += psnr(np.clip((Fb @ a_bot).reshape(shp) + ob, 0, 1), gt)
        st += psnr(np.clip((Fb @ a_top).reshape(shp) + ob, 0, 1), gt)
        ad += psnr(np.clip((Fb @ a_ho).reshape(shp) + ob, 0, 1), gt)
    n = len(rows)
    return sb / n, st / n, ad / n


print("=" * 88)
print("S0.4h  was the static baseline fitted on its own scoring pixels?  (DC pinned)")
print("=" * 88)
print(f"  {'geom':<10}{'B':>3}{'static(bot)':>13}{'static(top)':>13}{'adaptive':>11}"
      f"{'as reported':>14}{'MATCHED':>10}{'verdict':>13}")
worst = -9
for name, fn in (("radial", radial_masks), ("oriented", angular_masks)):
    for B in (4, 8, 16, 24):
        sb, st, ad = run(B, fn)
        rep, mat = ad - sb, ad - st
        if name == "oriented":
            worst = max(worst, mat)
        v = "CLOSED" if mat < 0.10 else ("unresolved" if mat < 0.20 else "BUILD")
        print(f"  {name:<10}{B:>3}{sb:>13.4f}{st:>13.4f}{ad:>11.4f}"
              f"{rep:>+14.4f}{mat:>+10.4f}{v:>13}")
print()
print(f"  Largest ORIENTED matched delta: {worst:+.4f}")
print(f"  vs +0.20 build bar: {'below -- do not build' if worst < 0.20 else 'CLEARS'}")
print(f"  vs +0.10 closed bar: {'all closed' if worst < 0.10 else 'one or more cross into unresolved'}")
