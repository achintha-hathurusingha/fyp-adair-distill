"""S0.4i -- is the adaptive advantage real, or an artefact of top/bottom split?

S0.4h (matched fitting, both arms fitted on the held-out half) gives oriented
+0.2893 / +0.3038 at B=16/24, which CLEARS the +0.20 build bar and would reopen
S3.4. Reproduced independently by both sessions on the correct corpus.

But the split itself is suspect. A single alpha pooled over 100 images, with only
B<=24 parameters, should transfer between halves of the SAME images almost
exactly. It does not: static(top) 25.5692 vs static(bot) 25.8743 at oriented
B=24, a 0.305 dB drop. Rain100L scenes are not vertically exchangeable -- sky
above, ground below -- so "fit on top, score on bottom" is a holdout ACROSS A
DOMAIN SHIFT, and the adaptive arm pays that shift while the original
static-on-bottom arm did not.

INTERLEAVED rows remove the shift: even and odd rows sample the same content,
the same sky and the same ground, so image-level properties transfer while
per-pixel fitting still cannot. Everything else is held identical, and both
splits run in ONE script so the only variable is which rows go where.

  interleaved ~ +0.10  -> the top/bottom shift INFLATED the advantage; route stays closed
  interleaved ~ +0.30  -> adaptivity is real at deployment-relevant size; route REOPENS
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


def split_idx(h, mode):
    """Return (fit_rows, score_rows). Only this differs between the two designs."""
    if mode == "topbot":
        return np.arange(0, h // 2), np.arange(h // 2, h)
    return np.arange(0, h, 2), np.arange(1, h, 2)      # interleaved


def run(B, maskfn, mode):
    rows = []
    Afit = np.zeros((B, B)); cfit = np.zeros(B)
    for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
        g = os.path.join(GT_D, os.path.basename(p))
        if not os.path.exists(g):
            continue
        x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.
        y = np.asarray(Image.open(g).convert("RGB"), np.float64) / 255.
        if x.shape != y.shape:
            continue
        xb, mu = bands_pinned(x, maskfn(*x.shape[:2], B))
        fi, si = split_idx(x.shape[0], mode)
        Ff = np.stack([b[fi].ravel() for b in xb], 1)
        Fs = np.stack([b[si].ravel() for b in xb], 1)
        off = np.broadcast_to(mu, x.shape)
        yf = (y - off)[fi].ravel(); ys = (y - off)[si].ravel()
        Afit += Ff.T @ Ff; cfit += Ff.T @ yf
        rows.append((x, y, si, Ff, Fs, yf, off))
    I = 1e-9 * np.eye(B)
    a_st = np.linalg.solve(Afit + I, cfit)          # both arms fit on the SAME half
    base = st = ad = 0.0
    for x, y, si, Ff, Fs, yf, off in rows:
        shp = y[si].shape; ob = off[si]; gt = y[si]
        a_ad = np.linalg.solve(Ff.T @ Ff + I, Ff.T @ yf)
        base += psnr(x[si], gt)
        st += psnr(np.clip((Fs @ a_st).reshape(shp) + ob, 0, 1), gt)
        ad += psnr(np.clip((Fs @ a_ad).reshape(shp) + ob, 0, 1), gt)
    n = len(rows)
    return base / n, st / n, ad / n


print("=" * 92)
print("S0.4i  adaptive advantage under TOP/BOTTOM vs INTERLEAVED splitting (DC pinned)")
print("       both arms fitted on the fit-half, scored on the score-half, one variable changed")
print("=" * 92)
print(f"  {'geom':<10}{'B':>3}{'split':>13}{'input':>9}{'STATIC':>9}{'ADAPT':>9}"
      f"{'adapt-static':>14}{'verdict':>13}")
res = {}
for name, fn in (("radial", radial_masks), ("oriented", angular_masks)):
    for B in (4, 16, 24):
        for mode in ("topbot", "interleaved"):
            b, s, a = run(B, fn, mode)
            d = a - s
            res[(name, B, mode)] = d
            v = "CLOSED" if d < 0.10 else ("unresolved" if d < 0.20 else "BUILD")
            print(f"  {name:<10}{B:>3}{mode:>13}{b:>9.4f}{s:>9.4f}{a:>9.4f}"
                  f"{d:>+14.4f}{v:>13}")
        print()
print("  ORIENTED, the deciding rows:")
for B in (4, 16, 24):
    t, i = res[("oriented", B, "topbot")], res[("oriented", B, "interleaved")]
    print(f"    B={B:<3} top/bot {t:+.4f}   interleaved {i:+.4f}   "
          f"shift accounts for {t - i:+.4f}")
