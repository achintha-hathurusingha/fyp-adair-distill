"""S0.4j -- vertical-strip holdout: the design that satisfies BOTH constraints.

Three previous designs each broke one requirement:
  top/bottom    exchangeability BROKEN (luminance d=0.80, sky above / ground below)
  interleaved   independence BROKEN (rows 1 px apart, vertical autocorr 0.954)
  checkerboard  independence BROKEN at any affordable size (vertical autocorr is
                still 0.162 at 16 px and 0.059 at 32 px on a 321-row image)

The residual autocorrelation is strongly ANISOTROPIC because streaks are near
vertical (93 deg):
  vertical    0.954 @1px  0.629 @4px  0.350 @8px  0.162 @16px   -> <0.10 at 23 px
  horizontal  0.640 @1px  0.032 @4px  0.001 @8px  0.001 @16px   -> <0.10 at  3 px

So splitting by COLUMNS decorrelates in a few px, while every strip still spans
the full image height and therefore sky AND ground equally.

  GUARD: at a strip boundary the nearest opposite-class pixel is 1 px away at
  0.640, so a margin is discarded on each side of every strip. guard=0 is run as
  a control -- it should leak, and by how much measures the boundary effect.

If the advantage is FLAT across strip widths at guard=4, independence is achieved
and the value is real. If it still falls with width, the guard is too small.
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


def strip_cols(w, W, guard):
    """Column indices for fit and score, alternating strips of width W,
    discarding `guard` px at each strip edge."""
    c = np.arange(w)
    sid = c // W
    pos = c % W
    keep = (pos >= guard) & (pos < W - guard)
    return c[(sid % 2 == 0) & keep], c[(sid % 2 == 1) & keep]


def run(B, maskfn, W, guard):
    rows = []
    A = np.zeros((B, B)); cv = np.zeros(B)
    for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
        g = os.path.join(GT_D, os.path.basename(p))
        if not os.path.exists(g):
            continue
        x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.
        y = np.asarray(Image.open(g).convert("RGB"), np.float64) / 255.
        if x.shape != y.shape:
            continue
        fc, sc = strip_cols(x.shape[1], W, guard)
        if len(fc) < B * 4 or len(sc) < B * 4:
            return None
        xb, mu = bands_pinned(x, maskfn(*x.shape[:2], B))
        Ff = np.stack([b[:, fc].ravel() for b in xb], 1)
        Fs = np.stack([b[:, sc].ravel() for b in xb], 1)
        off = np.broadcast_to(mu, x.shape)
        yf = (y - off)[:, fc].ravel(); 
        A += Ff.T @ Ff; cv += Ff.T @ yf
        rows.append((x, y, sc, Ff, Fs, yf, off))
    I = 1e-9 * np.eye(B)
    a_st = np.linalg.solve(A + I, cv)
    base = st = ad = 0.0
    for x, y, sc, Ff, Fs, yf, off in rows:
        shp = y[:, sc].shape; ob = off[:, sc]; gt = y[:, sc]
        a_ad = np.linalg.solve(Ff.T @ Ff + I, Ff.T @ yf)
        base += psnr(x[:, sc], gt)
        st += psnr(np.clip((Fs @ a_st).reshape(shp) + ob, 0, 1), gt)
        ad += psnr(np.clip((Fs @ a_ad).reshape(shp) + ob, 0, 1), gt)
    n = len(rows)
    return base / n, st / n, ad / n


print("=" * 96)
print("S0.4j  VERTICAL-STRIP holdout -- exchangeable AND independent  (DC pinned, n=100)")
print("=" * 96)
print("  reference: top/bottom B=4 radial +0.1040   interleaved +0.4121   in-sample +0.6860")
print()
print(f"  {'geom':<10}{'B':>3}{'strip':>7}{'guard':>7}{'STATIC':>9}{'ADAPT':>9}"
      f"{'adapt-static':>14}{'verdict':>13}")
res = {}
for name, fn in (("radial", radial_masks), ("oriented", angular_masks)):
    for B in (4, 24):
        for W, guard in ((16, 0), (16, 4), (32, 4), (64, 4)):
            r = run(B, fn, W, guard)
            if r is None:
                print(f"  {name:<10}{B:>3}{W:>7}{guard:>7}   too few columns retained")
                continue
            b, s, a = r
            d = a - s
            res[(name, B, W, guard)] = d
            v = "CLOSED" if d < 0.10 else ("unresolved" if d < 0.20 else "BUILD")
            print(f"  {name:<10}{B:>3}{W:>7}{guard:>7}{s:>9.4f}{a:>9.4f}{d:>+14.4f}{v:>13}")
        print()
print("  FLATNESS across strip width at guard=4 => independence achieved:")
for name in ("radial", "oriented"):
    for B in (4, 24):
        v = [res.get((name, B, W, 4)) for W in (16, 32, 64)]
        if all(q is not None for q in v):
            print(f"    {name:<9} B={B:<3} 16/32/64 = {v[0]:+.4f} {v[1]:+.4f} {v[2]:+.4f}"
                  f"   spread {max(v)-min(v):.4f}")
    g0, g4 = res.get((name, 4, 16, 0)), res.get((name, 4, 16, 4))
    if g0 is not None and g4 is not None:
        print(f"    {name:<9} boundary leak at W=16: guard0 {g0:+.4f} vs guard4 {g4:+.4f}"
              f"  = {g0-g4:+.4f}")
