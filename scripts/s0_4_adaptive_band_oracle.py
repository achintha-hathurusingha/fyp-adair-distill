"""S0.4 -- does INPUT-ADAPTIVE band gating beat the best STATIC linear filter?

S0.1 measured the ceiling of the best single fixed linear filter: +0.223 dB on
real Rain100L. Reparameterization forces linearity, and a merged linear filter
cannot depend on its input -- so that ceiling bounds the whole model class the
static block belongs to, which is why S3.3 was built to detect an effect smaller
than its own noise floor.

THE CLAIM UNDER TEST (verified numerically below, not assumed): a band-constant
spectral mask is exactly an input-gated bank of FIXED filters,

    IFFT( M(x) . FFT(x) ) = SUM_b alpha_b(x) * (g_b conv x),   g_b = IFFT(1_band_b)

If true, reparameterization removed precisely the alpha_b(x) and nothing else,
and restoring them keeps every filter fixed (hence exportable) while making the
EFFECTIVE filter differ per image. That is a strictly larger class than one fixed
filter, so S0.1's +0.223 does not bound it.

WHAT THIS MEASURES. Same band basis for both arms, so the ONLY variable is
whether the gains may vary per image:
  STATIC   one alpha vector shared by every image   (the S0.1-class ceiling)
  ADAPTIVE per-image optimal alpha                  (the oracle for the new class)
Both are ORACLES -- solved in closed form against the ground truth. No network
can beat them, so the gap between them is the maximum adaptivity can ever buy.

If ADAPTIVE - STATIC is at/near zero the route is dead and that is a cheap,
publishable negative. If it is materially above the 0.192 dB derain seed floor,
S3.4 is worth seeds.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:
    sys.exit("PIL missing")

RAIN_IN = "data/test/derain/rain100L/input"
RAIN_GT = "data/test/derain/rain100L/target"


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def radial_masks(h, w, B):
    """B radial frequency bands covering the plane exactly once."""
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r = r / r.max()
    edges = np.linspace(0.0, 1.0, B + 1)
    edges[-1] += 1e-9
    return [((r >= edges[i]) & (r < edges[i + 1])) for i in range(B)]


def band_images(x, masks):
    """x_b = IFFT(FFT(x) * mask_b), real. Fixed filters, applied once."""
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1))) for m in masks]


def verify_identity():
    """The decomposition must be exact, or nothing below means anything."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((32, 32, 3))
    masks = radial_masks(32, 32, 6)
    alpha = rng.standard_normal(6)
    X = np.fft.fft2(x, axes=(0, 1))
    M = sum(a * m for a, m in zip(alpha, masks))
    lhs = np.real(np.fft.ifft2(X * M[..., None], axes=(0, 1)))
    rhs = sum(a * xb for a, xb in zip(alpha, band_images(x, masks)))
    err = float(np.abs(lhs - rhs).max())
    print(f"  identity check  max|LHS-RHS| = {err:.3e}  "
          f"{'EXACT' if err < 1e-10 else 'FAILED'}")
    if err >= 1e-10:
        sys.exit("decomposition identity failed -- the premise is wrong")
    # and the masks must partition: sum of masks == 1 everywhere
    tot = sum(m.astype(int) for m in masks)
    print(f"  partition check unique coverage = {tot.min()}..{tot.max()} "
          f"{'OK' if tot.min() == 1 and tot.max() == 1 else 'FAILED'}")


def run(B, limit=None):
    ins = sorted(glob.glob(os.path.join(RAIN_IN, "*")))
    if limit:
        ins = ins[:limit]
    if not ins:
        sys.exit(f"no images at {RAIN_IN}")

    # static: accumulate normal equations across ALL images, solve once
    A_tot = np.zeros((B, B))
    c_tot = np.zeros(B)
    per_img = []

    for p in ins:
        stem = os.path.basename(p)
        gt = os.path.join(RAIN_GT, stem)
        if not os.path.exists(gt):
            continue
        x, y = load(p), load(gt)
        if x.shape != y.shape:
            continue
        h, w = x.shape[:2]
        xb = band_images(x, radial_masks(h, w, B))
        F = np.stack([b.ravel() for b in xb], axis=1)      # (N, B)
        t = y.ravel()
        A = F.T @ F
        c = F.T @ t
        A_tot += A
        c_tot += c
        per_img.append((x, y, F, A, c))

    n = len(per_img)
    a_static = np.linalg.solve(A_tot + 1e-9 * np.eye(B), c_tot)

    base = ad = st = 0.0
    for x, y, F, A, c in per_img:
        a_ad = np.linalg.solve(A + 1e-9 * np.eye(B), c)     # per-image optimum
        r_ad = (F @ a_ad).reshape(x.shape)
        r_st = (F @ a_static).reshape(x.shape)
        base += psnr(x, y)
        ad += psnr(np.clip(r_ad, 0, 1), y)
        st += psnr(np.clip(r_st, 0, 1), y)
    return n, base / n, st / n, ad / n


if __name__ == "__main__":
    print("=" * 74)
    print("S0.4  adaptive band-gain oracle vs static band-gain oracle -- Rain100L")
    print("=" * 74)
    verify_identity()
    print()
    print(f"  {'B':>3} {'n':>4} {'input':>9} {'STATIC':>9} {'ADAPTIVE':>9} "
          f"{'adapt-static':>13} {'vs floor':>9}")
    FLOOR = 0.192      # derain windowed seed floor, 3k-18k
    for B in (4, 6, 8, 12, 16, 24):
        n, b, s, a = run(B)
        print(f"  {B:>3} {n:>4} {b:>9.3f} {s:>9.3f} {a:>9.3f} "
              f"{a - s:>+13.3f} {(a - s) / FLOOR:>8.1f}x")
    print()
    print("  STATIC   = one alpha for every image  -> the S0.1-class ceiling")
    print("  ADAPTIVE = per-image optimal alpha    -> oracle for the gated class")
    print("  Both are ORACLES solved against ground truth; no network beats them.")
