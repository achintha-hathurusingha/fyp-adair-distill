"""How far apart must two pixels be before their rain residuals are independent?

fyp-6e's checkerboard needs a block size larger than the streak correlation
length. The figure available is 7.18 px, from my own streak-statistics table --
but that is the lag at which autocorrelation falls to 0.5, which is a HALF-LIFE,
not an independence distance. Choosing a block size from it would under-size the
blocks, which is the same class of error as endorsing interleaving on
exchangeability alone.

This measures the full autocorrelation profile of the rain residual on real
Rain100L, in both directions, and reports the lag at which it falls below 0.10
and 0.05. Those are the distances that matter for a fit/score split.

It also reports the EDGE problem: in a checkerboard, pixels adjacent to a block
boundary are within a correlation length of the neighbouring block whatever the
block size. The fraction of a block that sits within the correlation length of
its boundary tells you whether a guard band is needed or whether the interior
dominates.
"""
import glob, os
import numpy as np
from PIL import Image

IN_D = "data/test/derain/rain100L/input"
GT_D = "data/test/derain/rain100L/target"
MAXLAG = 40


def profile(r):
    """Normalised autocorrelation along rows (vertical lag) and columns."""
    r = r - r.mean()
    F = np.fft.fft2(r)
    ac = np.real(np.fft.ifft2(F * np.conj(F)))
    ac /= ac.flat[0] + 1e-12
    return ac[:MAXLAG, 0], ac[0, :MAXLAG]      # vertical lag, horizontal lag


vs, hs = [], []
for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
    g = os.path.join(GT_D, os.path.basename(p))
    if not os.path.exists(g):
        continue
    x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.
    y = np.asarray(Image.open(g).convert("RGB"), np.float64) / 255.
    if x.shape != y.shape:
        continue
    v, h = profile((x - y).mean(axis=2))
    vs.append(v); hs.append(h)
V, H = np.mean(vs, 0), np.mean(hs, 0)

print(f"Rain100L test, n={len(vs)}  -- residual autocorrelation vs lag\n")
print(f"  {'lag':>4}{'vertical':>11}{'horizontal':>13}")
for L in (1, 2, 4, 7, 8, 12, 16, 20, 24, 32):
    if L < MAXLAG:
        print(f"  {L:>4}{V[L]:>11.3f}{H[L]:>13.3f}")


def first_below(a, t):
    idx = np.where(a < t)[0]
    return int(idx[0]) if len(idx) else -1


print()
for t in (0.50, 0.10, 0.05):
    print(f"  first lag with autocorr < {t:.2f}:  vertical {first_below(V, t):>3} px"
          f"   horizontal {first_below(H, t):>3} px")

L = max(first_below(V, 0.05), first_below(H, 0.05))
print(f"\n  INDEPENDENCE DISTANCE (both directions < 0.05): {L} px")
print(f"  the 7.18 px figure is the vertical HALF-LIFE, not this.")
print()
print("  EDGE EFFECT in a checkerboard: fraction of a block within L px of its boundary")
print(f"  {'block':>7}{'interior':>11}{'edge frac':>12}")
for B in (8, 16, 32, 64):
    inner = max(B - 2 * L, 0)
    print(f"  {B:>7}{inner:>9} px{1 - (inner / B) ** 2:>11.0%}"
          + ("   <- blocks smaller than 2L have NO independent interior" if inner == 0 else ""))
