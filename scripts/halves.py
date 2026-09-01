"""Are top and bottom halves of Rain100L exchangeable?

fyp-6e inferred a domain shift from its CONSEQUENCE: a single pooled alpha over
100 images loses 0.305 dB transferring from top halves to bottom halves, which
should not happen with 24 parameters and that much data. This tests the
hypothesis DIRECTLY, on the statistics rather than the transfer.

  strong separation  -> the shift is real, interleaved splitting is the right fix
  no separation      -> the 0.305 needs another explanation and interleaving may
                        not remove it

Interleaved rows are included as the control: even and odd rows should be
statistically exchangeable, so any statistic that separates top/bottom but NOT
even/odd is evidence the shift is spatial rather than an artefact of the measure.
"""
import glob, os
import numpy as np
from PIL import Image

IN_D = "data/test/derain/rain100L/input"
GT_D = "data/test/derain/rain100L/target"


def st_coh(g):
    gy, gx = np.gradient(g)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    tr, det = Jxx + Jyy, Jxx * Jyy - Jxy ** 2
    d = max(tr * tr / 4 - det, 0.0) ** 0.5
    return float(((tr / 2 + d) - (tr / 2 - d)) / (tr + 1e-12))


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def stats(x, y):
    """x degraded, y clean, both HxWx3 in [0,1]."""
    r = np.abs((x - y).mean(axis=2))
    c = y.mean(axis=2)
    a = r
    return dict(luminance=float(c.mean()),
                rain_energy=float(r.mean()),
                sparsity=float((a > 0.1 * a.max() + 1e-9).mean()),
                coherence=st_coh((x - y).mean(axis=2)),
                corr_rain_luma=corr(r, c),
                contrast=float(c.std()))


KEYS = ["luminance", "rain_energy", "sparsity", "coherence", "corr_rain_luma", "contrast"]
tb = {k: ([], []) for k in KEYS}       # (top, bottom)
eo = {k: ([], []) for k in KEYS}       # (even rows, odd rows)

for p in sorted(glob.glob(os.path.join(IN_D, "*"))):
    g = os.path.join(GT_D, os.path.basename(p))
    if not os.path.exists(g):
        continue
    x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.
    y = np.asarray(Image.open(g).convert("RGB"), np.float64) / 255.
    if x.shape != y.shape:
        continue
    h = x.shape[0]; half = h // 2
    for k, v in stats(x[:half], y[:half]).items():
        tb[k][0].append(v)
    for k, v in stats(x[half:], y[half:]).items():
        tb[k][1].append(v)
    for k, v in stats(x[0::2], y[0::2]).items():
        eo[k][0].append(v)
    for k, v in stats(x[1::2], y[1::2]).items():
        eo[k][1].append(v)

n = len(tb["luminance"][0])
print(f"Rain100L test, n={n}\n")
print(f"  {'statistic':<16}{'TOP':>9}{'BOTTOM':>9}{'d':>8}   |"
      f"{'EVEN':>9}{'ODD':>9}{'d':>8}")
print("  " + "-" * 74)
for k in KEYS:
    a, b = np.array(tb[k][0]), np.array(tb[k][1])
    c, d_ = np.array(eo[k][0]), np.array(eo[k][1])
    s1 = np.sqrt((a.var() + b.var()) / 2) + 1e-12
    s2 = np.sqrt((c.var() + d_.var()) / 2) + 1e-12
    print(f"  {k:<16}{a.mean():>9.4f}{b.mean():>9.4f}{(b.mean()-a.mean())/s1:>+8.2f}   |"
          f"{c.mean():>9.4f}{d_.mean():>9.4f}{(d_.mean()-c.mean())/s2:>+8.2f}")

print("\n  |d| > 0.8 is a large effect. The EVEN/ODD column is the control:")
print("  it should be ~0 for every statistic if the split is exchangeable.")
