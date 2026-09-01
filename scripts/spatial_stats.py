"""What does add_rain fail to reproduce, given that the marginals are matchable?

Established: streak geometry matches by default; density, energy and kurtosis are
matchable by re-tuning; the teacher/student reversal persists regardless. So the
operative difference is something no per-pixel marginal statistic measures.

fyp-6e's candidate list, and each is measurable on residuals we already hold:
  1. correlation with underlying image content -- real rain interacts with scene
     depth, lighting and reflectance; add_rain composites independently of it
  2. spatial arrangement -- real rain density varies across a scene (depth
     gradients); add_rain draws specks uniformly at random
  3. streak-to-streak coherence -- whether neighbouring streaks agree in
     orientation locally, beyond the global mean

Scenes byte-identical throughout: add_rain applied to Rain100L's own clean
targets, so real and synthetic residuals describe the SAME 50 images.
"""
import sys, zlib
import numpy as np
from PIL import Image
from pathlib import Path

sys.path.insert(0, "/home/minura/FYP/Workspace/Himeth/scripts/distill")
from degradations import add_rain

IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")
N, BLK = 50, 32


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def blocks(x, k=BLK):
    h, w = x.shape[:2]
    h, w = h // k * k, w // k * k
    return x[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def local_orient(g, k=BLK):
    """Per-block dominant streak angle; returns circular spread ACROSS blocks."""
    gy, gx = np.gradient(g)
    h, w = g.shape
    h, w = h // k * k, w // k * k
    angs = []
    for i in range(0, h, k):
        for j in range(0, w, k):
            sy, sx = gy[i:i + k, j:j + k], gx[i:i + k, j:j + k]
            Jxx, Jyy, Jxy = (sx * sx).mean(), (sy * sy).mean(), (sx * sy).mean()
            if Jxx + Jyy < 1e-9:
                continue
            angs.append(0.5 * np.arctan2(2 * Jxy, Jxx - Jyy))
    if not angs:
        return 0.0
    r = np.asarray(angs) * 2
    R = np.hypot(np.cos(r).mean(), np.sin(r).mean())
    return float(np.degrees(np.sqrt(max(-2 * np.log(max(R, 1e-9)), 0))) / 2)


def measure(res, clean):
    r = np.abs(res.mean(axis=2))
    c = clean.mean(axis=2)
    gy, gx = np.gradient(c)
    gm = np.hypot(gx, gy)
    be = blocks(r)
    return dict(
        corr_luma=corr(r, c),                       # rain vs scene brightness
        corr_edge=corr(r, gm),                      # rain vs scene texture
        block_cv=float(be.std() / (be.mean() + 1e-9)),   # spatial heterogeneity
        block_corr_luma=corr(be, blocks(c)),        # coarse-scale content coupling
        local_orient_sd=local_orient(res.mean(axis=2)),  # streak-to-streak agreement
    )


real, synth = [], []
for fn in sorted(IN_D.iterdir())[:N]:
    gt = GT_D / fn.name
    if not gt.exists():
        continue
    clean = np.asarray(Image.open(gt).convert("RGB"), np.float64)
    rr = np.asarray(Image.open(fn).convert("RGB"), np.float64)
    if rr.shape != clean.shape:
        continue
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    sy = np.asarray(add_rain(clean, rng, density=0.070, brightness=255), np.float64)
    real.append(measure(rr - clean, clean))
    synth.append(measure(sy - clean, clean))

print(f"same {len(real)} Rain100L scenes; synthetic uses the RE-TUNED settings")
print("(so density/energy/kurtosis already match -- any separation here is beyond the marginals)\n")
keys = ["corr_luma", "corr_edge", "block_cv", "block_corr_luma", "local_orient_sd"]
print(f"  {'statistic':<18}{'real':>10}{'synthetic':>11}{'effect d':>11}")
rows = []
for k in keys:
    a = np.array([x[k] for x in real]); b = np.array([x[k] for x in synth])
    sd = np.sqrt((a.var() + b.var()) / 2) + 1e-12
    d = (a.mean() - b.mean()) / sd
    rows.append((abs(d), k, a.mean(), b.mean(), d))
    print(f"  {k:<18}{a.mean():>10.3f}{b.mean():>11.3f}{d:>+11.2f}")
print("\n  ranked by separation (|Cohen d|, real minus synthetic):")
for ad, k, am, bm, d in sorted(rows, reverse=True):
    tag = "  <-- candidate" if ad > 0.8 else ""
    print(f"    {k:<18} d={d:+.2f}   real {am:+.3f}  synth {bm:+.3f}{tag}")
