"""What do REAL and SYNTHETIC rain streaks actually differ in?

The gate showed the student SATURATES synthetic rain (teacher-student +0.008 dB)
while trailing by +3.075 on real rain. So the derain deficit is not "rain
removal" -- it is whatever distinguishes real streak statistics from add_rain's
composite. This measures that difference directly, on residuals we already hold.

Residual r = degraded - clean, computed identically for both sources:
  REAL      data/Train/Derain/{input,target}   (Rain100L-200, the training corpus)
  SYNTHETIC add_rain applied to BSD68 clean images

A panel of statistics, each with a standardised effect size, so the answer is
"which properties differ and by how much" rather than a single verdict. S0.1's
structure-tensor machinery (coherence, circular mean/sd) is reproduced here so
its RainTrainL numbers -- coherence 0.910, circular mean 93.4 deg, sd 13.2 --
act as a check that this implementation agrees.
"""
import sys, zlib
import numpy as np
from PIL import Image
from pathlib import Path

sys.path.insert(0, "/home/minura/FYP/Workspace/Himeth/scripts/distill")
from degradations import add_rain

N = 100
REAL_IN = Path("data/Train/Derain/input")
REAL_GT = Path("data/Train/Derain/target")
CLEAN = Path("data/test/denoise/bsd68")


def structure_tensor(g):
    """Coherence and dominant orientation, as S0.1 computes them."""
    gy, gx = np.gradient(g)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    tr, det = Jxx + Jyy, Jxx * Jyy - Jxy ** 2
    disc = max(tr * tr / 4 - det, 0.0) ** 0.5
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    coh = (l1 - l2) / (l1 + l2 + 1e-12)
    ang = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)          # gradient orientation
    streak = np.degrees(ang) + 90.0                      # streak is perpendicular
    return coh, streak % 180.0


def stats(res):
    """res: HxWx3 residual in [0,255] units."""
    g = res.mean(axis=2)
    a = np.abs(g)
    coh, ang = structure_tensor(g)
    nz = a > (0.1 * a.max() + 1e-9)
    # autocorrelation extent along / across the dominant streak direction
    F = np.abs(np.fft.fft2(g - g.mean())) ** 2
    ac = np.real(np.fft.ifft2(F)); ac /= ac.flat[0] + 1e-12
    h, w = ac.shape
    prof_v = ac[:h // 4, 0]                              # vertical lag
    prof_h = ac[0, :w // 4]                              # horizontal lag
    def decay(p):
        idx = np.where(p < 0.5)[0]
        return float(idx[0]) if len(idx) else float(len(p))
    return dict(
        coherence=coh,
        angle=ang,
        energy=float(a.mean()),
        peak=float(a.max()),
        sparsity=float(nz.mean()),
        kurtosis=float(((g - g.mean()) ** 4).mean() / ((g - g.mean()) ** 2).mean() ** 2 + 1e-12),
        chroma=float(np.abs(res - res.mean(axis=2, keepdims=True)).mean()),
        signed_mean=float(g.mean()),
        len_along=decay(prof_v),
        len_across=decay(prof_h),
    )


def circ(deg):
    r = np.radians(np.asarray(deg) * 2)
    C, S = np.cos(r).mean(), np.sin(r).mean()
    R = np.hypot(C, S)
    return (np.degrees(np.arctan2(S, C)) / 2) % 180, np.degrees(np.sqrt(max(-2 * np.log(R), 0))) / 2


def collect(pairs):
    out = []
    for deg, cln in pairs:
        out.append(stats(deg - cln))
    return out


real = []
for fn in sorted(REAL_IN.iterdir())[:N]:
    gt = REAL_GT / fn.name
    if not gt.exists():
        continue
    d = np.asarray(Image.open(fn).convert("RGB"), np.float64)
    c = np.asarray(Image.open(gt).convert("RGB"), np.float64)
    if d.shape == c.shape:
        real.append((d, c))

synth = []
for fn in sorted(CLEAN.iterdir())[:N]:
    c = np.asarray(Image.open(fn).convert("RGB"), np.float64)
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    synth.append((np.asarray(add_rain(c, rng), np.float64), c))

R, S = collect(real), collect(synth)
print(f"real n={len(R)}   synthetic n={len(S)}\n")

ar, sr = circ([x["angle"] for x in R]), circ([x["angle"] for x in S])
print(f"  {'ORIENTATION':<16}{'real':>12}{'synthetic':>12}")
print(f"  {'circular mean':<16}{ar[0]:>11.1f}d{sr[0]:>11.1f}d")
print(f"  {'circular sd':<16}{ar[1]:>11.1f}d{sr[1]:>11.1f}d")
print(f"  (S0.1 measured RainTrainL at mean 93.4d, sd 13.2d -- check)\n")

keys = ["coherence", "energy", "peak", "sparsity", "kurtosis", "chroma",
        "signed_mean", "len_along", "len_across"]
print(f"  {'statistic':<14}{'real':>10}{'synthetic':>11}{'ratio':>9}{'effect d':>10}")
rows = []
for k in keys:
    a = np.array([x[k] for x in R]); b = np.array([x[k] for x in S])
    sd = np.sqrt((a.var() + b.var()) / 2) + 1e-12
    d = (b.mean() - a.mean()) / sd
    rows.append((abs(d), k, a.mean(), b.mean(), d))
    print(f"  {k:<14}{a.mean():>10.3f}{b.mean():>11.3f}{b.mean()/(a.mean()+1e-12):>9.2f}{d:>+10.2f}")

print("\n  largest separations (|Cohen d|):")
for ad, k, am, bm, d in sorted(rows, reverse=True)[:4]:
    print(f"    {k:<14} d={d:+.2f}   real {am:.3f} -> synthetic {bm:.3f}")
