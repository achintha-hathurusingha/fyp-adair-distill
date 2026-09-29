"""Stage 0c: reconcile DFC-IR (rain=mid) with our absolute-energy result (rain=low).

DFC-IR (arXiv 2605.17506, Eq.4-5) defines the per-band degradation response as a RATIO:
    R_b = (residual energy in band b) / (degraded energy in band b),  then normalise over b.
We earlier measured the ABSOLUTE residual-energy share: |r|^2_b / sum_b |r|^2_b.

These are different quantities. Natural images are ~1/f (low-band heavy), so the degraded
denominator is large at low freq -> the RATIO is suppressed there and can peak mid, while the
ABSOLUTE residual energy is low-band. This script computes BOTH on clean sets to show the two
curves and where each peaks.

Key point for the paper (Parseval): PSNR = MSE = integral of the ABSOLUTE error spectrum, so
recoverable dB follows the absolute curve, NOT the ratio. A ratio-guided method (DFC) can
weight mid bands that hold little recoverable dB.

Model-free, CPU-only.
"""
import glob, os
import numpy as np
from PIL import Image

os.chdir("/home/minura/fyp-adair-distill")
B = 12
RNG = np.random.default_rng(0)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def radial_idx(H, W, nb=B):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r = r / r.max()
    return np.clip((r * nb).astype(int), 0, nb - 1)


def band_energy(img):
    e = img.mean(2)
    H, W = e.shape
    p = np.abs(np.fft.fft2(e)) ** 2
    idx = radial_idx(H, W)
    return np.array([p[idx == b].sum() for b in range(B)])


def run(name, indir, tdir, sigma, limit):
    files = sorted(glob.glob(os.path.join(indir, "*")))[:limit]
    abs_share = np.zeros(B)
    dfc_ratio = np.zeros(B)
    n = 0
    for f in files:
        if os.path.isdir(f):
            continue
        cp = f if tdir is None else (
            os.path.join(tdir, os.path.basename(f)) if os.path.exists(os.path.join(tdir, os.path.basename(f)))
            else (glob.glob(os.path.join(tdir, os.path.basename(f).split("_")[0] + "*")) or [None])[0])
        if cp is None or not os.path.exists(cp):
            continue
        clean = load(cp)
        if sigma is not None:
            deg = np.clip(clean + sigma * RNG.standard_normal(clean.shape).astype(np.float32), 0, 1)
        else:
            deg = load(f)
            if deg.shape != clean.shape:
                h = min(deg.shape[0], clean.shape[0]); w = min(deg.shape[1], clean.shape[1])
                deg, clean = deg[:h, :w], clean[:h, :w]
        Er = band_energy(deg - clean)
        Ey = band_energy(deg)
        if Er.sum() <= 1e-12:
            continue
        abs_share += Er / Er.sum()
        ratio = Er / np.clip(Ey, 1e-12, None)
        dfc_ratio += ratio / ratio.sum()
        n += 1
    if not n:
        print("  %-12s NO PAIRS" % name); return
    a = 100 * abs_share / n
    d = 100 * dfc_ratio / n
    lo, mid, hi = slice(0, B // 3), slice(B // 3, 2 * B // 3), slice(2 * B // 3, B)
    print("  %s  (n=%d)" % (name, n))
    print("    ABSOLUTE  |r|^2 share : peak=b%d   low/mid/high = %.0f/%.0f/%.0f%%   %s"
          % (int(a.argmax()), a[lo].sum(), a[mid].sum(), a[hi].sum(),
             " ".join("%2.0f" % v for v in a)))
    print("    DFC RATIO |r|^2/|y|^2 : peak=b%d   low/mid/high = %.0f/%.0f/%.0f%%   %s"
          % (int(d.argmax()), d[lo].sum(), d[mid].sum(), d[hi].sum(),
             " ".join("%2.0f" % v for v in d)))
    print()


print("Stage 0c -- ABSOLUTE energy share vs DFC RATIO, clean sets, B=%d radial bins" % B)
print("bands b0(low) .. b%d(high); values are %% of the (normalised) curve\n" % (B - 1))
run("derain (clean Rain100L)", "data/test/derain/rain100L/input", "data/test/derain/rain100L/target", None, 100)
run("dehaze (SOTS-clean)",     "data/test/dehaze/sots_clean/input", "data/test/dehaze/sots_clean/target", None, 100)
run("denoise (BSD68 s25)",     "data/test/denoise/bsd68", None, 25 / 255, 68)
print("Reading: DFC's rain=mid is the RATIO curve; absolute recoverable dB (Parseval) follows")
print("the ABSOLUTE curve. If rain peaks low in ABS but mid in RATIO, both papers are right.")
