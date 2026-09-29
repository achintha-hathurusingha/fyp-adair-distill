"""Stage 0 (new-teacher): where in frequency does each DEGRADATION live?

Model-free, CPU-only (no torch, no GPU) -- safe to run beside training jobs.

Measures the radial-band decomposition of the DEGRADATION RESIDUAL (degraded - clean),
per task, using the SAME 6 equal-width Nyquist-normalised radial bins and the SAME
Parseval-exact convention as scripts/error_spectrum.py -- but on the physically meaningful
quantity for a standalone restorer, not the student-minus-teacher gap.

This is the quantity comparable to DFC-IR's per-degradation frequency claim (rain=mid?).
Per-image band shares are averaged (each image normalised to sum 1), so it is invariant to
image size and to a few bright outliers.
"""
import glob, os, sys
import numpy as np
from PIL import Image

os.chdir("/home/minura/fyp-adair-distill")
NB = 6
RNG = np.random.default_rng(0)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0  # HWC


def radial_idx(H, W, nb=NB):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2) / 0.7071          # Nyquist-diagonal normalised, like error_spectrum.py
    return np.clip((np.clip(r, 0, 0.999) * nb).astype(int), 0, nb - 1)


def band_energy(resid):
    """Per-band power of the grayscale residual. sum(out) == MSE(gray residual) (Parseval)."""
    e = resid.mean(2)                                 # HWC -> HW (channel mean, matches e.mean(1))
    H, W = e.shape
    E = np.fft.fft2(e)
    p = (E.real ** 2 + E.imag ** 2) / (H * W)         # Parseval normaliser
    idx = radial_idx(H, W)
    out = np.zeros(NB)
    for b in range(NB):
        out[b] = p[idx == b].sum() / (H * W)
    return out


def target_for(inp, tdir):
    base = os.path.basename(inp)
    cand = os.path.join(tdir, base)
    if os.path.exists(cand):
        return cand
    pre = base.split("_")[0]
    g = glob.glob(os.path.join(tdir, pre + "*"))
    return g[0] if g else None


def run(name, indir, tdir, sigma, limit=200):
    files = sorted(glob.glob(os.path.join(indir, "*")))[:limit]
    acc_share = np.zeros(NB)
    acc_abs = np.zeros(NB)
    n = 0
    for f in files:
        if os.path.isdir(f):
            continue
        clean_p = f if tdir is None else target_for(f, tdir)
        if clean_p is None or not os.path.exists(clean_p):
            continue
        clean = load(clean_p)
        if sigma is not None:
            deg = np.clip(clean + sigma * RNG.standard_normal(clean.shape).astype(np.float32), 0, 1)
        else:
            deg = load(f)
            if deg.shape != clean.shape:
                h = min(deg.shape[0], clean.shape[0]); w = min(deg.shape[1], clean.shape[1])
                deg, clean = deg[:h, :w], clean[:h, :w]
        be = band_energy(deg - clean)
        tot = be.sum()
        if tot <= 1e-12:
            continue
        acc_share += be / tot
        acc_abs += be
        n += 1
    if not n:
        print("  %-12s NO PAIRS (in=%s)" % (name, indir)); return
    share = 100 * acc_share / n
    mse = acc_abs.sum() / n
    psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
    print("  %-12s n=%-4d  bands b0..b5 (low->high):  %s   | resid PSNR %.2f dB"
          % (name, n, "  ".join("%5.1f%%" % v for v in share), psnr))
    print("  %-12s          low-two (b0+b1) = %.1f%%   high-two (b4+b5) = %.1f%%"
          % ("", share[0] + share[1], share[4] + share[5]))
    return share


print("Stage 0 -- degradation-residual radial-band spectrum (model-free, CPU)")
print("bands: b0 = lowest frequency ... b5 = highest (radial, Nyquist-normalised)\n")
run("derain",       "data/test/derain/demo/input",      "data/test/derain/demo/target",      None)
run("dehaze",       "data/test/dehaze/sots_clean/input", "data/test/dehaze/sots_clean/target", None)
run("denoise_s15",  "data/test/denoise/bsd68",           None, 15 / 255)
run("denoise_s25",  "data/test/denoise/bsd68",           None, 25 / 255)
run("denoise_s50",  "data/test/denoise/bsd68",           None, 50 / 255)
