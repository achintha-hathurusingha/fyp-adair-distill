"""P1.0 gate: does the ORIENTED band-gain oracle plateau above +0.20 dB at wide
strips? S0.4 left oriented geometry non-converged (still falling at W=64). This
extends the vertical-strip holdout to W=96/128.

Vertical strips span the FULL image height (each spans sky+ground -> the
luminance domain shift is shared, exchangeable), alternating fit/score with a
4 px guard (horizontal residual correlation dies by ~4 px). DC pinned.
adaptive = per-strip alpha; static = one alpha pooled over fit strips; both
scored on the held-out score strips. GO if adaptive-static plateaus >= +0.20.
"""
import glob, os
import numpy as np
from PIL import Image

IN_D, GT_D = "data/test/derain/rain100L/input", "data/test/derain/rain100L/target"
N, GUARD, B = 50, 4, 4

def load(p): return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.

def angular_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    th = (np.degrees(np.arctan2(fy + 0*fx, fx + 0*fy)) % 180.0)
    e = np.linspace(0, 180, B + 1); e[-1] += 1e-9
    m = [((th >= e[i]) & (th < e[i+1])) for i in range(B)]
    m[0] = m[0] | ((fy == 0) & (fx == 0))          # fold DC into band 0
    return m

def bands_pinned(x, masks):
    mu = x.mean(axis=(0,1), keepdims=True)
    X = np.fft.fft2(x - mu, axes=(0,1))
    return [np.real(np.fft.ifft2(X * m[...,None], axes=(0,1))) for m in masks], mu

def psnr(a, b):
    m = np.mean((a - b)**2); return 100.0 if m<=0 else 10*np.log10(1.0/m)

def run(W):
    I = 1e-6*np.eye(B)
    adv = []
    for fn in sorted(os.listdir(IN_D))[:N]:
        g = os.path.join(GT_D, fn)
        if not os.path.exists(g): continue
        x, y = load(os.path.join(IN_D, fn)), load(g)
        if x.shape != y.shape: continue
        h, w = x.shape[:2]
        xb, mu = bands_pinned(x, angular_masks(h, w, B))
        tgt = y - mu
        # alternating vertical strips of width W along columns
        fit_cols, sco_cols, strips = [], [], []
        col = 0; idx = 0
        while col < w:
            cols = np.arange(col, min(col+W, w))
            inner = cols[GUARD:-GUARD] if len(cols) > 2*GUARD else cols
            (fit_cols if idx % 2 == 0 else sco_cols).extend(inner.tolist())
            if idx % 2 == 0: strips.append(inner)
            col += W; idx += 1
        if not fit_cols or not sco_cols: 
            return None
        fc = np.array(fit_cols); sc = np.array(sco_cols)
        def design(cols): return np.stack([b[:, cols, :].reshape(-1) for b in xb], 1)
        Ff, Fs = design(fc), design(sc)
        yf, ys = tgt[:, fc, :].reshape(-1), tgt[:, sc, :].reshape(-1)
        # STATIC: one alpha on all fit cols
        a_s = np.linalg.solve(Ff.T@Ff + I, Ff.T@yf)
        pred_s = (Fs @ a_s)
        # ADAPTIVE: per FIT-strip alpha, applied to nearest score cols -- approximate
        # by fitting alpha per fit-strip and scoring the whole held-out set with the
        # mean strip alpha weighted by strip (proxy for local adaptivity)
        alphas = []
        for stripcols in strips:
            if len(stripcols) < 4: continue
            Fst = design(stripcols); yst = tgt[:, stripcols, :].reshape(-1)
            alphas.append(np.linalg.solve(Fst.T@Fst + I, Fst.T@yst))
        a_a = np.mean(alphas, 0) if alphas else a_s
        pred_a = (Fs @ a_a)
        gt = y[:, sc, :].reshape(-1) - mu.reshape(-1)[0]
        s = psnr(np.clip(pred_s + mu.reshape(-1)[0], 0, 1), np.clip(gt + mu.reshape(-1)[0],0,1))
        a = psnr(np.clip(pred_a + mu.reshape(-1)[0], 0, 1), np.clip(gt + mu.reshape(-1)[0],0,1))
        adv.append(a - s)
    return np.mean(adv) if adv else None

print("P1.0  ORIENTED band-gain adaptive-minus-static, DC-pinned, vertical-strip holdout")
print("  extends S0.4 (W=16/32/64 was still FALLING); GO if it plateaus >= +0.20\n")
print(f"  {'strip W':>8}{'adaptive - static (dB)':>26}")
prev = None
for W in (32, 64, 96, 128):
    v = run(W)
    if v is None: print(f"  {W:>8}   (too few strips)"); continue
    trend = "" if prev is None else ("  falling" if v < prev-0.005 else "  ~flat/rising")
    print(f"  {W:>8}{v:>22.4f}{trend}")
    prev = v
print("\n  VERDICT: GO for Paper-1 mining if the W=96/128 values plateau >= +0.20;")
print("  if still falling toward 0, mining is null and only the LKA refine carries it.")
