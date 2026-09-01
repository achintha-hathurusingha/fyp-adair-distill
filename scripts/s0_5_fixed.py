"""S0.5 (corrected) - local vs global band gating, matched fit AND score pixels.

FIRST ATTEMPT WAS WRONG. It wrote ground truth into the local arm's fit region and
then scored the whole bottom half, so half the "reconstruction" was the answer.
It returned +3.5 dB, which is what a leak of that size looks like.

CORRECT DESIGN. Every image's bottom half is tiled into blocks. Each block splits
into a FIT strip (its top half) and a SCORE strip (its bottom half).

  fit pixels   = union of all block FIT strips
  score pixels = union of all block SCORE strips   (disjoint from fit)

  GLOBAL : ONE alpha fitted on the union of fit strips
  LOCAL  : one alpha per block, fitted on that block's own fit strip

Both are fitted on exactly the same pixels and scored on exactly the same pixels.
The only difference is granularity, which is the thing being measured. DC pinned
throughout (S0.4e).

PRE-REGISTERED, commit 77ed0a8, before any S0.4f/g result existed:
  >= +0.20 dB  -> S3.5 (LKA-style spatial gating) worth building
  +0.10..+0.20 -> unresolved
  <  +0.10 dB  -> route closes
"""
import numpy as np
from PIL import Image
from pathlib import Path

IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")
N, BLK = 50, 64


def psnr_masked(pred, gt, mask):
    d = (pred - gt)[mask]
    m = float(np.mean(d * d))
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, m):
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * k[..., None], axes=(0, 1))) for k in m]


def solve(A, c, B):
    return np.linalg.solve(A + 1e-6 * np.eye(B), c)


for B in (4, 8, 16):
    g_s, l_s, base = [], [], []
    for fn in sorted(IN_D.iterdir())[:N]:
        gt = GT_D / fn.name
        if not gt.exists():
            continue
        x = np.asarray(Image.open(fn).convert("RGB"), np.float64) / 255.
        y = np.asarray(Image.open(gt).convert("RGB"), np.float64) / 255.
        if x.shape != y.shape:
            continue
        mu = x.mean(axis=(0, 1), keepdims=True)
        xb = bands(x - mu, radial_masks(*x.shape[:2], B))
        tgt = y - mu
        H, W = x.shape[:2]

        fit_m = np.zeros((H, W), bool)
        sco_m = np.zeros((H, W), bool)
        regions = []
        for i in range(H // 2, H, BLK):
            bh = min(BLK, H - i)
            if bh < 16:
                continue
            ht = bh // 2
            for j in range(0, W, BLK):
                bw = min(BLK, W - j)
                if bw < 16:
                    continue
                fit_m[i:i + ht, j:j + bw] = True
                sco_m[i + ht:i + bh, j:j + bw] = True
                regions.append((i, ht, bh, j, bw))
        if not regions:
            continue

        Ffit = np.stack([b[fit_m].ravel() for b in xb], 1)
        Fsco = np.stack([b[sco_m].ravel() for b in xb], 1)
        yfit = tgt[fit_m].ravel()
        ysco = tgt[sco_m].ravel()

        # GLOBAL: one alpha on the union of fit strips
        a_g = solve(Ffit.T @ Ffit, Ffit.T @ yfit, B)
        pred_g = Fsco @ a_g

        # LOCAL: one alpha per block, each on its own fit strip
        pred_l = np.zeros_like(ysco)
        off = 0
        for (i, ht, bh, j, bw) in regions:
            Ff = np.stack([b[i:i + ht, j:j + bw].ravel() for b in xb], 1)
            Fs = np.stack([b[i + ht:i + bh, j:j + bw].ravel() for b in xb], 1)
            yf = tgt[i:i + ht, j:j + bw].ravel()
            a_l = solve(Ff.T @ Ff, Ff.T @ yf, B)
            n = Fs.shape[0]
            pred_l[off:off + n] = Fs @ a_l
            off += n
        assert off == pred_l.size, f"{off} != {pred_l.size}"

        g_s.append(psnr_masked(np.clip(pred_g + mu.ravel()[0], 0, 1), ysco + mu.ravel()[0],
                               np.ones_like(ysco, bool)))
        l_s.append(psnr_masked(np.clip(pred_l + mu.ravel()[0], 0, 1), ysco + mu.ravel()[0],
                               np.ones_like(ysco, bool)))
        base.append(psnr_masked(x[sco_m].ravel(), y[sco_m].ravel(),
                                np.ones_like(ysco, bool)))

    g, l = np.mean(g_s), np.mean(l_s)
    print(f"B={B:<3} n={len(g_s):<3} input {np.mean(base):6.3f}  "
          f"global {g:6.3f}  local {l:6.3f}   LOCAL-minus-GLOBAL {l - g:+.3f}")

print("\nPRE-REGISTERED (77ed0a8): >= +0.20 build S3.5 | +0.10..+0.20 unresolved | "
      "< +0.10 route closes")
