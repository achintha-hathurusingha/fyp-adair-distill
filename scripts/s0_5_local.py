"""S0.5 - local (per-block) band gating vs global (per-image). CPU only.

The last live item of the attention route. S0.4f/g killed PER-IMAGE band gating
on both radial and oriented geometry: with DC pinned the adaptive advantage was
-0.046 and -0.001. But per-image gating pools globally, so it decides WHICH
frequencies matter for a whole image and cannot express WHERE. That is the axis
LKA occupies, and it is untested.

  global  alpha_b(x)      one gain vector per image   <- killed by S0.4f/g
  local   alpha_b(x, i,j) one gain vector per block   <- this
  LKA     y = x * f(x)    per-pixel spatial gate      <- gated on this

Design is S0.4b's with one change, as specified in plan.md A4: fit alpha per
spatial BLOCK rather than per image. Holdout is mandatory and is done the same
way at both scales -- fit on the top half of the region, score on its bottom half
-- because S0.4b measured the surviving fraction falling 55% -> 47% as free
parameters rose, and per-block gating multiplies the parameter count by the block
count.

DC is PINNED throughout (S0.4e: the mean degree of freedom was worth +0.371 dB
and is free to any network with 1x1 convs).

PRE-REGISTERED in commit 77ed0a8, BEFORE any of the S0.4f/g results existed:
  >= +0.20 dB  real per-image local signal -> S3.5 (LKA-style) worth building
  +0.10..+0.20 unresolved
  <  +0.10 dB  route closes; global gating suffices and LKA adds ops for nothing
"""
import numpy as np
from PIL import Image
from pathlib import Path

IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")
N, BLK = 50, 64


def psnr(a, b):
    m = np.mean((a - b) ** 2)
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


def solve(F, y):
    A = F.T @ F
    return np.linalg.solve(A + 1e-6 * np.eye(A.shape[0]), F.T @ y)


for B in (4, 8, 16):
    gh, lh, st, base = [], [], [], []
    for fn in sorted(IN_D.iterdir())[:N]:
        gt = GT_D / fn.name
        if not gt.exists():
            continue
        x = np.asarray(Image.open(fn).convert("RGB"), np.float64) / 255.
        y = np.asarray(Image.open(gt).convert("RGB"), np.float64) / 255.
        if x.shape != y.shape:
            continue
        mu = x.mean(axis=(0, 1), keepdims=True)          # DC pinned, per channel
        xb = bands(x - mu, radial_masks(*x.shape[:2], B))
        tgt = (y - mu)
        h = x.shape[0]; half = h // 2

        # --- GLOBAL: one alpha per image, fit top half, score bottom ----------
        Ft = np.stack([b[:half].ravel() for b in xb], 1)
        Fb = np.stack([b[half:].ravel() for b in xb], 1)
        a_g = solve(Ft, tgt[:half].ravel())
        rec_g = (Fb @ a_g).reshape(tgt[half:].shape) + mu

        # --- STATIC: one alpha across ALL images (fit on their top halves) ----
        st.append((Ft, tgt[:half].ravel(), Fb, tgt[half:].shape, mu, y[half:]))

        # --- LOCAL: one alpha per BLOCK, fit block-top, score block-bottom ----
        rec_l = np.zeros_like(tgt[half:])
        H, W = tgt[half:].shape[:2]
        for i in range(0, H, BLK):
            for j in range(0, W, BLK):
                gi, gj = half + i, j
                bh = min(BLK, H - i); bw = min(BLK, W - j)
                if bh < 8:
                    rec_l[i:i + bh, j:j + bw] = tgt[gi:gi + bh, gj:gj + bw]
                    continue
                ht = bh // 2
                Ftl = np.stack([b[gi:gi + ht, gj:gj + bw].ravel() for b in xb], 1)
                Fbl = np.stack([b[gi + ht:gi + bh, gj:gj + bw].ravel() for b in xb], 1)
                a_l = solve(Ftl, tgt[gi:gi + ht, gj:gj + bw].ravel())
                rec_l[i:i + ht, j:j + bw] = tgt[gi:gi + ht, gj:gj + bw]      # fit region
                rec_l[i + ht:i + bh, j:j + bw] = (Fbl @ a_l).reshape(bh - ht, bw, 3)
        gh.append(psnr(np.clip(rec_g, 0, 1), y[half:]))
        lh.append(psnr(np.clip(rec_l + mu, 0, 1), y[half:]))
        base.append(psnr(x[half:], y[half:]))

    A = sum(F.T @ F for F, _, _, _, _, _ in st)
    c = sum(F.T @ t for F, t, _, _, _, _ in st)
    a_s = np.linalg.solve(A + 1e-6 * np.eye(B), c)
    sc = [psnr(np.clip((Fb @ a_s).reshape(shp) + mu, 0, 1), gty)
          for _, _, Fb, shp, mu, gty in st]

    g, l, s = np.mean(gh), np.mean(lh), np.mean(sc)
    print(f"B={B:<3} input {np.mean(base):6.3f}  static {s:6.3f}  "
          f"global-holdout {g:6.3f}  local-holdout {l:6.3f}   "
          f"LOCAL-minus-GLOBAL {l - g:+.3f}")

print("\nPRE-REGISTERED (commit 77ed0a8): >= +0.20 build S3.5 | "
      "+0.10..+0.20 unresolved | < +0.10 route closes")
