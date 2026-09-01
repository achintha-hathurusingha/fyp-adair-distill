"""S0.5 (v3) - local vs global band gating. Two bugs fixed, with a self-check.

v1 wrote ground truth into the local arm's fit region and scored it   -> +3.5 dB
v2 filled predictions block-by-block but scored via a boolean mask,
   which indexes row-major across the whole image, so prediction and
   target were in different orders                                    -> -11.5 dB

v3 assembles every prediction into a full-size image array and then indexes it
with the SAME mask as the target, so ordering cannot diverge. Includes a
self-check: with BLK large enough that the scored area is one block, LOCAL and
GLOBAL fit the same pixels with the same model and MUST agree to ~0.

Design unchanged: each image's bottom half is tiled; each block splits into a FIT
strip (top half) and a SCORE strip (bottom half). Both arms fit on the union of
FIT strips and score on the union of SCORE strips; only granularity differs.
GLOBAL uses one alpha for the whole union, LOCAL one per block. DC pinned.

PRE-REGISTERED, commit 77ed0a8:
  >= +0.20 dB  -> S3.5 (LKA-style spatial gating) worth building
  +0.10..+0.20 -> unresolved
  <  +0.10 dB  -> route closes
"""
import numpy as np
from PIL import Image
from pathlib import Path

IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")
N = 50


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, m):
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * k[..., None], axes=(0, 1))) for k in m]


def fit(bandstack, tgt, mask, B):
    F = np.stack([b[mask] for b in bandstack], 1)     # (npix*3? no: npix,3)->flatten
    F = F.reshape(-1, B) if F.ndim == 2 else F.reshape(F.shape[0] * F.shape[2], B)
    return F


def run(BLK):
    out = {}
    for B in (4, 8, 16):
        gl, lo, base = [], [], []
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

            def design(mask_or_slice):
                return np.stack([b[mask_or_slice].reshape(-1) for b in xb], 1)

            def solve(F, t):
                A = F.T @ F
                return np.linalg.solve(A + 1e-6 * np.eye(B), F.T @ t)

            # GLOBAL: one alpha on the union of fit strips
            a_g = solve(design(fit_m), tgt[fit_m].reshape(-1))
            pred_g = np.zeros_like(tgt)
            pred_g[sco_m] = (design(sco_m) @ a_g).reshape(-1, 3)

            # LOCAL: one alpha per block, assembled into the SAME array shape
            pred_l = np.zeros_like(tgt)
            for (i, ht, bh, j, bw) in regions:
                fs = (slice(i, i + ht), slice(j, j + bw))
                ss = (slice(i + ht, i + bh), slice(j, j + bw))
                a_l = solve(design(fs), tgt[fs].reshape(-1))
                pred_l[ss] = (design(ss) @ a_l).reshape(bh - ht, bw, 3)

            gtv = y[sco_m]
            for pred, acc in ((pred_g, gl), (pred_l, lo)):
                p = np.clip(pred + mu, 0, 1)[sco_m]
                m = float(np.mean((p - gtv) ** 2))
                acc.append(100.0 if m <= 0 else 10 * np.log10(1.0 / m))
            m = float(np.mean((x[sco_m] - gtv) ** 2))
            base.append(10 * np.log10(1.0 / m))
        out[B] = (np.mean(base), np.mean(gl), np.mean(lo))
    return out


print("SELF-CHECK: BLK=512 -> the scored area is one block, so LOCAL and GLOBAL")
print("fit identical pixels with the identical model and must agree to ~0.\n")
chk = run(512)
for B, (b, g, l) in chk.items():
    print(f"  B={B:<3} global {g:7.3f}  local {l:7.3f}   diff {l - g:+.4f}"
          f"   {'OK' if abs(l - g) < 0.01 else 'ORDERING STILL BROKEN'}")

print("\nS0.5 RESULT, BLK=64:\n")
res = run(64)
for B, (b, g, l) in res.items():
    print(f"  B={B:<3} input {b:6.3f}  global {g:6.3f}  local {l:6.3f}   "
          f"LOCAL-minus-GLOBAL {l - g:+.3f}")
d = max(res[B][2] - res[B][1] for B in res)
print(f"\n  best local-minus-global: {d:+.3f} dB")
print("  PRE-REGISTERED (77ed0a8): >= +0.20 build S3.5 | +0.10..+0.20 unresolved | < +0.10 close")
print(f"  VERDICT: {'BUILD S3.5' if d >= 0.20 else 'UNRESOLVED' if d >= 0.10 else 'ROUTE CLOSES'}")
