"""The last unchecked collapse: adaptive -> static, on S0.4b's own machinery.

fyp-6e identified this as the one collapse still unrun in their work, and said it
would catch an alpha-indexing bug nothing else would. Forcing every image to share
one alpha must reproduce the static arm EXACTLY, not approximately.

Reading s0_4b_holdout.py to write the check surfaced a second thing worth
measuring. The static alpha is accumulated from Fbot/ybot -- the BOTTOM halves,
which are the SCORING region:

    A_tot += Fbot.T @ Fbot ;  c_tot += Fbot.T @ ybot

while the holdout alpha is fitted on Ftop/ytop. So the contrast reported as
"adaptive minus static" is:

    adaptive : per-image, fitted OUT of sample (top), scored on bottom
    static   : pooled,    fitted IN  sample (bottom), scored on bottom

The static baseline is fitted on the pixels it is scored on. With B parameters
pooled over ~100 images that advantage should be negligible, but "should be" is
what this exercise exists to stop trusting. Both are measured below.
"""
import glob, os
import numpy as np
from PIL import Image

RAIN_IN = "data/Train/Derain/input"
RAIN_GT = "data/Train/Derain/target"


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def radial_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); r /= r.max()
    e = np.linspace(0.0, 1.0, B + 1); e[-1] += 1e-9
    return [((r >= e[i]) & (r < e[i + 1])) for i in range(B)]


def bands(x, m):
    X = np.fft.fft2(x, axes=(0, 1))
    return [np.real(np.fft.ifft2(X * k[..., None], axes=(0, 1))) for k in m]


I = lambda B: 1e-9 * np.eye(B)

for B in (4, 24):
    rows = []
    Ab = np.zeros((B, B)); cb = np.zeros(B)      # pooled on BOTTOM (as s0_4b does)
    At = np.zeros((B, B)); ct = np.zeros(B)      # pooled on TOP  (the fair static)
    for p in sorted(glob.glob(os.path.join(RAIN_IN, "*")))[:100]:
        gt = os.path.join(RAIN_GT, os.path.basename(p))
        if not os.path.exists(gt):
            continue
        x, y = load(p), load(gt)
        if x.shape != y.shape:
            continue
        half = x.shape[0] // 2
        xb = bands(x, radial_masks(*x.shape[:2], B))
        Ftop = np.stack([b[:half].ravel() for b in xb], 1)
        Fbot = np.stack([b[half:].ravel() for b in xb], 1)
        ytop, ybot = y[:half].ravel(), y[half:].ravel()
        Ab += Fbot.T @ Fbot; cb += Fbot.T @ ybot
        At += Ftop.T @ Ftop; ct += Ftop.T @ ytop
        rows.append((x, y, half, Ftop, Fbot, ytop, ybot))

    a_static_bot = np.linalg.solve(Ab + I(B), cb)    # s0_4b's static
    a_static_top = np.linalg.solve(At + I(B), ct)    # static fitted like the holdout

    hold = st_bot = st_top = collapse = 0.0
    for x, y, half, Ftop, Fbot, ytop, ybot in rows:
        shp = y[half:].shape; gt_b = y[half:]
        a_ho = np.linalg.solve(Ftop.T @ Ftop + I(B), Ftop.T @ ytop)
        hold += psnr(np.clip((Fbot @ a_ho).reshape(shp), 0, 1), gt_b)
        st_bot += psnr(np.clip((Fbot @ a_static_bot).reshape(shp), 0, 1), gt_b)
        st_top += psnr(np.clip((Fbot @ a_static_top).reshape(shp), 0, 1), gt_b)
        # THE COLLAPSE: force the adaptive arm to use the pooled alpha
        collapse += psnr(np.clip((Fbot @ a_static_top).reshape(shp), 0, 1), gt_b)
    n = len(rows)
    hold, st_bot, st_top, collapse = hold / n, st_bot / n, st_top / n, collapse / n

    print(f"B={B:<3} n={n}")
    print(f"   COLLAPSE  adaptive-with-pooled-alpha {collapse:.6f}  vs static-top "
          f"{st_top:.6f}   diff {collapse - st_top:+.2e}  "
          f"{'OK' if abs(collapse - st_top) < 1e-9 else 'BROKEN'}")
    print(f"   static fitted on BOTTOM (s0_4b, in-sample) {st_bot:.4f}")
    print(f"   static fitted on TOP    (matched to holdout) {st_top:.4f}"
          f"   in-sample advantage {st_bot - st_top:+.4f}")
    print(f"   adaptive holdout {hold:.4f}")
    print(f"   adaptive - static, as s0_4b reports it  {hold - st_bot:+.4f}")
    print(f"   adaptive - static, both fitted on top   {hold - st_top:+.4f}")
    print()
