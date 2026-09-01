"""Does the S0.4f/g route closure survive a fairly-fitted static baseline?

The adaptive->static collapse passes exactly, so the alpha machinery is sound.
But writing it surfaced a design asymmetry in s0_4b, inherited by s0_4f/g:

    static   pooled alpha fitted on Fbot/ybot -- the SCORING region (in-sample)
    adaptive per-image alpha fitted on Ftop/ytop -- the fitting region

So the static baseline is fitted on the pixels it is scored on. Measured at
DC-free on RainTrainL that is worth +0.075 (B=4) to +0.139 (B=24), and it
INFLATES static, which UNDERSTATES the adaptive advantage.

S0.4f/g closed the route on DC-pinned adaptive-minus-static of -0.046 (radial)
and -0.001 (oriented). If the same asymmetry is present there, the corrected
figures are higher and the closure has to be re-examined.

The asymmetry must NOT be assumed to transfer -- different DC handling, different
corpus. It is measured here directly, under DC pinning, with both arms fitted on
the top half and scored on the bottom.

PRE-REGISTERED BAR, unchanged from commit 77ed0a8:
  >= +0.20 build | +0.10..+0.20 unresolved | < +0.10 closed
"""
import glob, os
import numpy as np
from PIL import Image

IN_D = "data/test/derain/rain100L/input"
GT_D = "data/test/derain/rain100L/target"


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


def angular_masks(h, w, B):
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    th = (np.degrees(np.arctan2(fy + 0.0 * fx, fx + 0.0 * fy)) % 180.0)
    e = np.linspace(0.0, 180.0, B + 1); e[-1] += 1e-9
    m = [((th >= e[i]) & (th < e[i + 1])) for i in range(B)]
    m[0] = m[0] | ((fy == 0) & (fx == 0))
    return m


print(f"{'geom':<10}{'B':>3}{'static(bot)':>13}{'static(top)':>13}"
      f"{'adaptive':>11}{'as reported':>13}{'MATCHED':>10}")
for name, fn in (("radial", radial_masks), ("oriented", angular_masks)):
    for B in (4, 24):
        rows = []
        Ab = np.zeros((B, B)); cb = np.zeros(B)
        At = np.zeros((B, B)); ct = np.zeros(B)
        for p in sorted(glob.glob(os.path.join(IN_D, "*")))[:100]:
            g = os.path.join(GT_D, os.path.basename(p))
            if not os.path.exists(g):
                continue
            x, y = load(p), load(g)
            if x.shape != y.shape:
                continue
            half = x.shape[0] // 2
            mu = x.mean(axis=(0, 1), keepdims=True)          # DC PINNED
            X = np.fft.fft2(x - mu, axes=(0, 1))
            xb = [np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1)))
                  for m in fn(*x.shape[:2], B)]
            t = y - mu
            Ft = np.stack([b[:half].ravel() for b in xb], 1)
            Fb = np.stack([b[half:].ravel() for b in xb], 1)
            yt, yb = t[:half].ravel(), t[half:].ravel()
            Ab += Fb.T @ Fb; cb += Fb.T @ yb
            At += Ft.T @ Ft; ct += Ft.T @ yt
            rows.append((Ft, Fb, yt, t[half:].shape, mu, y[half:]))
        I = 1e-9 * np.eye(B)
        a_bot = np.linalg.solve(Ab + I, cb)
        a_top = np.linalg.solve(At + I, ct)
        sb = st = ad = 0.0
        for Ft, Fb, yt, shp, mu, gtb in rows:
            a_ho = np.linalg.solve(Ft.T @ Ft + I, Ft.T @ yt)
            sb += psnr(np.clip((Fb @ a_bot).reshape(shp) + mu, 0, 1), gtb)
            st += psnr(np.clip((Fb @ a_top).reshape(shp) + mu, 0, 1), gtb)
            ad += psnr(np.clip((Fb @ a_ho).reshape(shp) + mu, 0, 1), gtb)
        n = len(rows); sb, st, ad = sb / n, st / n, ad / n
        print(f"{name:<10}{B:>3}{sb:>13.4f}{st:>13.4f}{ad:>11.4f}"
              f"{ad - sb:>+13.4f}{ad - st:>+10.4f}")

print("\nPRE-REGISTERED (77ed0a8): >= +0.20 build | +0.10..+0.20 unresolved | < +0.10 closed")
