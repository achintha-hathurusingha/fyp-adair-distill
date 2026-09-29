"""D0: Rain100L train-pair sanity (model-free, CPU).

For every training pair (rainy input vs clean target), compute PSNR. Rain degradation
gives a characteristic PSNR band (~25-32 dB). Anomalously LOW PSNR (<15 dB), shape
mismatches, missing targets, or a pair whose PSNR jumps a lot under a small pixel shift
are signs of mispairing / misalignment, which would cap derain no matter the model.
"""
import glob, os
import numpy as np
from PIL import Image

os.chdir("/home/minura/fyp-adair-distill")
IND = "data/Train/Derain/input"
TGT = "data/Train/Derain/target"


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a, b):
    m = float(np.mean((a - b) ** 2))
    return 99.0 if m < 1e-12 else 10.0 * np.log10(1.0 / m)


def best_shift_psnr(a, b, r=4):
    """Best PSNR over integer shifts of b within +/-r px; big gain => misalignment."""
    base = psnr(a, b)
    best = base
    H, W, _ = a.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            ay0, ay1 = max(0, dy), min(H, H + dy)
            ax0, ax1 = max(0, dx), min(W, W + dx)
            by0, by1 = max(0, -dy), min(H, H - dy)
            bx0, bx1 = max(0, -dx), min(W, W - dx)
            p = psnr(a[ay0:ay1, ax0:ax1], b[by0:by1, bx0:bx1])
            if p > best:
                best = p
    return base, best


rows, missing, shape_mm = [], [], []
for f in sorted(glob.glob(IND + "/*")):
    base = os.path.basename(f)
    t = os.path.join(TGT, base)
    if not os.path.exists(t):
        missing.append(base); continue
    a, b = load(f), load(t)
    if a.shape != b.shape:
        shape_mm.append((base, a.shape, b.shape))
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        a, b = a[:h, :w], b[:h, :w]
    rows.append((base, psnr(a, b), a.shape))

ps = np.array([r[1] for r in rows])
print("D0 Rain100L train-pair sanity")
print("N pairs: %d | missing targets: %d | shape mismatches: %d"
      % (len(rows), len(missing), len(shape_mm)))
print("rainy-vs-clean PSNR: mean %.2f  median %.2f  min %.2f  max %.2f  std %.2f"
      % (ps.mean(), np.median(ps), ps.min(), ps.max(), ps.std()))
rows.sort(key=lambda r: r[1])
print("lowest 10:", [(r[0], round(r[1], 2)) for r in rows[:10]])
print("highest 5:", [(r[0], round(r[1], 2)) for r in rows[-5:]])
low = [r for r in rows if r[1] < 15]
print("pairs < 15 dB (mispair/misalign suspects): %d %s"
      % (len(low), [(r[0], round(r[1], 2)) for r in low[:10]]))
if shape_mm:
    print("shape mismatches (first 5):", shape_mm[:5])
if missing:
    print("missing targets (first 10):", missing[:10])

# alignment probe on the 3 lowest-PSNR pairs
print("\nalignment probe (base -> best over +/-4px shift) on 3 lowest pairs:")
for base, _, _ in rows[:3]:
    a, b = load(os.path.join(IND, base)), load(os.path.join(TGT, base))
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    bp, be = best_shift_psnr(a[:h, :w], b[:h, :w])
    flag = "  <-- MISALIGNED" if be - bp > 1.0 else ""
    print("  %-16s base %.2f -> best %.2f (gain %+.2f)%s" % (base, bp, be, be - bp, flag))
