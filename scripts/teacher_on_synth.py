"""GATE: is the teacher competent on OUR synthetic rain?

fyp-6e's objection, and it is the right gate. The unlimited-data distillation
proposal rests entirely on the teacher producing GOOD targets for add_rain
output. We generate that rain, so we hold exact ground truth and can measure it
directly -- no student, no GPU-hours, no assumption.

  if the teacher restores add_rain output about as well as it restores real
  Rain100L  ->  its labels are worth distilling, the proposal is live
  if it does not                                ->  we would be distilling the
  teacher's ERRORS at scale, and more data makes the student worse, not better

S0.1 measured our synthetic rain as 3.8x more linearly removable than real
RainTrainL (+0.848 vs +0.22 dB), i.e. a genuinely different distribution. So a
failure here is a live possibility, not a formality.

Reference: the teacher scores 38.6412 dB on real Rain100L test (harness
validation, matches the published 38.64).
"""
import sys, zlib
import numpy as np
import torch
from PIL import Image
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
sys.path.insert(0, "/home/minura/FYP/Workspace/Himeth/scripts/distill")
from degradations import add_rain
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N = 50
CLEAN = Path("data/test/denoise/bsd68")          # clean sources, disjoint from rain data
REAL_IN = Path("data/test/derain/rain100L/input")
REAL_GT = Path("data/test/derain/rain100L/target")


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(255.0 ** 2 / m)


def restore(teacher, arr_u8, mult=8):
    """Reflect-pad to a multiple of `mult` (the teacher pixel-unshuffles 3x),
    run, then crop back so PSNR is computed on the original pixels only."""
    x = torch.from_numpy(arr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(DEV)
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        y = teacher(x)
    y = y[..., :h, :w]
    y = y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0
    return np.clip(y, 0, 255)


teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
print(f"teacher loaded on {DEV}\n")

# --- A. teacher on OUR synthetic rain, exact GT because we made it -----------
rows = []
for fn in sorted(CLEAN.iterdir())[:N]:
    clean = np.asarray(Image.open(fn).convert("RGB"), dtype=np.float64)
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    rainy = np.asarray(add_rain(clean, rng), dtype=np.float64)
    out = restore(teacher, rainy)
    rows.append((psnr(rainy, clean), psnr(out, clean)))
inp_s = np.mean([r[0] for r in rows]); out_s = np.mean([r[1] for r in rows])

# --- B. same teacher on REAL Rain100L, the published protocol ----------------
rows = []
for fn in sorted(REAL_IN.iterdir())[:N]:
    gt = REAL_GT / fn.name
    if not gt.exists():
        continue
    rainy = np.asarray(Image.open(fn).convert("RGB"), dtype=np.float64)
    clean = np.asarray(Image.open(gt).convert("RGB"), dtype=np.float64)
    if rainy.shape != clean.shape:
        continue
    out = restore(teacher, rainy)
    rows.append((psnr(rainy, clean), psnr(out, clean)))
inp_r = np.mean([r[0] for r in rows]); out_r = np.mean([r[1] for r in rows])

print(f"{'':22}{'degraded in':>13}{'teacher out':>13}{'teacher gain':>14}")
print(f"  {'OUR synthetic rain':<20}{inp_s:>13.3f}{out_s:>13.3f}{out_s-inp_s:>+14.3f}")
print(f"  {'REAL Rain100L':<20}{inp_r:>13.3f}{out_r:>13.3f}{out_r-inp_r:>+14.3f}")
print(f"\n  teacher output quality, synthetic minus real: {out_s-out_r:+.3f} dB")
print(f"  (reference: published/reproduced Rain100L = 38.6412 dB)")
print()
if out_s >= out_r - 1.0:
    print("  VERDICT: teacher is COMPETENT on our synthetic rain.")
    print("           Its labels are worth distilling -- the unlimited-data route is live.")
else:
    print("  VERDICT: teacher is NOT competent on our synthetic rain.")
    print("           Distilling it at scale would propagate its errors. Route closed.")
