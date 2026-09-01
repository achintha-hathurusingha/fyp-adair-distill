"""Is the luminance coupling the operative second factor?

Two-factor account after fyp-6e's per-image correlation:
  rain amount        parameterised, matchable -- and matching it did NOT flip the
                     teacher/student ordering (re-tuned still -0.587)
  luminance coupling hardcoded, d=2.74, untested

This tests the second WITHOUT editing degradations.py, because the screen
composite is algebraically invertible:

    add_rain does   out = clean + layer * (1 - clean/255)
    so              layer = (out - clean) / (1 - clean/255)
    additive is     clean + layer

Exact recovery, no shared file touched, no new synthesiser.

CRITICAL CONTROL: removing the suppression factor RAISES total rain energy, and
rain amount is the other factor. So the additive layer is rescaled to match the
screen version's residual energy per image. Only the SPATIAL ARRANGEMENT relative
to luminance changes; the amount is held fixed.

  ordering flips (teacher wins)  -> luminance coupling is the operative factor
  ordering holds (student wins)  -> a third factor, and both named ones are out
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
from src.models.student_v3 import build_student_v3
import yaml, glob, os

DEV = "cuda" if torch.cuda.is_available() else "cpu"
IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")
N = 50


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(255.0 ** 2 / m)


def run(model, arr, mult=8):
    x = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(DEV)
    h, w = x.shape[-2:]
    x = torch.nn.functional.pad(x, (0, (-w) % mult, 0, (-h) % mult), mode="reflect")
    with torch.no_grad():
        y = model(x)
    return np.clip(y[..., :h, :w].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255)


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def to_additive(screen, clean):
    """Invert the screen composite, re-composite additively, match energy."""
    supp = np.clip(1.0 - clean / 255.0, 0.02, None)      # the hardcoded factor
    layer = (screen - clean) / supp                       # exact recovery
    add = clean + layer
    # hold rain AMOUNT fixed: rescale so residual energy matches the screen version
    e_s = np.abs(screen - clean).mean()
    e_a = np.abs(add - clean).mean()
    if e_a > 1e-9:
        add = clean + (add - clean) * (e_s / e_a)
    return np.clip(add, 0, 255)


teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
ck = sorted(glob.glob("runs/b0v3/*/*/best.pth"), key=os.path.getmtime)[-1]
student = build_student_v3(yaml.safe_load(open("configs/train/b0v3.yaml"))["arch"]).to(DEV).eval()
sd = torch.load(ck, map_location=DEV, weights_only=False)
sd = sd.get("model", sd.get("state_dict", sd))
student.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)

acc = {k: {"t": [], "s": [], "i": [], "c": [], "e": []}
       for k in ("REAL Rain100L", "SYNTH screen", "SYNTH additive")}
for fn in sorted(IN_D.iterdir())[:N]:
    gt = GT_D / fn.name
    if not gt.exists():
        continue
    clean = np.asarray(Image.open(gt).convert("RGB"), np.float64)
    real = np.asarray(Image.open(fn).convert("RGB"), np.float64)
    if real.shape != clean.shape:
        continue
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    scr = np.asarray(add_rain(clean, rng, density=0.070, brightness=255), np.float64)
    add = to_additive(scr, clean)
    for k, deg in (("REAL Rain100L", real), ("SYNTH screen", scr), ("SYNTH additive", add)):
        acc[k]["i"].append(psnr(deg, clean))
        acc[k]["t"].append(psnr(run(teacher, deg), clean))
        acc[k]["s"].append(psnr(run(student, deg), clean))
        r = np.abs((deg - clean).mean(axis=2))
        acc[k]["c"].append(corr(r, clean.mean(axis=2)))
        acc[k]["e"].append(float(r.mean()))

print(f"n={len(acc['REAL Rain100L']['t'])}, scenes identical, rain ENERGY matched "
      f"between the two synthetic conditions\n")
print(f"  {'condition':<18}{'input':>8}{'energy':>8}{'corr_luma':>11}{'teacher':>10}{'student':>10}{'GAP':>9}")
for k, v in acc.items():
    print(f"  {k:<18}{np.mean(v['i']):>8.2f}{np.mean(v['e']):>8.2f}{np.mean(v['c']):>11.3f}"
          f"{np.mean(v['t']):>10.3f}{np.mean(v['s']):>10.3f}"
          f"{np.mean(v['t']) - np.mean(v['s']):>+9.3f}")

gs = np.mean(acc["SYNTH screen"]["t"]) - np.mean(acc["SYNTH screen"]["s"])
ga = np.mean(acc["SYNTH additive"]["t"]) - np.mean(acc["SYNTH additive"]["s"])
gr = np.mean(acc["REAL Rain100L"]["t"]) - np.mean(acc["REAL Rain100L"]["s"])
print(f"\n  screen -> additive moves the gap {ga - gs:+.3f} dB "
      f"(toward Rain100L's {gr:+.3f})")
print("  VERDICT:", "luminance coupling IS operative — ordering flips" if ga > 0
      else f"ordering holds (student still +{-ga:.3f}) — coupling is not sufficient")
