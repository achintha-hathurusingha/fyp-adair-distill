"""Held-out confirmation, criterion pre-registered in commit ebfa472.

Scenes 51-100 of Rain100L test. Neither existing criterion has seen them.
Uses add_rain_additive directly -- the function that would generate data at
scale -- not the algebraic inversion used on scenes 1-50.

BOTH must hold, either failing closes the route:
  1. teacher - student gap >= +1.0 dB
  2. teacher degradation <= student degradation, each vs its own score on the
     SAME 50 scenes under real Rain100L
"""
import sys, zlib
import numpy as np
import torch
from PIL import Image
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
sys.path.insert(0, "/home/minura/FYP/Workspace/Himeth/scripts/distill")
from degradations import add_rain, add_rain_additive
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.models.student_v3 import build_student_v3
import yaml, glob, os

DEV = "cuda" if torch.cuda.is_available() else "cpu"
IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")
LO, HI = 50, 100          # held out: scenes 51-100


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


teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
ck = sorted(glob.glob("runs/b0v3/*/*/best.pth"), key=os.path.getmtime)[-1]
student = build_student_v3(yaml.safe_load(open("configs/train/b0v3.yaml"))["arch"]).to(DEV).eval()
sd = torch.load(ck, map_location=DEV, weights_only=False)
sd = sd.get("model", sd.get("state_dict", sd))
student.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)

acc = {k: {"t": [], "s": []} for k in ("REAL", "ADDITIVE")}
n = 0
for fn in sorted(IN_D.iterdir())[LO:HI]:
    gt = GT_D / fn.name
    if not gt.exists():
        continue
    clean = np.asarray(Image.open(gt).convert("RGB"), np.float64)
    real = np.asarray(Image.open(fn).convert("RGB"), np.float64)
    if real.shape != clean.shape:
        continue
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    scr = np.asarray(add_rain(clean, rng, density=0.070, brightness=255), np.float64)
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    add = np.asarray(add_rain_additive(clean, rng, density=0.070, brightness=255), np.float64)
    # energy-match to the screen composite, as pre-registered
    e_s, e_a = np.abs(scr - clean).mean(), np.abs(add - clean).mean()
    if e_a > 1e-9:
        add = np.clip(clean + (add - clean) * (e_s / e_a), 0, 255)
    for k, deg in (("REAL", real), ("ADDITIVE", add)):
        acc[k]["t"].append(psnr(run(teacher, deg), clean))
        acc[k]["s"].append(psnr(run(student, deg), clean))
    n += 1

tr, sr = np.mean(acc["REAL"]["t"]), np.mean(acc["REAL"]["s"])
ta, sa = np.mean(acc["ADDITIVE"]["t"]), np.mean(acc["ADDITIVE"]["s"])
print(f"HELD-OUT Rain100L scenes {LO+1}-{HI}, n={n}")
print(f"  {'condition':<14}{'teacher':>10}{'student':>10}{'gap':>9}")
print(f"  {'REAL':<14}{tr:>10.3f}{sr:>10.3f}{tr - sr:>+9.3f}")
print(f"  {'ADDITIVE':<14}{ta:>10.3f}{sa:>10.3f}{ta - sa:>+9.3f}")
gap, dt, ds = ta - sa, ta - tr, sa - sr
print(f"\n  PRE-REGISTERED CRITERION (commit ebfa472)")
c1 = gap >= 1.0
c2 = abs(dt) <= abs(ds)
print(f"    1. gap >= +1.0 dB                      : {gap:+.3f}   {'PASS' if c1 else 'FAIL'}")
print(f"    2. teacher degradation <= student's    : {abs(dt):.3f} vs {abs(ds):.3f}   "
      f"{'PASS' if c2 else 'FAIL'}")
print(f"\n  VERDICT: {'ROUTE OPEN' if (c1 and c2) else 'ROUTE CLOSED'}")
