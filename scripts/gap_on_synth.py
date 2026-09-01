"""The gate, asked correctly: is the TEACHER better than the STUDENT on our
synthetic rain?

The first run compared the teacher against ITSELF on real rain (-1.617 dB) and
declared the route closed on a 1.0 dB threshold I invented. That was the wrong
comparison and an underived bar. Distillation does not require the teacher to be
at its own best -- it requires the teacher to be BETTER THAN THE STUDENT on the
data being labelled. That gap is the signal available to distil.

Measured here on identical inputs, exact GT (we synthesise the rain):
    teacher PSNR - student PSNR on synthetic rain   = distillable headroom
Compare against the same gap on real Rain100L, which is the 3.482 dB figure the
whole project is organised around.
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
N = 50
CLEAN = Path("data/test/denoise/bsd68")
REAL_IN = Path("data/test/derain/rain100L/input")
REAL_GT = Path("data/test/derain/rain100L/target")


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if m <= 0 else 10.0 * np.log10(255.0 ** 2 / m)


def run(model, arr_u8, mult=8):
    x = torch.from_numpy(arr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(DEV)
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        y = model(x)
    y = y[..., :h, :w].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0
    return np.clip(y, 0, 255)


teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)

# the GT-only 3-task student, best checkpoint
ck = sorted(glob.glob("runs/b0v3/*/*/best.pth"), key=os.path.getmtime)[-1]
cfg = yaml.safe_load(open("configs/train/b0v3.yaml"))
student = build_student_v3(cfg["arch"]).to(DEV).eval()
sd = torch.load(ck, map_location=DEV)
sd = sd.get("model", sd.get("state_dict", sd))
student.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
print(f"teacher + student ({os.path.dirname(ck).split('/')[-1]}) on {DEV}\n")

res = {}
# --- A. synthetic rain, exact GT --------------------------------------------
t, s, i = [], [], []
for fn in sorted(CLEAN.iterdir())[:N]:
    clean = np.asarray(Image.open(fn).convert("RGB"), dtype=np.float64)
    rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
    rainy = np.asarray(add_rain(clean, rng), dtype=np.float64)
    i.append(psnr(rainy, clean))
    t.append(psnr(run(teacher, rainy), clean))
    s.append(psnr(run(student, rainy), clean))
res["OUR synthetic rain"] = (np.mean(i), np.mean(t), np.mean(s))

# --- B. real Rain100L, the published protocol -------------------------------
t, s, i = [], [], []
for fn in sorted(REAL_IN.iterdir())[:N]:
    gt = REAL_GT / fn.name
    if not gt.exists():
        continue
    rainy = np.asarray(Image.open(fn).convert("RGB"), dtype=np.float64)
    clean = np.asarray(Image.open(gt).convert("RGB"), dtype=np.float64)
    if rainy.shape != clean.shape:
        continue
    i.append(psnr(rainy, clean))
    t.append(psnr(run(teacher, rainy), clean))
    s.append(psnr(run(student, rainy), clean))
res["REAL Rain100L"] = (np.mean(i), np.mean(t), np.mean(s))

print(f"{'':22}{'input':>9}{'teacher':>10}{'student':>10}{'GAP t-s':>10}")
for k, (a, b, c) in res.items():
    print(f"  {k:<20}{a:>9.3f}{b:>10.3f}{c:>10.3f}{b - c:>+10.3f}")
gs = res["OUR synthetic rain"][1] - res["OUR synthetic rain"][2]
gr = res["REAL Rain100L"][1] - res["REAL Rain100L"][2]
print(f"\n  distillable headroom on synthetic rain : {gs:+.3f} dB")
print(f"  distillable headroom on real rain      : {gr:+.3f} dB")
print(f"  synthetic retains {100 * gs / gr:.0f}% of the real-rain teaching signal"
      if gr > 0 else "")
