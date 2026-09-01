"""Scene-matched gate: is synthetic rain easy, or are BSD68 scenes easy?

A confound in my own earlier tests. Synthetic rain was applied to BSD68 images
and compared against real rain on Rain100L scenes -- so scene content differed
alongside rain type. A teacher-student gap that appears on one and not the other
could be either.

This removes it: apply add_rain to Rain100L's own CLEAN TARGETS, so the scenes
are byte-identical to the real-rain condition and only the rain differs.

  gap on real rain, Rain100L scenes      : the +3.075 dB we are trying to explain
  gap on synthetic rain, SAME scenes     : if still ~0, the rain is what is easy
                                           if it opens up, the scenes were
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


teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
ck = sorted(glob.glob("runs/b0v3/*/*/best.pth"), key=os.path.getmtime)[-1]
student = build_student_v3(yaml.safe_load(open("configs/train/b0v3.yaml"))["arch"]).to(DEV).eval()
sd = torch.load(ck, map_location=DEV, weights_only=False)
sd = sd.get("model", sd.get("state_dict", sd))
student.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
print(f"scene-matched gate, n={N}, student={os.path.dirname(ck).split('/')[-1]}\n")

conds = {
    "REAL rain (Rain100L)":              None,
    "SYNTH default, SAME scenes":        dict(density=0.020, brightness=200),
    "SYNTH re-tuned, SAME scenes":       dict(density=0.070, brightness=255),
}
res = {}
for lab, kw in conds.items():
    ii, ti, si = [], [], []
    for fn in sorted(IN_D.iterdir())[:N]:
        gt = GT_D / fn.name
        if not gt.exists():
            continue
        clean = np.asarray(Image.open(gt).convert("RGB"), np.float64)
        if kw is None:
            deg = np.asarray(Image.open(fn).convert("RGB"), np.float64)
            if deg.shape != clean.shape:
                continue
        else:
            rng = np.random.default_rng(zlib.crc32(fn.stem.encode()) & 0xFFFFFFFF)
            deg = np.asarray(add_rain(clean, rng, **kw), np.float64)
        ii.append(psnr(deg, clean))
        ti.append(psnr(run(teacher, deg), clean))
        si.append(psnr(run(student, deg), clean))
    res[lab] = (np.mean(ii), np.mean(ti), np.mean(si))

print(f"  {'condition':<30}{'input':>8}{'teacher':>10}{'student':>10}{'GAP':>9}")
for k, (i, t, s) in res.items():
    print(f"  {k:<30}{i:>8.2f}{t:>10.3f}{s:>10.3f}{t - s:>+9.3f}")

gr = res["REAL rain (Rain100L)"][1] - res["REAL rain (Rain100L)"][2]
gs = res["SYNTH default, SAME scenes"][1] - res["SYNTH default, SAME scenes"][2]
print(f"\n  scenes are now IDENTICAL across all three rows -- only the rain differs.")
print(f"  real gap {gr:+.3f} vs synthetic gap {gs:+.3f}")
print(f"  -> {'the RAIN is what is easy' if gs < 0.5 * gr else 'the SCENES were carrying it'}")
