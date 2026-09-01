"""Can add_rain be re-tuned to match REAL rain statistics — and does that restore
a teacher-student gap worth distilling?

No change to Himeth's degradations.py. density and brightness are already
call-site parameters, so this is a sweep, not an edit. Four completed
experiments import that module and must keep byte-identical behaviour.

Two stages:
  1. sweep density/brightness, score each against the real-rain statistics
     measured in scripts/streak_stats.py (sparsity 0.115, energy 5.90,
     kurtosis 23.2, coherence 0.852)
  2. take the best match and run the gate: teacher PSNR - student PSNR.
     PRE-REGISTERED: the route reopens only at >= +1.0 dB.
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
CLEAN = sorted(Path("data/test/denoise/bsd68").iterdir())
TARGET = dict(sparsity=0.115, energy=5.901, kurtosis=23.175, coherence=0.852)


def st(g):
    gy, gx = np.gradient(g)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    tr, det = Jxx + Jyy, Jxx * Jyy - Jxy ** 2
    d = max(tr * tr / 4 - det, 0.0) ** 0.5
    return ((tr / 2 + d) - (tr / 2 - d)) / (tr + 1e-12)


def stats(res):
    g = res.mean(axis=2); a = np.abs(g)
    c = g - g.mean()
    return dict(sparsity=float((a > 0.1 * a.max() + 1e-9).mean()),
                energy=float(a.mean()),
                kurtosis=float((c ** 4).mean() / ((c ** 2).mean() ** 2 + 1e-12)),
                coherence=float(st(g)))


def make(clean, stem, **kw):
    rng = np.random.default_rng(zlib.crc32(stem.encode()) & 0xFFFFFFFF)
    return np.asarray(add_rain(clean, rng, **kw), dtype=np.float64)


print("STAGE 1 — sweep against measured real-rain statistics")
print(f"  target: " + "  ".join(f"{k} {v}" for k, v in TARGET.items()))
print(f"\n  {'density':>8}{'bright':>8}{'sparsity':>10}{'energy':>9}{'kurtosis':>10}{'coher':>8}{'score':>9}")
best, best_s = None, 1e9
for dens in (0.020, 0.045, 0.070, 0.100, 0.140):
    for bright in (200, 255):
        acc = []
        for fn in CLEAN[:25]:
            c = np.asarray(Image.open(fn).convert("RGB"), np.float64)
            acc.append(stats(make(c, fn.stem, density=dens, brightness=bright) - c))
        m = {k: float(np.mean([a[k] for a in acc])) for k in TARGET}
        # relative error across the four statistics
        score = float(np.mean([abs(m[k] - TARGET[k]) / TARGET[k] for k in TARGET]))
        flag = ""
        if score < best_s:
            best_s, best, flag = score, (dens, bright), "  <-"
        print(f"  {dens:>8.3f}{bright:>8}{m['sparsity']:>10.3f}{m['energy']:>9.3f}"
              f"{m['kurtosis']:>10.2f}{m['coherence']:>8.3f}{score:>9.3f}{flag}")

dens, bright = best
print(f"\n  best match: density={dens}, brightness={bright}  (mean rel. error {best_s:.3f})")

print("\nSTAGE 2 — the gate on re-tuned rain.  PRE-REGISTERED: reopens at >= +1.0 dB")
teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
ck = sorted(glob.glob("runs/b0v3/*/*/best.pth"), key=os.path.getmtime)[-1]
student = build_student_v3(yaml.safe_load(open("configs/train/b0v3.yaml"))["arch"]).to(DEV).eval()
sd = torch.load(ck, map_location=DEV, weights_only=False)
sd = sd.get("model", sd.get("state_dict", sd))
student.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)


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


for lab, kw in (("original (density 0.020)", dict(density=0.020, brightness=200)),
                (f"re-tuned (density {dens}, bright {bright})", dict(density=dens, brightness=bright))):
    ti, si, ii = [], [], []
    for fn in CLEAN:
        c = np.asarray(Image.open(fn).convert("RGB"), np.float64)
        r = make(c, fn.stem, **kw)
        ii.append(psnr(r, c)); ti.append(psnr(run(teacher, r), c)); si.append(psnr(run(student, r), c))
    t, s = np.mean(ti), np.mean(si)
    verdict = "REOPENS" if t - s >= 1.0 else "stays closed"
    print(f"  {lab:<40} input {np.mean(ii):6.2f}  teacher {t:6.3f}  student {s:6.3f}  "
          f"GAP {t - s:+.3f}  -> {verdict}")
print("\n  (real Rain100L gap for reference: +3.075 dB)")
