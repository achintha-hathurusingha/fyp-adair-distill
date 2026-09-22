"""Does the teacher-student derain gap SCALE with the statistics that differ?

adair-93 measured that our synthetic rain differs from real rain in density
(2.6x too sparse), strength (3.1x too weak) and impulsiveness (kurtosis 2.0x),
while streak GEOMETRY already matches. The proposed action is to re-tune add_rain
on those axes so a teacher-student gap appears.

That rests on an untested causal step: that those statistics are WHY the gap
exists. This tests it directly, on data we already have and without touching
anyone's synthesiser.

Rain100L test, per image: measure the residual statistics AND the per-image
teacher-minus-student PSNR gap, then correlate.

  gap grows with density/energy -> the statistics ARE the mechanism, re-tuning
                                   is aimed at the right axes
  gap flat across them          -> they are a real distributional difference that
                                   does not explain the deficit, and re-tuning
                                   add_rain would not create anything to distil
"""
import glob, os, sys, shutil, tempfile
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, torch
from PIL import Image
from src.train.train import build_model
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, load_paths

STUDENT = "runs/b0v3/B0V3/B0V3_seed1_20260830_180851/last.pth"
TEACHER = "weights_stable/models/adair3d.ckpt"
dr = Path(load_paths()["data_root"])
if not dr.is_absolute():
    dr = REPO_ROOT / dr
IN, GT = dr / "test/derain/rain100L/input", dr / "test/derain/rain100L/target"
dev = "cuda" if torch.cuda.is_available() else "cpu"

ck = torch.load(STUDENT, map_location="cpu", weights_only=False)
stu = build_model(ck["config"]); stu.load_state_dict(ck["model"]); stu.eval().to(dev)
tea = load_teacher(TEACHER, device=dev); tea.eval()

def psnr(a, b):
    m = float(np.mean((a - b) ** 2))
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)

def run(model, x):
    """Pad to a multiple of 16 before inference, then crop back.

    Rain100L is 481x321 and AdaIR pixel-unshuffles by 2 at four stages, so it
    requires both dimensions divisible by 16. StudentV3 pads internally (_pad);
    the teacher does not, so both are padded here identically -- doing it only
    for the teacher would compare them on different effective inputs.
    """
    h, w = x.shape[:2]
    H, W = (h + 15) // 16 * 16, (w + 15) // 16 * 16
    with torch.no_grad():
        t = torch.from_numpy(x).permute(2, 0, 1)[None].float().to(dev)
        t = torch.nn.functional.pad(t, (0, W - w, 0, H - h), mode="reflect")
        o = model(t)[0, :, :h, :w]
        return np.clip(o.permute(1, 2, 0).cpu().numpy(), 0, 1)

rows = []
for p in sorted(glob.glob(str(IN / "*"))):
    g = GT / os.path.basename(p)
    if not g.exists():
        continue
    x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.
    y = np.asarray(Image.open(g).convert("RGB"), np.float64) / 255.
    if x.shape != y.shape:
        continue
    r = np.abs(x - y).mean(axis=2)                      # residual magnitude
    thr = 0.02
    rows.append(dict(
        sparsity=float((r > thr).mean()),               # fraction of lit pixels
        energy=float(r[r > thr].mean() * 255) if (r > thr).any() else 0.0,
        kurt=float(((r - r.mean()) ** 4).mean() / max(r.var() ** 2, 1e-12)),
        t=psnr(run(tea, x), y), s=psnr(run(stu, x), y)))
    rows[-1]["gap"] = rows[-1]["t"] - rows[-1]["s"]

n = len(rows)
gap = np.array([q["gap"] for q in rows])
print(f"  device={dev}  n={n}   mean teacher {np.mean([q['t'] for q in rows]):.3f}   "
      f"student {np.mean([q['s'] for q in rows]):.3f}   gap {gap.mean():+.3f}\n")
print(f"  {'statistic':<12}{'Pearson r vs gap':>18}{'low-third gap':>15}{'high-third gap':>16}")
for k in ("sparsity", "energy", "kurt"):
    v = np.array([q[k] for q in rows])
    r_ = float(np.corrcoef(v, gap)[0, 1])
    o = np.argsort(v)
    lo, hi = gap[o[:n // 3]].mean(), gap[o[-(n // 3):]].mean()
    print(f"  {k:<12}{r_:>+18.3f}{lo:>15.3f}{hi:>16.3f}")
print("\n  If the gap concentrates in dense/strong rain, the statistics are the")
print("  mechanism. If it is flat, re-tuning add_rain aims at the wrong axis.")
