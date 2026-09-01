"""Does the DISTILLED student inherit the teacher's off-distribution brittleness?

fyp-6e's correction: B0V3 is GT-only, so the earlier result is an
architecture-and-capacity finding, not a distillation one. The version that
belongs in a distillation thesis is whether B0V3-KD-FEAT -- same architecture,
plus response+feature KD from the teacher -- tracks the teacher's collapse or the
GT-only student's resilience.

  KD arm tracks the TEACHER  -> distillation imports the fragility. Alarming, and
                                a real statement about what KD transfers.
  KD arm tracks B0V3         -> distillation does not import it; the resilience is
                                architectural.

Three conditions, scenes byte-identical throughout (add_rain applied to
Rain100L's own clean targets), so only the rain differs.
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


def load_student(pattern):
    ck = sorted(glob.glob(pattern), key=os.path.getmtime)[-1]
    m = build_student_v3(yaml.safe_load(open("configs/train/b0v3.yaml"))["arch"]).to(DEV).eval()
    sd = torch.load(ck, map_location=DEV, weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd))
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    return m, os.path.dirname(ck).split("/")[-1]


models = {"teacher (AdaIR 28.78M)": (load_teacher(teacher_checkpoint("all_in_one"), device=DEV), "adair3d")}
for lab, pat in (("B0V3 GT-only 7.45M", "runs/b0v3/*/*/best.pth"),
                 ("B0V3-KD-FEAT 7.45M", "runs/b0v3_kd_feat/*/*/best.pth")):
    try:
        m, tag = load_student(pat)
        models[lab] = (m, tag)
    except IndexError:
        print(f"  !! no checkpoint for {lab} ({pat})")
for k, (_, tag) in models.items():
    print(f"  {k:<24} {tag}")
print()

conds = {"REAL rain": None,
         "SYNTH default": dict(density=0.020, brightness=200),
         "SYNTH re-tuned": dict(density=0.070, brightness=255)}

table = {k: {} for k in models}
for cond, kw in conds.items():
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
        for k, (m, _) in models.items():
            table[k].setdefault(cond, []).append(psnr(run(m, deg), clean))

names = list(models)
print(f"  {'model':<24}" + "".join(f"{c:>16}" for c in conds))
for k in names:
    print(f"  {k:<24}" + "".join(f"{np.mean(table[k][c]):>16.3f}" for c in conds))
print(f"\n  {'DROP from real rain':<24}" + "".join(f"{'':>16}" for _ in [0]))
for k in names:
    base = np.mean(table[k]["REAL rain"])
    print(f"  {k:<24}" + "".join(
        f"{np.mean(table[k][c]) - base:>+16.3f}" for c in conds))

print("\n  VERDICT — does the KD arm track the teacher or the GT-only student?")
if "B0V3-KD-FEAT 7.45M" in table:
    for c in list(conds)[1:]:
        d_t = np.mean(table["teacher (AdaIR 28.78M)"][c]) - np.mean(table["teacher (AdaIR 28.78M)"]["REAL rain"])
        d_g = np.mean(table["B0V3 GT-only 7.45M"][c]) - np.mean(table["B0V3 GT-only 7.45M"]["REAL rain"])
        d_k = np.mean(table["B0V3-KD-FEAT 7.45M"][c]) - np.mean(table["B0V3-KD-FEAT 7.45M"]["REAL rain"])
        near = "TEACHER" if abs(d_k - d_t) < abs(d_k - d_g) else "GT-only student"
        print(f"    {c:<16} drop: teacher {d_t:+.2f}  GT {d_g:+.2f}  KD {d_k:+.2f}  -> KD is nearer {near}")
