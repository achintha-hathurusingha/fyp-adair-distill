"""Is the 0.109 dB "nondeterminism" actually raw-vs-EMA weights?

fyp-6e found that b0v3_kd_feat (re-scored clean, 35.159) and s33_ctrl_live
(trained+validated clean, 35.050) differ by 0.109 on derain despite being the
same arm, same seed, same config apart from val_tasks -- and read that as
possible run-to-run nondeterminism, which would mean our "seed floor" is misnamed.

There is a cheaper explanation that does not need a re-run:

  trainer.py:596   in-training validation does  ema.copy_to(model)  -- EMA WEIGHTS
  rescore script   does  model.load_state_dict(ck["model"])         -- RAW WEIGHTS

and the checkpoint carries BOTH, differing at max 1.9e-04 per tensor.

So the two numbers may simply be different weights, not different runs. This
scores the SAME checkpoint both ways on the same clean set. If the EMA score
lands on ctrl_live's 35.050, the 0.109 is explained and no nondeterminism is
implied.
"""
import sys, glob, os
import numpy as np
import torch
from PIL import Image
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
from src.models.student_v3 import build_student_v3
import yaml

DEV = "cuda" if torch.cuda.is_available() else "cpu"
IN_D = Path("data/test/derain/rain100L/input")
GT_D = Path("data/test/derain/rain100L/target")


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


ck_path = sorted(glob.glob("runs/b0v3_kd_feat/*/*/last.pth"), key=os.path.getmtime)[-1]
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
print(f"checkpoint  {'/'.join(ck_path.split('/')[-2:])}   iteration {ck.get('iteration')}")

cfg = yaml.safe_load(open("configs/train/b0v3_kd_feat.yaml"))
ema = ck["ema"]
ema_sd = ema if isinstance(ema, dict) and "shadow" not in ema else ema.get("shadow", ema)
if isinstance(ema_sd, dict) and all(not hasattr(v, "shape") for v in list(ema_sd.values())[:1]):
    ema_sd = ema_sd.get("shadow", ema_sd)

results = {}
for label, sd in (("RAW  (what the re-score loads)", ck["model"]),
                  ("EMA  (what training validates)", ema_sd)):
    m = build_student_v3(cfg["arch"]).to(DEV).eval()
    clean_sd = {k.replace("module.", ""): v for k, v in sd.items()
                if hasattr(v, "shape")}
    missing = m.load_state_dict(clean_sd, strict=False)
    tot = 0.0
    n = 0
    for fn in sorted(IN_D.iterdir()):
        gt = GT_D / fn.name
        if not gt.exists():
            continue
        x = np.asarray(Image.open(fn).convert("RGB"), np.float64)
        y = np.asarray(Image.open(gt).convert("RGB"), np.float64)
        if x.shape != y.shape:
            continue
        tot += psnr(run(m, x), y)
        n += 1
    results[label] = tot / n
    print(f"  {label}  derain {tot/n:.3f}   (n={n}, missing keys {len(missing.missing_keys)})")

print()
print(f"  RAW minus EMA = {results['RAW  (what the re-score loads)'] - results['EMA  (what training validates)']:+.3f} dB")
print()
print("  reference: b0v3_kd_feat re-scored (raw)  35.159")
print("             s33_ctrl_live in-training (EMA) 35.050")
print("             the gap fyp-6e flagged          0.109")
