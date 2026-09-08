"""dehazediag_teacher.py -- is the DC-dominated dehaze error also present in the
AdaIR TEACHER, and in the degraded INPUT itself? Distinguishes a student defect
from a property of the task/dataset. Writes ONLY /tmp/dehazediag_teacher.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)

import numpy as np
import torch
import yaml

from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr as psnr_fn
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint

paths = yaml.safe_load(open(f"{REPO}/configs/paths.local.yaml"))
data_root = Path(paths["data_root"])
if not data_root.is_absolute():
    data_root = Path(REPO) / data_root
device = "cuda" if torch.cuda.is_available() else "cpu"

teacher = load_teacher(teacher_checkpoint("all_in_one"), device=device)


def model_fn(x):
    try:
        return teacher(x)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return teacher.forward_tiled(x)


def row_for(pred, cl, name):
    r = cl - pred
    mse = float((r ** 2).mean())
    b = float(r.mean())
    x, y = pred.ravel(), cl.ravel()
    xm, ym = x.mean(), y.mean()
    vx = float(((x - xm) ** 2).mean())
    a = float((((x - xm) * (y - ym)).mean()) / vx) if vx > 0 else 1.0
    b2 = float(ym - a * xm)
    return {"name": name,
            "psnr_raw": psnr_fn(pred, cl, ADAIR_DEFAULT),
            "psnr_offset": psnr_fn(pred + b, cl, ADAIR_DEFAULT),
            "psnr_affine": psnr_fn(a * pred + b2, cl, ADAIR_DEFAULT),
            "mse_raw": mse, "b": b, "a": a}


out = {"rows": {}}
specs = [("dehaze", "dehaze", data_root / "test/dehaze/sots_clean", {}),
         ("derain", "derain", data_root / "test/derain/rain100L", {}),
         ("denoise_s25", "denoise", data_root / "test/denoise/bsd68",
          {"sigma": 25, "seed_mode": "filename"})]

for sname, task, root, kw in specs:
    t0 = time.time()
    ds = build_dataset(task, root, **kw)
    trows, irows = [], []
    with torch.no_grad():
        for name, deg, clean in iter(ds):
            cl = clean.numpy().transpose(1, 2, 0).astype(np.float64)
            dg = deg.numpy().transpose(1, 2, 0).astype(np.float64)
            pred = model_fn(deg.unsqueeze(0).to(device))[0].detach().float() \
                .cpu().numpy().transpose(1, 2, 0).astype(np.float64)
            trows.append(row_for(pred, cl, name))
            irows.append(row_for(dg, cl, name))       # identity baseline
    out["rows"][f"teacher|{sname}"] = trows
    out["rows"][f"identity|{sname}"] = irows
    for tag, rows in (("teacher", trows), ("identity", irows)):
        p = np.array([r["psnr_raw"] for r in rows])
        po = np.array([r["psnr_offset"] for r in rows])
        pa = np.array([r["psnr_affine"] for r in rows])
        b = np.array([r["b"] for r in rows])
        print(f"{tag:<9}{sname:<12} n={len(rows):4d} raw={p.mean():.4f} "
              f"off={po.mean():.4f} aff={pa.mean():.4f} "
              f"gain_off={po.mean()-p.mean():+.4f} meanb={b.mean():+.5f} "
              f"sd_img={p.std(ddof=1):.4f} ({time.time()-t0:.0f}s)", flush=True)

with open("/tmp/dehazediag_teacher.json", "w") as f:
    json.dump(out, f)
print("wrote /tmp/dehazediag_teacher.json")
