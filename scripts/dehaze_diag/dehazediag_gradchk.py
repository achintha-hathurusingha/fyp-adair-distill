"""dehazediag_gradchk.py -- residual statistics on TRAINING crops, per task.
Explains the DC-matched gradient result. Prints only; writes nothing."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)

import numpy as np
import torch

from src.data.build import MultiTaskTrainDataset, resolve_task_sources
from src.train.train import build_model
from src.utils.config import REPO_ROOT, load_paths

CK = "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"

data_root = Path(load_paths()["data_root"])
if not data_root.is_absolute():
    data_root = REPO_ROOT / data_root
device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(Path(REPO) / CK, map_location="cpu", weights_only=False)
cfg = ck["config"]
model = build_model(cfg)
model.load_state_dict(ck["model"])
model.eval().to(device)

ds = MultiTaskTrainDataset(resolve_task_sources(cfg["data"]["tasks"], data_root),
                           sigmas=tuple(cfg["data"]["sigmas"]),
                           patch_size=cfg["data"]["patch_size"], base_seed=0,
                           cache_images=False,
                           length=cfg["schedule"]["total_iters"]
                           * cfg["train"]["accum_steps"] * cfg["data"]["batch_size"])
rng = np.random.default_rng(12345)
EPS = 1e-3
print(f"{'task':<9}{'mean r':>11}{'mean|r|':>11}{'rms r':>11}{'|mean r|/rms':>14}"
      f"{'frac |r|<eps':>14}{'PSNR(crop)':>12}")
for task, rg in ds.task_ranges().items():
    R, P = [], []
    with torch.no_grad():
        for _ in range(20):
            idx = rng.integers(rg.start, rg.stop, size=5)
            deg = torch.stack([ds[int(i)][0] for i in idx]).to(device)
            cl = torch.stack([ds[int(i)][1] for i in idx]).to(device)
            pred = model(deg)
            r = (cl - pred).float().cpu().numpy()
            R.append(r)
            mse = ((cl - pred) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
            P.append(-10 * np.log10(np.clip(mse, 1e-12, None)))
    r = np.concatenate([x.reshape(x.shape[0], -1) for x in R], axis=0)
    per_img_mean = r.mean(axis=1)
    rms = np.sqrt((r ** 2).mean(axis=1))
    print(f"{task:<9}{per_img_mean.mean():+11.5f}{np.abs(r).mean():11.5f}"
          f"{rms.mean():11.5f}{np.abs(per_img_mean).mean()/rms.mean():14.4f}"
          f"{float((np.abs(r) < EPS).mean()):14.4f}"
          f"{np.concatenate(P).mean():12.3f}")
