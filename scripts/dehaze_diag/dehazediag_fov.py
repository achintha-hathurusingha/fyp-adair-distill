"""dehazediag_fov.py -- is the global-offset error a FIELD-OF-VIEW effect?

Training sees 128x128 crops; dehaze evaluation sees ~544x~500 full images. If the
model must infer a global constant (atmospheric light) it may behave differently at
the two extents. For every eval image we compare the residual over the SAME central
128x128 region, computed (a) from a forward pass on the full image and (b) from a
forward pass on the 128x128 crop alone.

Writes ONLY /tmp/dehazediag_fov.json.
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

from src.train.train import build_model
from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr as psnr_fn
from src.utils.config import REPO_ROOT, load_paths

CK = ("runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth")
P = 128


def main() -> int:
    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(Path(REPO) / CK, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    model.eval().to(device)

    out = {"rows": {}}
    for sname, task, root, kw in [
            ("dehaze", "dehaze", data_root / "test/dehaze/sots_clean", {}),
            ("derain", "derain", data_root / "test/derain/rain100L", {})]:
        ds = build_dataset(task, root, **kw)
        rows = []
        t0 = time.time()
        with torch.no_grad():
            for name, deg, clean in iter(ds):
                _, H, W = deg.shape
                if H < P or W < P:
                    continue
                t, l = (H - P) // 2, (W - P) // 2
                full = model(deg.unsqueeze(0).to(device))[0].detach().float().cpu()
                crop_in = deg[:, t:t + P, l:l + P].unsqueeze(0).to(device)
                cropo = model(crop_in)[0].detach().float().cpu()
                cl = clean[:, t:t + P, l:l + P].numpy().transpose(1, 2, 0).astype(np.float64)
                pf = full[:, t:t + P, l:l + P].numpy().transpose(1, 2, 0).astype(np.float64)
                pc = cropo.numpy().transpose(1, 2, 0).astype(np.float64)
                rows.append({
                    "name": name,
                    "b_full": float((cl - pf).mean()),
                    "b_crop": float((cl - pc).mean()),
                    "psnr_full": psnr_fn(pf, cl, ADAIR_DEFAULT),
                    "psnr_crop": psnr_fn(pc, cl, ADAIR_DEFAULT),
                    "mse_full": float(((cl - pf) ** 2).mean()),
                    "mse_crop": float(((cl - pc) ** 2).mean()),
                    "H": int(H), "W": int(W),
                })
        out["rows"][sname] = rows
        bf = np.array([r["b_full"] for r in rows])
        bc = np.array([r["b_crop"] for r in rows])
        pf = np.array([r["psnr_full"] for r in rows])
        pc = np.array([r["psnr_crop"] for r in rows])
        print(f"{sname:<8} n={len(rows):4d}  central 128x128 region only")
        print(f"   from FULL-image forward : mean b {bf.mean():+.5f} "
              f"({bf.mean()*255:+.2f}/255)  mean|b| {np.abs(bf).mean():.5f}  "
              f"PSNR {pf.mean():.4f}")
        print(f"   from 128px-CROP forward : mean b {bc.mean():+.5f} "
              f"({bc.mean()*255:+.2f}/255)  mean|b| {np.abs(bc).mean():.5f}  "
              f"PSNR {pc.mean():.4f}")
        print(f"   delta (crop - full)     : mean|b| {np.abs(bc).mean()-np.abs(bf).mean():+.5f}"
              f"   PSNR {pc.mean()-pf.mean():+.4f}  ({time.time()-t0:.0f}s)", flush=True)

    with open("/tmp/dehazediag_fov.json", "w") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
