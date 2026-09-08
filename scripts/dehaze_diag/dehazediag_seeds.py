"""dehazediag_seeds.py -- does DC correction collapse the CROSS-SEED spread?

Two 3-seed arms, scored with raw / global-offset-corrected / affine-corrected
PSNR on all three clean sets. Writes ONLY /tmp/dehazediag_seeds.json.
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

CKPTS = {
    "S11-W24-KD_s0": "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
    "S11-W24-KD_s1": "runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211/last.pth",
    "S11-W24-KD_s2": "runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth",
    "B0V3_s0": "runs/b0v3_s0_clean/B0V3/B0V3_seed0_20260903_121102/last.pth",
    "B0V3_s1": "runs/b0v3/B0V3/B0V3_seed1_20260830_180851/last.pth",
    "B0V3_s2": "runs/b0v3_s2/B0V3/B0V3_seed2_20260903_024109/last.pth",
}


def main() -> int:
    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out: dict = {"device": device, "ckpts": {}, "rows": {}}

    specs = [("dehaze", "dehaze", data_root / "test/dehaze/sots_clean", {}),
             ("derain", "derain", data_root / "test/derain/rain100L", {}),
             ("denoise_s25", "denoise", data_root / "test/denoise/bsd68",
              {"sigma": 25, "seed_mode": "filename"})]

    for tag, rel in CKPTS.items():
        p = Path(REPO) / rel
        if not p.exists():
            out.setdefault("missing", []).append(rel)
            print(f"MISSING {rel}", flush=True)
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        out["ckpts"][tag] = {"path": rel, "iteration": ck.get("iteration"),
                             "n_params": int(sum(v.numel() for v in ck["model"].values()))}
        model = build_model(ck["config"])
        model.load_state_dict(ck["model"])
        model.eval().to(device)
        for sname, task, root, kw in specs:
            t0 = time.time()
            ds = build_dataset(task, root, **kw)
            rows = []
            with torch.no_grad():
                for name, deg, clean in iter(ds):
                    pred = model(deg.unsqueeze(0).to(device))[0].detach().float() \
                        .cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                    cl = clean.numpy().transpose(1, 2, 0).astype(np.float64)
                    r = cl - pred
                    mse = float((r ** 2).mean())
                    b = float(r.mean())
                    x, y = pred.ravel(), cl.ravel()
                    xm, ym = x.mean(), y.mean()
                    vx = float(((x - xm) ** 2).mean())
                    a = float((((x - xm) * (y - ym)).mean()) / vx) if vx > 0 else 1.0
                    b2 = float(ym - a * xm)
                    rows.append({
                        "name": name,
                        "psnr_raw": psnr_fn(pred, cl, ADAIR_DEFAULT),
                        "psnr_offset": psnr_fn(pred + b, cl, ADAIR_DEFAULT),
                        "psnr_affine": psnr_fn(a * pred + b2, cl, ADAIR_DEFAULT),
                        "mse_raw": mse, "b": b, "a": a,
                        "mean_pred": float(pred.mean()),
                        "mean_clean": float(cl.mean()),
                    })
            out["rows"][f"{tag}|{sname}"] = rows
            arr = lambda k: np.array([r[k] for r in rows])  # noqa: E731
            print(f"{tag:<16}{sname:<12} n={len(rows):4d} "
                  f"raw={arr('psnr_raw').mean():.4f} "
                  f"off={arr('psnr_offset').mean():.4f} "
                  f"aff={arr('psnr_affine').mean():.4f} "
                  f"meanb={arr('b').mean():+.5f} ({time.time() - t0:.0f}s)",
                  flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    with open("/tmp/dehazediag_seeds.json", "w") as f:
        json.dump(out, f)
    print("wrote /tmp/dehazediag_seeds.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
