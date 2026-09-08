"""dehazediag_lowfreq.py -- does removing the SMOOTH (not just constant) part of the
residual collapse the cross-seed dehaze spread? Writes ONLY /tmp/dehazediag_lowfreq.json.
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


def smooth_field(r: np.ndarray, k: int) -> np.ndarray:
    """Per-channel kxk block-mean of r, nearest-upsampled back to r's shape."""
    h, w, c = r.shape
    ph, pw = (-h) % k, (-w) % k
    rp = np.pad(r, ((0, ph), (0, pw), (0, 0)), mode="edge")
    H, W = rp.shape[0] // k, rp.shape[1] // k
    blk = rp.reshape(H, k, W, k, c).mean(axis=(1, 3))
    up = np.repeat(np.repeat(blk, k, axis=0), k, axis=1)
    return up[:h, :w]


def main() -> int:
    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"rows": {}}
    specs = [("dehaze", "dehaze", data_root / "test/dehaze/sots_clean", {}),
             ("derain", "derain", data_root / "test/derain/rain100L", {})]

    for tag, rel in CKPTS.items():
        ck = torch.load(Path(REPO) / rel, map_location="cpu", weights_only=False)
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
                    row = {"name": name,
                           "psnr_raw": psnr_fn(pred, cl, ADAIR_DEFAULT),
                           "b": float(r.mean())}
                    for k in (32, 64, 128):
                        row[f"psnr_lf{k}"] = psnr_fn(pred + smooth_field(r, k), cl,
                                                     ADAIR_DEFAULT)
                        row[f"lffrac{k}"] = float((smooth_field(r, k) ** 2).sum()
                                                  / (r ** 2).sum())
                    rows.append(row)
            out["rows"][f"{tag}|{sname}"] = rows
            arr = lambda k: np.array([q[k] for q in rows])  # noqa: E731
            print(f"{tag:<16}{sname:<8} raw={arr('psnr_raw').mean():.4f} "
                  f"lf128={arr('psnr_lf128').mean():.4f} "
                  f"lf64={arr('psnr_lf64').mean():.4f} "
                  f"lf32={arr('psnr_lf32').mean():.4f} "
                  f"frac64={arr('lffrac64').mean():.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    with open("/tmp/dehazediag_lowfreq.json", "w") as f:
        json.dump(out, f)

    print("\nCROSS-SEED SD BY METRIC")
    for arm, tags in (("S11-W24-KD", ["S11-W24-KD_s0", "S11-W24-KD_s1", "S11-W24-KD_s2"]),
                      ("B0V3", ["B0V3_s0", "B0V3_s1", "B0V3_s2"])):
        for sname in ("dehaze", "derain"):
            line = f"  {arm:<12}{sname:<8}"
            for m in ("psnr_raw", "psnr_lf128", "psnr_lf64", "psnr_lf32"):
                v = np.array([np.mean([q[m] for q in out["rows"][f"{t}|{sname}"]])
                              for t in tags])
                line += f"  {m}: mean {v.mean():7.4f} SD {v.std(ddof=1):.4f}"
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
