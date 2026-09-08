"""dehazediag_affine.py -- DC / affine decomposition of restoration error.

Owned by the dehaze-instability diagnosis agent. Read-only w.r.t. the repo.
Writes ONLY /tmp/dehazediag_affine.json.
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
from src.eval.metrics import ADAIR_DEFAULT, MetricConfig, psnr as psnr_fn
from src.utils.config import REPO_ROOT, load_paths

NOCLIP = MetricConfig(clip=False)

CKPT = (f"{REPO}/runs/s11_w24_kd/S11-W24-KD/"
        "S11-W24-KD_seed0_20260904_010017/last.pth")


def block_mean_energy(r: np.ndarray, k: int) -> float:
    """Fraction of residual energy sitting in kxk block means (low-freq proxy)."""
    h, w, c = r.shape
    hh, ww = (h // k) * k, (w // k) * k
    if hh == 0 or ww == 0:
        return float("nan")
    rr = r[:hh, :ww]
    blocks = rr.reshape(hh // k, k, ww // k, k, c).mean(axis=(1, 3))
    return float((blocks ** 2).sum() * k * k / (rr ** 2).sum())


def analyse(pred: np.ndarray, clean: np.ndarray) -> dict:
    """pred, clean: HWC float64 in [0,1] (unclipped model output)."""
    r = clean - pred                       # residual
    mse_raw = float((r ** 2).mean())
    b = float(r.mean())                    # optimal GLOBAL scalar offset
    # per-channel offsets
    bc = r.reshape(-1, r.shape[-1]).mean(axis=0)
    # least-squares affine a*pred + b2
    x = pred.ravel().astype(np.float64)
    y = clean.ravel().astype(np.float64)
    xm, ym = x.mean(), y.mean()
    vx = float(((x - xm) ** 2).mean())
    a = float((((x - xm) * (y - ym)).mean()) / vx) if vx > 0 else 1.0
    b2 = float(ym - a * xm)

    pred_off = pred + b
    pred_offc = pred + bc[None, None, :]
    pred_aff = a * pred + b2

    out = {
        "psnr_raw": psnr_fn(pred, clean, ADAIR_DEFAULT),
        "psnr_offset": psnr_fn(pred_off, clean, ADAIR_DEFAULT),
        "psnr_offset_perchan": psnr_fn(pred_offc, clean, ADAIR_DEFAULT),
        "psnr_affine": psnr_fn(pred_aff, clean, ADAIR_DEFAULT),
        "psnr_raw_noclip": psnr_fn(pred, clean, NOCLIP),
        "psnr_offset_noclip": psnr_fn(pred_off, clean, NOCLIP),
        "psnr_affine_noclip": psnr_fn(pred_aff, clean, NOCLIP),
        "mse_raw": mse_raw,
        "dc_offset_b": b,
        "dc_frac_of_mse": float(b * b / mse_raw) if mse_raw > 0 else 0.0,
        "affine_a": a,
        "affine_b": b2,
        "chan_offsets": [float(v) for v in bc],
        "mean_pred": float(pred.mean()),
        "mean_clean": float(clean.mean()),
        "std_clean": float(clean.std()),
        "lowfreq_frac_16": block_mean_energy(r, 16),
        "lowfreq_frac_64": block_mean_energy(r, 64),
        "h": int(clean.shape[0]), "w": int(clean.shape[1]),
    }
    return out


def main() -> int:
    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    print(f"ckpt iteration={ck['iteration']}  device={device}", flush=True)
    results: dict = {"ckpt": CKPT, "iteration": ck["iteration"],
                     "device": device, "sets": {}}

    for weights_tag in ("raw", "ema"):
        model = build_model(ck["config"])
        sd = ck["model"] if weights_tag == "raw" else None
        if weights_tag == "ema":
            ema_sd = ck["ema"]
            # EMA state_dict may nest under 'shadow'/'module'; inspect once.
            if not isinstance(ema_sd, dict):
                continue
            keys = list(ema_sd.keys())
            if "shadow" in ema_sd:
                sd = ema_sd["shadow"]
            elif all(k in dict(model.named_parameters()) or
                     k in dict(model.named_buffers()) for k in keys[:5]):
                sd = ema_sd
            else:
                results.setdefault("notes", []).append(
                    f"ema state_dict keys unrecognised: {keys[:5]}")
                continue
        try:
            model.load_state_dict(sd)
        except Exception as e:                        # noqa: BLE001
            results.setdefault("notes", []).append(f"{weights_tag}: {e}")
            continue
        model.eval().to(device)

        specs = [("dehaze", "dehaze", data_root / "test/dehaze/sots_clean", {}),
                 ("derain", "derain", data_root / "test/derain/rain100L", {}),
                 ("denoise_s15", "denoise", data_root / "test/denoise/bsd68",
                  {"sigma": 15, "seed_mode": "filename"}),
                 ("denoise_s25", "denoise", data_root / "test/denoise/bsd68",
                  {"sigma": 25, "seed_mode": "filename"}),
                 ("denoise_s50", "denoise", data_root / "test/denoise/bsd68",
                  {"sigma": 50, "seed_mode": "filename"})]

        for tag, task, root, kw in specs:
            key = f"{weights_tag}:{tag}"
            t0 = time.time()
            ds = build_dataset(task, root, **kw)
            rows = []
            with torch.no_grad():
                for name, deg, clean in iter(ds):
                    out = model(deg.unsqueeze(0).to(device))
                    pred = out[0].detach().float().cpu().numpy().transpose(1, 2, 0)
                    cl = clean.numpy().transpose(1, 2, 0)
                    row = analyse(pred.astype(np.float64), cl.astype(np.float64))
                    row["name"] = name
                    row["mean_input"] = float(deg.numpy().mean())
                    rows.append(row)
            results["sets"][key] = rows
            m = np.array([r["psnr_raw"] for r in rows])
            mo = np.array([r["psnr_offset"] for r in rows])
            ma = np.array([r["psnr_affine"] for r in rows])
            print(f"{key:<22} n={len(rows):4d} raw={m.mean():.4f} "
                  f"off={mo.mean():.4f} aff={ma.mean():.4f} "
                  f"sd_img={m.std(ddof=1):.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    with open("/tmp/dehazediag_affine.json", "w") as f:
        json.dump(results, f)
    print("wrote /tmp/dehazediag_affine.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
