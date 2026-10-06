"""Falsification oracle for PLDB (DESIGN.md): how much of S48's remaining error is a 2x2 / 4x4 block-constant correction?

For each image: r = clean - S48(degraded); P_k r = nearest_up(avgpool_k(r)). Oracle output = clamp(out + P_k r).
If even a perfect block-constant correction recovers little derain error, PLDB's restricted path cannot help much.
Reports PSNR before/after, the share of error energy in the block-mean range, and streak-mask MSE (derain).
Run from the repo root: PYTHONPATH=. python reports/decoder_block/oracle_blockmean.py
"""
import json, sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_decoder as dd  # same checkpoint, EMA weights and datasets as the diagnosis

OUT = Path("reports/decoder_block/oracle_results.json")


def psnr(a, b):
    return float(10 * torch.log10(1.0 / F.mse_loss(a, b)))


def P(r, k):
    h, w = r.shape[-2] // k * k, r.shape[-1] // k * k
    r = r[..., :h, :w]
    return F.interpolate(F.avg_pool2d(r, k), scale_factor=k, mode="nearest"), (h, w)


@torch.no_grad()
def main():
    device = dd.select_device()
    model, ck, src = dd.load_student(device)
    res = {"checkpoint_iteration": ck.get("iteration"), "weights": src, "tasks": {}}
    for task in ("denoise", "derain", "dehaze"):
        acc = {"n": 0, "psnr": 0.0, "k2": 0.0, "k4": 0.0, "share2": 0.0, "share4": 0.0,
               "streak_mse": 0.0, "streak_mse_k2": 0.0, "streak_mse_k4": 0.0}
        for _, degraded, clean in dd.dataset(task):
            x = degraded[None].to(device); y = clean[None].to(device)
            out = model(x).clamp(0, 1)
            r = y - out
            row = {}
            for k in (2, 4):
                pr, (h, w) = P(r, k)
                yo, oo = y[..., :h, :w], out[..., :h, :w]
                rk = r[..., :h, :w]
                acc[f"k{k}"] += psnr((oo + pr).clamp(0, 1), yo)
                acc[f"share{k}"] += float((pr ** 2).sum() / (rk ** 2).sum().clamp_min(1e-12))
                row[k] = (oo + pr, h, w)
            acc["psnr"] += psnr(out, y)
            if task == "derain":
                m = ((x - y).abs().amax(1, keepdim=True) > 8 / 255).float()
                m = F.max_pool2d(m, 3, 1, 1)
                acc["streak_mse"] += float(((r ** 2) * m).sum() / (m.sum() * 3).clamp_min(1))
                for k in (2, 4):
                    o2, h, w = row[k]
                    mk = m[..., :h, :w]
                    acc[f"streak_mse_k{k}"] += float((((y[..., :h, :w] - o2.clamp(0, 1)) ** 2) * mk).sum() / (mk.sum() * 3).clamp_min(1))
            acc["n"] += 1
        n = acc.pop("n")
        res["tasks"][task] = {k: round(v / n, 5) for k, v in acc.items() if v or not k.startswith("streak")}
        res["tasks"][task]["n_images"] = n
        print(task, res["tasks"][task], flush=True)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
