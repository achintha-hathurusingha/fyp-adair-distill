"""dehazediag_grad.py -- reproduce the per-task gradient norms at source, and test
whether the dehaze gradient's magnitude is the GLOBAL-OFFSET component.

For each task, gradient of the GT Charbonnier loss w.r.t. all parameters is taken
under two targets:
  (a) the real clean target
  (b) a DC-MATCHED target: clean - mean(clean - pred), i.e. the same target with the
      global offset already satisfied. Whatever gradient survives is NOT the global
      constant.

Also reports the per-module-group breakdown. Writes ONLY /tmp/dehazediag_grad.json.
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

from src.data.build import MultiTaskTrainDataset, resolve_task_sources
from src.train.train import build_model
from src.utils.config import REPO_ROOT, load_paths

CK = "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"
NB, BS = 20, 5
GROUPS = ["intro", "encoders", "resample", "downs", "ups", "middle", "strip",
          "decoders", "ending", "streak", "dcp"]


def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps ** 2).mean()


def group_of(pname: str) -> str:
    for g in GROUPS:
        if pname.startswith(g) or f".{g}" in pname or g in pname.split(".")[0]:
            return g
    return "other"


def main() -> int:
    torch.set_num_threads(4)
    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(Path(REPO) / CK, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(ck["model"], strict=True), None
    model.eval().to(device)

    sources = resolve_task_sources(cfg["data"]["tasks"], data_root)
    ds = MultiTaskTrainDataset(sources, sigmas=tuple(cfg["data"]["sigmas"]),
                               patch_size=cfg["data"]["patch_size"], base_seed=0,
                               cache_images=False,
                               length=cfg["schedule"]["total_iters"]
                               * cfg["train"]["accum_steps"]
                               * cfg["data"]["batch_size"])
    ranges = ds.task_ranges()
    print("stream_length", ds.stream_length, "items per task",
          {k: len(v) for k, v in ds.items.items()}, flush=True)

    rng = np.random.default_rng(12345)
    out = {"per_task": {}, "note": "GT Charbonnier only, eval() mode, patch "
           f"{cfg['data']['patch_size']}, {NB} batches x {BS} images"}
    for task, rg in ranges.items():
        norms_a, norms_b, gshare = [], [], {}
        t0 = time.time()
        for _ in range(NB):
            idx = rng.integers(rg.start, rg.stop, size=BS)
            deg = torch.stack([ds[int(i)][0] for i in idx]).to(device)
            cl = torch.stack([ds[int(i)][1] for i in idx]).to(device)
            for tag, norms in (("real", norms_a), ("dcmatched", norms_b)):
                model.zero_grad(set_to_none=True)
                pred = model(deg)
                if tag == "real":
                    tgt = cl
                else:
                    off = (cl - pred).mean(dim=(1, 2, 3), keepdim=True).detach()
                    tgt = cl - off
                loss = charbonnier(pred, tgt)
                loss.backward()
                tot = 0.0
                for n, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    v = float((p.grad ** 2).sum())
                    tot += v
                    if tag == "real":
                        gshare[group_of(n)] = gshare.get(group_of(n), 0.0) + v
                norms.append(tot ** 0.5)
        a, b = np.array(norms_a), np.array(norms_b)
        tot = sum(gshare.values())
        out["per_task"][task] = {
            "grad_norm_mean": float(a.mean()), "grad_norm_sd": float(a.std(ddof=1)),
            "grad_norm_cv": float(a.std(ddof=1) / a.mean()),
            "dcmatched_mean": float(b.mean()), "dcmatched_sd": float(b.std(ddof=1)),
            "dcmatched_cv": float(b.std(ddof=1) / b.mean()),
            "group_share": {k: v / tot for k, v in sorted(gshare.items(),
                                                          key=lambda kv: -kv[1])},
        }
        print(f"{task:<9} real {a.mean():.5f} +/- {a.std(ddof=1):.5f} "
              f"(CV {a.std(ddof=1)/a.mean():.3f})   "
              f"DC-matched {b.mean():.5f} +/- {b.std(ddof=1):.5f} "
              f"(CV {b.std(ddof=1)/b.mean():.3f})   "
              f"reduction {1-b.mean()/a.mean():.3f}  ({time.time()-t0:.0f}s)",
              flush=True)
        print("   group energy share:", {k: round(v, 3) for k, v in
                                         out["per_task"][task]["group_share"].items()},
              flush=True)

    with open("/tmp/dehazediag_grad.json", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote /tmp/dehazediag_grad.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
