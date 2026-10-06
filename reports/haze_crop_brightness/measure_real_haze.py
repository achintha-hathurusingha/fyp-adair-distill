"""Real haze: O-HAZE (45) and NH-HAZE (55), full images, PSNR and darkness.

Usage: measure_real_haze.py --models AdaIR,S11,S41,S48,S54  (appends to
results_real_haze.jsonl, skipping model/set pairs already present).
darkness = mean(target - output) on the 0-255 scale (+ = output darker).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag import CKPTS, REPO, load_model, measures  # noqa: E402
from src.data.datasets import PairedTestDataset  # noqa: E402
from src.models.teacher_wrapper import load_teacher  # noqa: E402

SETS = {"O-HAZE": REPO / "data/test/dehaze/ohaze", "NH-HAZE": REPO / "data/test/dehaze/nhhaze"}


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="AdaIR,S11,S41,S48,S54")
    p.add_argument("--extra", nargs="*", default=[], help="NAME=checkpoint path for non-final runs")
    p.add_argument("--mem-frac", type=float, default=0.3)
    a = p.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(a.mem_frac, device=device)
    out = HERE / "results_real_haze.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["set"]))
    extra = dict(e.split("=", 1) for e in a.extra)
    names = a.models.split(",") + list(extra)
    with out.open("a") as fh:
        for name in names:
            if all((name, s) in done for s in SETS):
                continue
            if name == "AdaIR":
                model = load_teacher(REPO / "weights_stable/models/adair3d.ckpt", device=device)
            elif name in extra:
                CKPTS[name] = Path(extra[name])
                model = load_model(Path(extra[name]), device)
            else:
                model = load_model(CKPTS[name], device)
            for sname, root in SETS.items():
                if (name, sname) in done:
                    continue
                for img, deg, gt in PairedTestDataset(root, task="dehaze"):
                    pred = model(deg[None].to(device))[0]
                    fh.write(json.dumps({"model": name, "set": sname, "image": img,
                                         **measures(pred, gt.to(device))}) + "\n")
                fh.flush()
            del model
            torch.cuda.empty_cache()
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    print(f"{'model':8s} " + " ".join(f"{s:>22s}" for s in SETS))
    for name in dict.fromkeys(r["model"] for r in rows):
        cells = []
        for s in SETS:
            rs = [r for r in rows if r["model"] == name and r["set"] == s]
            cells.append(f"{np.mean([r['psnr'] for r in rs]):6.2f} dB ({np.mean([r['dark'] for r in rs]):+6.1f})")
        print(f"{name:8s} " + " ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
