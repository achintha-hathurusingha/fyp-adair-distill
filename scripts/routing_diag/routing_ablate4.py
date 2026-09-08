"""routing_ablate4.py -- STAGE-WISE routing ablation.

The whole-network conditions patch 44 MDTA modules at once, so a large drop
could in principle be 44 small compounding perturbations of a brittle frozen
network rather than the loss of one load-bearing mechanism. This ablates ONE
STAGE at a time (identity_nm: routing removed, per-channel magnitude preserved)
and leaves the other 43-ish modules untouched.

Scored on derain/rain100L (100 images, full) and denoise/bsd68 sigma=25
(68 images, full). dehaze is omitted here only for wall-clock; the whole-network
conditions cover it.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/third_party/AdaIR")

import torch
import yaml
import net.model as M

import routing_ablate as RA
import routing_ablate2 as RA2
from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT

STAGES = ["encoder_level1", "encoder_level2", "encoder_level3", "latent",
          "decoder_level3", "decoder_level2", "decoder_level1", "refinement"]
ACTIVE = {"stage": None}
_orig_transform = RA._transform


def _transform(A, mode, name):
    st = ACTIVE["stage"]
    if st is not None and not name.startswith(st + "."):
        return A                      # this module is NOT ablated
    return _orig_transform(A, mode, name)


RA._transform = _transform

SPECS = [("denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename"), "denoise_s25"),
         ("derain", "test/derain/rain100L", {}, "derain")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="identity_nm")
    ap.add_argument("--out", default="/tmp/routing_stagewise.json")
    args = ap.parse_args()

    paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
    data_root = Path(paths["data_root"])
    teacher = RA.make_teacher()
    M.Attention.forward = RA2._attn_forward_nm
    n_by_stage = {}
    for nm, m in teacher.net.named_modules():
        if isinstance(m, M.Attention):
            for s in STAGES:
                if nm.startswith(s + "."):
                    n_by_stage[s] = n_by_stage.get(s, 0) + 1
    print("modules per stage:", n_by_stage, flush=True)

    out = {"mode": args.mode, "modules_per_stage": n_by_stage, "stages": {}}
    for stage in [None] + STAGES:
        ACTIVE["stage"] = stage
        RA.STATE["mode"] = "full" if stage is None else args.mode
        RA.STATE["magrec"] = None
        key = "FULL_baseline" if stage is None else stage
        row = {}
        for task, rel, kw, label in SPECS:
            RA.STATE["task"] = task
            ds = build_dataset(task, data_root / rel, **kw)
            r = evaluate(lambda x: teacher(x), iter(ds), name=key + "/" + label,
                         config=ADAIR_DEFAULT, device=RA.DEV, keep_per_image=False)
            row[label] = r.psnr
        out["stages"][key] = row
        print("  %-16s denoise_s25=%8.4f derain=%8.4f" % (key, row["denoise_s25"], row["derain"]),
              flush=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)
