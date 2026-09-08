"""routing_ablate3.py -- the task-identity control.

static_task_nm shows what a CONTENT-INDEPENDENT but TASK-CONDITIONAL routing
matrix is worth. On its own that is not evidence that the task identity matters:
any of the three mean matrices might do equally well. So run the same condition
with the WRONG task's mean matrix (a fixed derangement) and take the difference.

  static_wrong     denoise<-derain, derain<-dehaze, dehaze<-denoise
  static_wrong_nm  same, with per-channel norm matching

If static_task_nm - static_wrong_nm is large, the routing matrices are
task-specific in a causally load-bearing way, and a task-selected static mixing
matrix is a buildable block. If the two are equal, the mean matrices are
interchangeable and the task-conditioning is cosmetic.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/third_party/AdaIR")

import torch
import yaml
import net.model as M

import routing_ablate as RA
import routing_ablate2 as RA2

WRONG = {"denoise": "derain", "derain": "dehaze", "dehaze": "denoise"}
_orig_transform = RA._transform


def _transform(A, mode, name):
    if mode in ("static_wrong",):
        key = WRONG[RA.STATE["task"]]
        return RA.MEAN_A[key][name].to(A.device, A.dtype).unsqueeze(0).expand_as(A)
    return _orig_transform(A, mode, name)


RA._transform = _transform

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="static_wrong_nm,static_wrong")
    ap.add_argument("--out", default="/tmp/routing_ablate_wrong_results.json")
    ap.add_argument("--meanA", default="/tmp/routing_meanA.pt")
    args = ap.parse_args()

    paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
    data_root = Path(paths["data_root"])
    teacher = RA.make_teacher()
    M.Attention.forward = RA2._attn_forward_nm
    RA.MEAN_A.update(torch.load(args.meanA))
    print("teacher:", teacher, "| wrong-task map:", WRONG, flush=True)

    out_path = Path(args.out)
    allres = json.loads(out_path.read_text()) if out_path.exists() else {}
    for mode in args.modes.split(","):
        print("== %s ==" % mode, flush=True)
        allres[mode] = RA.run_condition(teacher, data_root, mode, magrec=True)
        out_path.write_text(json.dumps(allres, indent=1))
    print("wrote", out_path)
