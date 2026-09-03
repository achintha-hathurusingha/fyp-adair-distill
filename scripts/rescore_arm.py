"""Re-score one finished arm's last.pth on the CLEAN eval sets.

Mirrors scripts/rescore_clean.py exactly -- last.pth (final weights), raw ck["model"]
(not EMA), Trainer.validate() on bsd68 / rain100L / sots_clean -- so results are directly
comparable to reports/clean_eval_rescore.json.

Usage:  python scripts/rescore_arm.py <run_dir_glob> [label]
   e.g. python scripts/rescore_arm.py "runs/b0v3_s2/*/*" "B0V3 seed2"
"""
import glob
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch
from src.train.train import build_model
from src.train.trainer import Trainer
from src.utils.config import load_paths

REPO_ROOT = Path("/home/minura/fyp-adair-distill")
CLEAN = {"denoise": "test/denoise/bsd68",
         "derain": "test/derain/rain100L",
         "dehaze": "test/dehaze/sots_clean"}
OUT = REPO_ROOT / "reports" / "arm_rescores.json"


def score(ckpt_path, val_tasks, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    run_dir = Path(tempfile.mkdtemp())
    try:
        t = Trainer(model, loader=None, cfg={}, run_dir=run_dir, device=device,
                    val_tasks=val_tasks)
        return t.validate(), ck.get("iteration")
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def main():
    pat = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else pat
    cks = sorted(glob.glob(os.path.join(pat, "last.pth")), key=os.path.getmtime)
    if not cks:
        raise SystemExit(f"no last.pth under {pat}")
    ck = cks[-1]

    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    val_tasks = {}
    for task, rel in CLEAN.items():
        p = data_root / rel
        if not p.exists():
            raise SystemExit(f"missing eval set: {p}")
        val_tasks[task] = p

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  arm      : {label}")
    print(f"  ckpt     : {ck}")
    m, it = score(ck, val_tasks, device)
    print(f"  iteration: {it}")
    print(f"  CLEAN    : dn {m['psnr_denoise']:.3f}  dr {m['psnr_derain']:.3f}  "
          f"dh {m['psnr_dehaze']:.3f}  mean {m['psnr']:.3f}")

    rec = {}
    if OUT.exists():
        try:
            rec = json.loads(OUT.read_text())
        except Exception:
            rec = {}
    rec[label] = {"ckpt": ck, "iteration": it,
                  "clean": {k: float(v) for k, v in m.items()
                            if isinstance(v, (int, float))}}
    OUT.write_text(json.dumps(rec, indent=2))
    print(f"  written  : {OUT}")


if __name__ == "__main__":
    main()
