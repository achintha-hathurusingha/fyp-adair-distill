"""Evaluate any AdaIR teacher checkpoint on this report's protocol.

Himeth's fine-tuning study produced 18 arms; only one of them (`C_full_soft`) was ever
promoted to `weights_stable/adair3d_freqfix.pt` and measured here. This scores any of
them on the identical crops and metric code used for the released teacher, so
"is there a frequency-fixed teacher that beats the original" can be answered rather
than assumed. The mask mode is read from the checkpoint's own metadata.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.models.adair_freq_fix import apply_freq_fix
from src.models.teacher_wrapper import FrozenTeacher
from src.eval.metrics import psnr_ssim
from .common import OUT, crop, datasets, write_json

ARM_ROOT = Path("/home/minura/FYP/Workspace/Himeth/AdaIR/runs/finetune")


HIMETH_FINETUNE = Path("/home/minura/FYP/Workspace/Himeth/AdaIR/finetune")


def load_arm(path, device="cuda"):
    meta = torch.load(path, map_location="cpu", weights_only=False)
    if int(meta.get("bands", 2)) != 2 or bool(meta.get("drop_hl", False)):
        return _load_multiband(path, meta, device)
    mode = str(meta.get("mode", "upstream"))
    tau = float(meta.get("tau", 0.05))
    teacher = FrozenTeacher(path, device=device)
    from net.model import FreModule
    if mode == "upstream":
        for m in teacher.net.modules():          # restore the real upstream method
            if isinstance(m, FreModule) and "fft" in m.__dict__:
                del m.fft
                for key in ("_freqfix_mode", "_freqfix_tau", "_freqfix_last"):
                    m.__dict__.pop(key, None)
    else:
        apply_freq_fix(teacher.net, mode=mode, tau=tau)
    return teacher.net, dict(mode=mode, tau=tau, iter=meta.get("iter"))


def _load_multiband(path, meta, device):
    """Multi-band AFLB arms (bands != 2 or drop_hl) change the architecture, so the
    stock AdaIR loader cannot hold them. Use the author's own loader, imported
    read-only: it reads the band count from the checkpoint and raises if the file
    carries modules the configuration does not define, so a mismatch cannot pass
    silently. Its base `net/model.py` is byte-identical to this repo's
    (sha256 0c3174dd...), so the comparison with stock arms is like-for-like.
    """
    import sys
    if str(HIMETH_FINETUNE) not in sys.path:
        sys.path.insert(0, str(HIMETH_FINETUNE))
    from freq_fix_multi import load_teacher_multi
    net = load_teacher_multi(str(path), device=device, verbose=False)
    return net, dict(mode=str(meta.get("mode", "soft")), tau=float(meta.get("tau", 0.05)),
                     iter=meta.get("iter"), bands=int(meta.get("bands", 2)),
                     drop_hl=bool(meta.get("drop_hl", False)))


def evaluate(name, path, device="cuda"):
    model, meta = load_arm(path, device)
    rows, summary = [], {}
    for task, ds in datasets().items():
        vals = []
        for image, x, target in ds:
            x, target = crop(x).unsqueeze(0).to(device), crop(target).unsqueeze(0)
            with torch.no_grad():
                y = model(x)
            p, s = psnr_ssim(y[0].cpu().numpy(), target[0].numpy())
            vals.append(dict(task=task, name=image, psnr=float(p), ssim=float(s)))
        rows += vals
        summary[task] = dict(n=len(vals), psnr=float(np.mean([v["psnr"] for v in vals])),
                             ssim=float(np.mean([v["ssim"] for v in vals])))
        print(f"  {task:10s} {summary[task]['psnr']:.4f}", flush=True)
    write_json(OUT / f"teacher_eval_{name}.json",
               dict(arm=name, checkpoint=str(path), meta=meta, rows=rows, summary=summary,
                    protocol="identical to scripts/adair_audit/evaluate.py"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="arm directory names under the finetune root")
    args = ap.parse_args()
    torch.manual_seed(0)
    for arm in args.arms:
        path = ARM_ROOT / arm / "final.pt"
        if not path.exists():
            print(f"{arm}: no final.pt", flush=True)
            continue
        print(f"== {arm}", flush=True)
        evaluate(arm, path)


if __name__ == "__main__":
    main()
