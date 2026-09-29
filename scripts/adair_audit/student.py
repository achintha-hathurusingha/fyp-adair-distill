"""Export a trained student and put it on the v79 device.

The students carry their own model config inside the checkpoint, so the architecture is
rebuilt from the artefact rather than from a YAML that may have moved. EMA weights are used
when present, which is what the arms are scored on.

A real degraded crop is saved as the device-parity input, so the numbers this produces are
comparable with the block probes and with the CPU reference on the same tensor.
"""
from __future__ import annotations

import argparse
import contextlib
import time
import traceback

import numpy as np
import torch

from .common import OUT, crop, datasets, write_json

STUDENTS = {
    "s11_w24_kd": "/home/minura/FYP/Workspace/Minura/Distilled-AdaIR/runs/s11_w24_kd/"
                  "S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
    "s31_pafb": "/home/minura/FYP/Workspace/Minura/Distilled-AdaIR/runs/s31_pafb/"
                "S31-PAFB/S31-PAFB_seed0_20260917_235326/last.pth",
}


def load_student(path, device="cpu", weights="ema"):
    """Rebuild a student from its own embedded config and load one weight set.

    `weights="ema"` is what every arm is scored on. It raises if the checkpoint has
    no EMA rather than silently falling back to raw weights -- a silent fallback
    would score a different model under the same name.
    """
    from src.train.train import build_model
    if weights not in ("ema", "model"):
        raise ValueError(f"weights must be 'ema' or 'model', got {weights!r}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model({"model": dict(ck["config"]["model"])})
    if not ck.get(weights):
        raise KeyError(f"{path} has no {weights!r} weights (keys: {sorted(ck)})")
    state = ck[weights]
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"partial load: {incompatible}")
    return model.eval().requires_grad_(False).to(device), ck


def reference_input():
    """One deterministic degraded 256 crop, the first haze image of the audit set."""
    name, x, target = next(iter(datasets()["dehaze"]))
    return name, crop(x).unsqueeze(0), crop(target).unsqueeze(0)


def evaluate(name, device="cuda", checkpoint=None, weights="ema"):
    """Score a student on the audit's own protocol, so it is comparable with the teacher.

    The arms' published numbers use the training repo's harness; these use the identical
    crops, noise convention and metric code as this report's teacher tables. The two are
    not interchangeable, which is why this exists.
    """
    from src.eval.metrics import psnr_ssim
    checkpoint = checkpoint or STUDENTS[name]
    model, ck = load_student(checkpoint, device, weights)
    rows, summary = [], {}
    for task, ds in datasets().items():
        for i, (image, x, target) in enumerate(ds):
            x, target = crop(x).unsqueeze(0).to(device), crop(target).unsqueeze(0)
            with torch.no_grad():
                y = model(x)
            psnr, ssim = psnr_ssim(y[0].cpu().numpy(), target[0].numpy())
            rows.append(dict(task=task, name=image, psnr=float(psnr), ssim=float(ssim)))
        vals = [r for r in rows if r["task"] == task]
        summary[task] = dict(n=len(vals),
                             psnr=float(np.mean([r["psnr"] for r in vals])),
                             ssim=float(np.mean([r["ssim"] for r in vals])))
        print(task, summary[task], flush=True)
    write_json(OUT / f"student_eval_{name}.json",
               dict(student=name, checkpoint=str(checkpoint), weights_used=weights,
                    iteration=ck["iteration"],
                    parameters=sum(q.numel() for q in model.parameters()),
                    weights="ema" if ck.get("ema") else "model", rows=rows, summary=summary,
                    protocol="256 centre crops; filename-seeded uint8 noise; RGB clipped "
                             "PSNR/SSIM -- identical to scripts/adair_audit/evaluate.py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="a key of STUDENTS, or any [a-z0-9_]+ name with --checkpoint")
    ap.add_argument("--checkpoint", help="score/export this checkpoint instead of STUDENTS[name]")
    ap.add_argument("--weights", choices=("ema", "model"), default="ema")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--evaluate", action="store_true",
                    help="score on the audit protocol (GPU) and exit")
    args = ap.parse_args()
    import re
    if args.checkpoint is None and args.name not in STUDENTS:
        ap.error(f"unknown student {args.name!r}; pass --checkpoint or use one of {sorted(STUDENTS)}")
    if not re.fullmatch(r"[a-z0-9_]+", args.name):
        ap.error("name must match [a-z0-9_]+ (it becomes a file name and an AI Hub job name)")
    checkpoint = args.checkpoint or STUDENTS[args.name]
    if args.evaluate:
        evaluate(args.name, checkpoint=checkpoint, weights=args.weights)
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)
    dest = OUT / "export" / f"student_{args.name}"
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(student=args.name, checkpoint=str(checkpoint), weights_used=args.weights,
                  shape=[1, 3, 256, 256], torch=torch.__version__, status="started")
    start = time.monotonic()
    with open(dest / "log.txt", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            model, ck = load_student(checkpoint, weights=args.weights)
            result.update(iteration=ck["iteration"], best_psnr=ck["best_psnr"],
                          parameters=sum(p.numel() for p in model.parameters()),
                          weights="ema" if ck.get("ema") else "model")
            image_name, x, target = reference_input()
            with torch.no_grad():
                y = model(x)
            from src.eval.metrics import psnr_ssim
            psnr, ssim = psnr_ssim(y[0].numpy(), target[0].numpy())
            result.update(reference_image=image_name, reference_psnr=float(psnr),
                          reference_ssim=float(ssim))
            torch.onnx.export(model, x, str(dest / "model.onnx"), input_names=["image"],
                              output_names=["restored"], opset_version=17, dynamo=False)
            import onnx
            onnx.checker.check_model(str(dest / "model.onnx"))
            # hub.collect() reads this for the on-device parity comparison.
            probes = OUT / "probes"
            probes.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(probes / f"student_{args.name}.npz",
                                input_image=x.numpy(), output=y.numpy())
            result.update(status="exported", artifact=str(dest / "model.onnx"))
        except Exception as exc:
            result.update(status="failed", stage="export", exception=type(exc).__name__,
                          error=str(exc))
            traceback.print_exc()
    result["seconds"] = time.monotonic() - start
    write_json(dest / "result.json", result)
    print(args.name, result["status"], result.get("reference_psnr", ""),
          result.get("error", "")[:200], flush=True)
    if args.submit and result["status"] == "exported":
        from .hub import submit
        submit(f"student_{args.name}", result["artifact"])


if __name__ == "__main__":
    main()
