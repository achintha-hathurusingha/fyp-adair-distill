"""Altered-graph diagnostic: reveal failures the Fourier path currently hides.

Every whole-model route stops at the frequency split, so nothing downstream of it has
ever been offered to the compiler. This script replaces `FreModule.fft` with a fixed
spatial low/high decomposition of the same shapes and dtypes, then repeats the export
and AI Hub submission.

The substitution is an APPROXIMATION, not an equivalent transform: a fixed average-pool
low pass is not a learned spectral mask, and no claim of numerical agreement with AdaIR
is made or implied. Its only purpose is to answer one question -- once the Fourier path
is gone, does the rest of AdaIR compile and run entirely on v79? A success here says
nothing about deploying the original or the corrected teacher.
"""
from __future__ import annotations

import argparse
import contextlib
import time
import traceback

import torch
import torch.nn.functional as F

from .common import OUT, load_model, write_json

FACTOR = 4  # fixed, arbitrary; chosen once and never tuned against a result


def make_static_split(module, factor=FACTOR):
    """Stand-in for one FreModule.fft: keeps its learned conv1, drops mask and FFT."""
    def static_split(x, n=128):
        x = module.conv1(x)           # same projection the original applies first
        h, w = x.shape[-2:]
        low = F.interpolate(F.avg_pool2d(x, factor, factor), size=(h, w),
                            mode="bilinear", align_corners=False)
        # The original returns magnitudes after IFFT, so both branches are non-negative.
        return (x - low).abs(), low.abs()
    return static_split


def altered_model(arm="released_original", device="cpu"):
    model = load_model(arm, device)   # also puts the AdaIR checkout on sys.path
    from net.model import FreModule
    replaced = []
    for name, module in model.named_modules():
        if isinstance(module, FreModule):
            module.fft = make_static_split(module)
            replaced.append(name)
    return model, replaced


def evaluate(limit=0):
    """Paired quality cost of the substitution on the released weights, no retraining."""
    import numpy as np
    from src.eval.metrics import psnr_ssim
    from .common import crop, datasets
    original = load_model("released_original", "cuda")
    altered, replaced = altered_model("released_original", "cuda")
    summary, rows = {}, []
    for task, ds in datasets().items():
        for i, (name, x, target) in enumerate(ds):
            if limit and i >= limit:
                break
            x, target = crop(x).unsqueeze(0).cuda(), crop(target).unsqueeze(0)
            with torch.no_grad():
                a, b = original(x), altered(x)
            po, so = psnr_ssim(a[0].cpu().numpy(), target[0].numpy())
            pa, sa = psnr_ssim(b[0].cpu().numpy(), target[0].numpy())
            rows.append(dict(task=task, name=name, original_psnr=float(po), altered_psnr=float(pa),
                             original_ssim=float(so), altered_ssim=float(sa),
                             output_max_delta=float((a - b).abs().max())))
        d = np.array([r["altered_psnr"] - r["original_psnr"] for r in rows if r["task"] == task])
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        summary[task] = dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                             ci_low=float(d.mean()-1.96*se), ci_high=float(d.mean()+1.96*se),
                             max_abs=float(np.abs(d).max()))
        print(task, summary[task], flush=True)
    write_json(OUT / "substitution_quality.json",
               dict(replaced=replaced, substitution=f"fixed avg-pool/{FACTOR} low pass, no retraining",
                    weights="released_original", rows=rows, summary=summary,
                    protocol="256 centre crops, identical inputs, same metric conventions as the main evaluation"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=("legacy", "jit"), default="jit")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--evaluate", action="store_true", help="paired quality cost, then exit")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.evaluate:
        evaluate(args.limit)
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)
    dest = OUT / "export" / f"altered_static_split_{args.route}"
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(arm="released_original", route=args.route, shape=[1, 3, 256, 256],
                  torch=torch.__version__, status="started",
                  altered=True, substitution=f"conv1 kept; mask and FFT replaced by fixed avg-pool/{FACTOR} low pass, high = |x - low|",
                  disclaimer="Altered graph. Not AdaIR. Cannot establish original-model deployability.")
    start = time.monotonic()
    with open(dest / "log.txt", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            model, replaced = altered_model()
            result["replaced_modules"] = replaced
            x = torch.rand(1, 3, 256, 256)
            with torch.no_grad():
                reference = model(x)
            result["output_shape"] = list(reference.shape)
            result["output_finite"] = bool(torch.isfinite(reference).all())
            if args.route == "jit":
                graph = torch.jit.trace(model, x, check_trace=True)
                graph.save(str(dest / "model.pt"))
                result["trace_max_abs_error"] = float((graph(x) - reference).abs().max())
                result["artifact"] = str(dest / "model.pt")
            else:
                result["opset"] = 17
                torch.onnx.export(model, x, str(dest / "model.onnx"), input_names=["image"],
                                  output_names=["restored"], opset_version=17, dynamo=False)
                import onnx
                onnx.checker.check_model(str(dest / "model.onnx"))
                result["artifact"] = str(dest / "model.onnx")
            result["status"] = "exported"
        except Exception as exc:
            result.update(status="failed", stage="export", exception=type(exc).__name__, error=str(exc))
            traceback.print_exc()
    result["seconds"] = time.monotonic() - start
    write_json(dest / "result.json", result)
    print("altered_static_split", args.route, result["status"], result.get("error", "")[:200], flush=True)
    if args.submit and result["status"] == "exported":
        from .hub import submit
        submit(f"altered_static_split_{args.route}", result["artifact"],
               [1, 3, 256, 256] if args.route == "jit" else None)


if __name__ == "__main__":
    main()
