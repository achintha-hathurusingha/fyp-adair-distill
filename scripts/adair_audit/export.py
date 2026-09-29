"""Export exact checkpoint-loaded models; preserve complete failure logs.

Run with --arm released_original first. No diagnostic substitutions are made.
"""
from __future__ import annotations

import argparse
import contextlib
import time
import traceback

import torch

from .common import ARMS, OUT, load_model, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, default="released_original")
    ap.add_argument("--route", choices=("legacy", "dynamo", "jit"), default="legacy")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    dest = OUT / "export" / f"{args.arm}_{args.route}"
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(arm=args.arm, route=args.route, shape=[1, 3, 256, 256],
                  torch=torch.__version__, status="started")
    start = time.monotonic()
    with open(dest / "log.txt", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            model = load_model(args.arm, "cpu")
            x = torch.rand(1, 3, 256, 256)
            if args.route == "jit":
                graph = torch.jit.trace(model, x, check_trace=True)
                graph.save(str(dest / "model.pt"))
                result["trace_max_abs_error"] = float((graph(x) - model(x)).abs().max())
                result["artifact"] = str(dest / "model.pt")
                # Data-dependent Python slicing may specialize: this is a
                # traced route, not evidence of general input-dependent parity.
                result["caveat"] = "Inspect trace warnings and data-dependent mask specialization."
            else:
                result["opset"] = 18 if args.route == "dynamo" else 17
                torch.onnx.export(model, x, str(dest / "model.onnx"),
                                  input_names=["image"], output_names=["restored"],
                                  opset_version=result["opset"], dynamo=args.route == "dynamo")
                import onnx
                onnx.checker.check_model(str(dest / "model.onnx"))
                result["artifact"] = str(dest / "model.onnx")
            result["status"] = "exported"
        except Exception as exc:
            result.update(status="failed", stage="export", exception=type(exc).__name__, error=str(exc))
            traceback.print_exc()
    result["seconds"] = time.monotonic() - start
    write_json(dest / "result.json", result)
    print(args.arm, args.route, result["status"], result.get("error", "")[:220], flush=True)


if __name__ == "__main__":
    main()
