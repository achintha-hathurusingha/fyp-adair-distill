"""Four-way paired evaluation and complete traces; never trains a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch

from src.eval.metrics import psnr_ssim
from .common import ARMS, OUT, crop, datasets, load_model, provenance, write_json
from .trace import Capture, disable_branch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="0 evaluates every image")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    provenance()
    samples, manifest = [], []
    for task, ds in datasets().items():
        for i, (name, x, target) in enumerate(ds):
            if args.limit and i >= args.limit:
                break
            x, target = crop(x).unsqueeze(0), crop(target).unsqueeze(0)
            samples.append((task, i, name, x, target))
            manifest.append(dict(task=task, name=name, index=i, shape=list(x.shape),
                input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                target_sha256=hashlib.sha256(target.numpy().tobytes()).hexdigest()))
    write_json(OUT / "evaluation_manifest.json", manifest)
    for arm in args.arms:
        start = time.monotonic()
        model = load_model(arm)
        rows, trace_results = [], []
        for task, i, name, x, target in samples:
            x = x.cuda()
            with torch.no_grad():
                out = model(x)
                psnr, ssim = psnr_ssim(out[0].cpu().numpy(), target[0].numpy())
                row = dict(task=task, name=name, psnr=float(psnr), ssim=float(ssim))
                with disable_branch(model):
                    ablated = model(x)
                p, s = psnr_ssim(ablated[0].cpu().numpy(), target[0].numpy())
                row.update(branch_ablated_psnr=float(p), branch_ablated_ssim=float(s),
                           branch_output_max_delta=float((out - ablated).abs().max()))
                if i < 2 and task in ("denoise25", "derain", "dehaze"):
                    path = OUT / "traces" / arm / f"{task}_{name}"
                    if args.trace:
                        completed = path / "verified.json"
                        if completed.exists():
                            trace_results.append(json.loads(completed.read_text()))
                        else:
                            with Capture(model, path) as capture:
                                traced = model(x)
                            delta = float((out - traced).abs().max())
                            assert delta <= 1e-6, (arm, task, delta)
                            assert float((out - model(x)).abs().max()) <= 1e-6
                            record = dict(task=task, name=name, max_error=delta,
                                          modules=len(capture.records), frequency=capture.frequency)
                            write_json(completed, record)
                            trace_results.append(record)
                    path.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path / "images.npz", degraded=x.cpu().numpy(),
                                        target=target.numpy(), restored=out.cpu().numpy(),
                                        branch_ablated=ablated.cpu().numpy())
                rows.append(row)
            if i % 25 == 0:
                print(arm, task, i, f"{psnr:.3f}", flush=True)
        summary = {task: {key: float(np.mean([r[key] for r in rows if r["task"] == task]))
                         for key in ("psnr", "ssim", "branch_ablated_psnr", "branch_ablated_ssim")}
                   for task in sorted({r["task"] for r in rows})}
        write_json(OUT / f"evaluation_{arm}.json", dict(arm=arm, rows=rows, summary=summary,
                   traces=trace_results, seconds=time.monotonic()-start,
                   protocol="256 centre crops; filename-seeded uint8 noise; RGB clipped PSNR/SSIM"))
        del model
        torch.cuda.empty_cache()
        print(arm, summary, flush=True)


if __name__ == "__main__":
    main()
