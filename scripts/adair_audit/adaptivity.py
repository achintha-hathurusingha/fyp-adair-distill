"""Does a trained PAFB student actually tell degradations apart?

The block predicts blend weights over its pooling branches from a globally pooled
descriptor. If the network is degradation-aware, those weights should separate by
degradation type by more than they vary between images of the same type. This measures
that ratio directly on the trained checkpoint, and checks whether the denoise weights
track noise severity monotonically.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .common import OUT, crop, datasets, write_json
from .student import STUDENTS, load_student


def collect(name, limit=25, device="cuda"):
    from src.models.pafb import blend_weights
    model, ck = load_student(STUDENTS[name], device)
    rates = {n: m for n, m in model.named_modules() if n.endswith("mining.rate")}
    if not rates:
        raise SystemExit(f"{name} has no PAFB mining heads; nothing to measure")
    captured, hooks = {}, []
    for n, module in rates.items():
        hooks.append(module.register_forward_hook(
            lambda m, i, o, n=n: captured.__setitem__(n, o.detach())))
    per_task = {}
    try:
        for task, ds in datasets().items():
            rows = []
            for i, (_, x, _) in enumerate(ds):
                if i >= limit:
                    break
                with torch.no_grad():
                    model(crop(x).unsqueeze(0).to(device))
                rows.append(np.concatenate([
                    blend_weights(captured[n], "signorm").flatten().cpu().numpy()
                    for n in rates]))
            per_task[task] = np.stack(rows)
    finally:
        for h in hooks:
            h.remove()
    return per_task, list(rates), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="s31_pafb", choices=sorted(STUDENTS))
    ap.add_argument("--limit", type=int, default=25)
    args = ap.parse_args()
    torch.manual_seed(0)
    per_task, heads, ck = collect(args.name, args.limit)
    tasks = list(per_task)
    means = {t: per_task[t].mean(0) for t in tasks}
    between = float(np.stack([means[t] for t in tasks]).std(0).mean())
    within = float(np.mean([per_task[t].std(0).mean() for t in tasks]))
    # Severity response: do the denoise weights move monotonically with sigma?
    sigmas = [15, 25, 50]
    noise = np.stack([means[f"denoise{s}"] for s in sigmas])
    corr = [float(np.corrcoef(sigmas, noise[:, j])[0, 1]) for j in range(noise.shape[1])
            if noise[:, j].std() > 1e-6]
    result = dict(
        student=args.name, iteration=ck["iteration"], heads=heads,
        images_per_task=args.limit, branches=int(noise.shape[1]),
        between_task_sd=between, within_task_sd=within,
        separation_ratio=between / max(within, 1e-12),
        mean_weights={t: means[t].round(6).tolist() for t in tasks},
        severity=dict(
            n_responding_branches=len(corr),
            monotonic_fraction=float(np.mean([abs(c) > 0.99 for c in corr])) if corr else 0.0,
            mean_abs_correlation=float(np.mean(np.abs(corr))) if corr else 0.0),
        note="weights are signorm-normalised blend weights over the pooling branch bank, "
             "concatenated across the three PAFB stages")
    write_json(OUT / f"adaptivity_{args.name}.json", result)
    print(f"{args.name}: between={between:.6f} within={within:.6f} "
          f"ratio={result['separation_ratio']:.2f}")
    print(f"  severity: {len(corr)} responding branches, "
          f"{result['severity']['monotonic_fraction']*100:.0f}% monotonic in sigma, "
          f"mean |r|={result['severity']['mean_abs_correlation']:.3f}")


if __name__ == "__main__":
    main()
