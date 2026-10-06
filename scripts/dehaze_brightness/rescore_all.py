"""Rescore six final dehaze models for brightness bias and GT haze (step 0.1).

Run from the repository root with the adair-distill Python environment. The
caller should use ``taskset -c 0-7,12-31 nice`` so CPU fallback avoids bad cores.
No results are written until every student passes its 90k PSNR sanity check.
"""
from __future__ import annotations

import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr
from src.models.teacher_wrapper import load_teacher
from src.train.train import build_model
from src.utils.config import REPO_ROOT, load_paths, teacher_checkpoint


REPORT = REPO_ROOT / "reports/dehaze_brightness"
OUT_JSON = REPORT / "rescore_90k.json"
OUT_MD = REPORT / "rescore_90k.md"
MODELS = [
    ("S48-ENCKD", "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/last.pth"),
    ("S47-WAVSUB", "runs/1p5b/S47-WAVSUB/S47-WAVSUB_seed0_20260927_175446/last.pth"),
    ("S11 seed 0", "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"),
    ("S11 seed 1", "runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211/last.pth"),
    ("S11 seed 2", "runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth"),
    ("AdaIR teacher", None),
]
MIN_FREE_MIB = 7 * 1024


def gpu_free_mib() -> int | None:
    """Run nvidia-smi immediately before deciding whether to use the GPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
        return int(result.stdout.strip().splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def reference_psnr(path: Path, label: str) -> float:
    if label == "S48-ENCKD":
        return float(json.loads((path.parent / "metrics.json").read_text())["final"]["psnr_dehaze"])
    history = json.loads((path.parent / "history.json").read_text())
    matches = [r for r in history if r["iteration"] == 90000]
    if len(matches) != 1:
        raise ValueError(f"{label}: expected one 90k history entry, got {len(matches)}")
    return float(matches[0]["psnr_dehaze"])


def summary(rows: list[dict]) -> dict:
    b = np.array([r["b"] for r in rows], dtype=np.float64)
    return {
        "n": len(rows),
        "psnr": float(np.mean([r["psnr"] for r in rows])),
        "psnr_offset": float(np.mean([r["psnr_offset"] for r in rows])),
        "psnr_affine": float(np.mean([r["psnr_affine"] for r in rows])),
        "b_mean_255": float(np.mean(b) * 255),
        "b_median_255": float(np.median(b) * 255),
        "frac_b_positive": float(np.mean(b > 0)),
        "frac_b_gt_5_255": float(np.mean(b > 5 / 255)),
    }


def with_haze_breakdown(rows: list[dict], edges: list[float]) -> dict:
    result = summary(rows)
    scores = np.array([r["gt_haze"] for r in rows])
    result["haze_quartiles"] = []
    for k in range(4):
        mask = (scores >= edges[k]) & (scores < edges[k + 1])
        if k == 3:
            mask = (scores >= edges[k]) & (scores <= edges[k + 1])
        part = [row for row, include in zip(rows, mask) if include]
        result["haze_quartiles"].append({"range": [edges[k], edges[k + 1]], **summary(part)})
    result["haze_le_0_15"] = summary([r for r in rows if r["gt_haze"] <= 0.15])
    result["haze_gt_0_15"] = summary([r for r in rows if r["gt_haze"] > 0.15])
    return result


def score_model(label: str, path: Path | None, dataset, haze: dict, device: str) -> tuple[list[dict], int]:
    model = None
    tiled = 0
    try:
        if path is None:
            model = load_teacher(teacher_checkpoint("all_in_one"), device=device)
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if ck["iteration"] != 90000:
                raise ValueError(f"{label}: checkpoint iteration {ck['iteration']} != 90000")
            model = build_model(ck["config"])
            e = ck["ema"]
            e = e.get("shadow", e)
            model.load_state_dict({**ck["model"], **e})
            model.eval().to(device)
            del ck, e
        rows = []
        with torch.no_grad():
            for i, (name, deg, clean) in enumerate(dataset, 1):
                x = deg.unsqueeze(0).to(device)
                try:
                    output = model(x)
                except torch.cuda.OutOfMemoryError:
                    if path is not None or device != "cuda":
                        raise
                    torch.cuda.empty_cache()
                    output = model.forward_tiled(x, tile=512, overlap=64)
                    tiled += 1
                p = output[0].float().cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                c = clean.numpy().transpose(1, 2, 0).astype(np.float64)
                if p.shape != c.shape:
                    raise ValueError(f"{label}/{name}: shape {p.shape} != GT {c.shape}")
                b = float(np.mean(c - p))
                xp, yc = p.ravel(), c.ravel()
                a = float(np.mean((xp - xp.mean()) * (yc - yc.mean())) / max(xp.var(), 1e-12))
                intercept = float(yc.mean() - a * xp.mean())
                rows.append({
                    "name": name, "gt_haze": float(haze[name.split("_")[0]]),
                    "b": b, "b_255": b * 255, "gain": a, "affine_offset": intercept,
                    "psnr": psnr(p, c, ADAIR_DEFAULT),
                    "psnr_offset": psnr(p + b, c, ADAIR_DEFAULT),
                    "psnr_affine": psnr(a * p + intercept, c, ADAIR_DEFAULT),
                })
                del x, output, p, c
                if i % 100 == 0 or i == len(dataset):
                    print(f"{label}: {i}/{len(dataset)}", flush=True)
        return rows, tiled
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def markdown(result: dict) -> str:
    models = result["models"]
    names = [label for label, _ in MODELS]
    s11 = result["s11_3_seed_mean"]
    def fmt(x, digits=2):
        return f"{x:.{digits}f}"
    lines = ["# Dehaze 90k brightness and GT haze rescore", "",
             f"424 SOTS-clean images; b = mean(GT − prediction), in /255. PSNR uses ADAIR_DEFAULT. "
             "Offset and gain + offset are per-image least-squares oracles.", "",
             "## All images", "",
             "| Model | Raw PSNR | + offset | + gain, offset | Mean b /255 | Median b /255 | b > 0 | b > 5/255 | Device | Tiled | Runtime |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for label in names + ["S11 3-seed mean"]:
        entry = s11 if label == "S11 3-seed mean" else models[label]
        v = entry["summary"] if label != "S11 3-seed mean" else entry
        device = "—" if label == "S11 3-seed mean" else entry["device"]
        tiled = "—" if label == "S11 3-seed mean" else str(entry["tiled_images"])
        runtime = "—" if label == "S11 3-seed mean" else fmt(entry["runtime_s"], 1) + " s"
        lines.append(f"| {label} | {fmt(v['psnr'])} | {fmt(v['psnr_offset'])} | {fmt(v['psnr_affine'])} | {fmt(v['b_mean_255'])} | {fmt(v['b_median_255'])} | {fmt(v['frac_b_positive']*100,1)}% | {fmt(v['frac_b_gt_5_255']*100,1)}% | {device} | {tiled} | {runtime} |")
    lines += ["", "## GT haze quartiles", "",
              "Edges (per-image np.quantile): " + ", ".join(fmt(v, 4) for v in result["haze_quartile_edges"]) + ". "
              "Intervals are left-closed and right-open, except Q4 includes its upper edge.", "",
              "| Model | Q1 n / b / PSNR | Q2 n / b / PSNR | Q3 n / b / PSNR | Q4 n / b / PSNR |",
              "|---|---:|---:|---:|---:|"]
    for label in names + ["S11 3-seed mean"]:
        v = s11 if label == "S11 3-seed mean" else models[label]["summary"]
        cells = [f"{fmt(q['n'],1) if isinstance(q['n'],float) else q['n']} / {fmt(q['b_mean_255'])} / {fmt(q['psnr'])}" for q in v["haze_quartiles"]]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += ["", "## GT haze score ≤ 0.15 versus > 0.15", "",
              "| Model | ≤ 0.15 n / b / PSNR | > 0.15 n / b / PSNR |", "|---|---:|---:|"]
    for label in names + ["S11 3-seed mean"]:
        v = s11 if label == "S11 3-seed mean" else models[label]["summary"]
        cells = [f"{fmt(v[key]['n'],1) if isinstance(v[key]['n'],float) else v[key]['n']} / {fmt(v[key]['b_mean_255'])} / {fmt(v[key]['psnr'])}" for key in ("haze_le_0_15", "haze_gt_0_15")]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += ["", "## Pearson correlation of per-image b", "",
              "| | " + " | ".join(names) + " |",
              "|---|" + "---:|" * 6]
    for label, values in zip(names, result["b_correlation"]):
        lines.append("| " + label + " | " + " | ".join(fmt(v, 3) for v in values) + " |")
    lines += ["", "## Sanity checks", "",
              "| Student | Rescored | Recorded at 90k | Difference |",
              "|---|---:|---:|---:|"]
    for label in names[:-1]:
        check = models[label]["sanity_check"]
        lines.append(f"| {label} | {fmt(check['measured'],4)} | {fmt(check['reference'],4)} | {fmt(check['difference'],5)} |")
    lines += ["", "All five student differences are within 0.01 dB.",
              f"Total runtime: {fmt(result['runtime_s'],1)} s.", ""]
    return "\n".join(lines)


def main() -> None:
    start = time.monotonic()
    torch.set_num_threads(8)
    root = Path(load_paths()["data_root"])
    if not root.is_absolute():
        root = REPO_ROOT / root
    dataset = build_dataset("dehaze", root / "test/dehaze/sots_clean")
    if len(dataset) != 424:
        raise ValueError(f"expected 424 validation images, found {len(dataset)}")
    haze = json.loads((REPORT / "gt_haze.json").read_text())["sots_gt"]
    image_names = [pair[0].stem for pair in dataset.pairs]
    scores = np.array([haze[name.split("_")[0]] for name in image_names], dtype=np.float64)
    edges = np.quantile(scores, [0, .25, .5, .75, 1]).tolist()
    result = {"dataset": str(root / "test/dehaze/sots_clean"),
              "n_images": len(dataset), "haze_quartile_edges": edges, "models": {}}
    for label, relpath in MODELS:
        path = REPO_ROOT / relpath if relpath else None
        free = gpu_free_mib()
        device = "cuda" if free is not None and free >= MIN_FREE_MIB and torch.cuda.is_available() else "cpu"
        print(f"{label}: nvidia-smi free={free} MiB, device={device}", flush=True)
        model_start = time.monotonic()
        try:
            rows, tiled = score_model(label, path, dataset, haze, device)
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
            print(f"{label}: GPU OOM; restarting on CPU", flush=True)
            torch.cuda.empty_cache()
            device = "cpu"
            rows, tiled = score_model(label, path, dataset, haze, device)
        if len(rows) != 424 or [r["name"] for r in rows] != image_names:
            raise ValueError(f"{label}: incomplete or reordered image rows")
        value = with_haze_breakdown(rows, edges)
        entry = {"checkpoint": str(path) if path else str(teacher_checkpoint("all_in_one")),
                 "device": device, "gpu_free_mib_before": free,
                 "tiled_images": tiled, "runtime_s": time.monotonic() - model_start,
                 "summary": value, "rows": rows}
        if path is not None:
            reference = reference_psnr(path, label)
            difference = value["psnr"] - reference
            entry["sanity_check"] = {"measured": value["psnr"], "reference": reference,
                                     "difference": difference, "pass": abs(difference) <= 0.01}
            print(f"{label}: PSNR {value['psnr']:.6f}; reference {reference:.6f}; difference {difference:+.6f}", flush=True)
            if abs(difference) > 0.01:
                raise RuntimeError(f"{label}: PSNR sanity check failed; no output files written")
        result["models"][label] = entry
    keys = ["S11 seed 0", "S11 seed 1", "S11 seed 2"]
    summaries = [result["models"][key]["summary"] for key in keys]
    scalar_keys = ["n", "psnr", "psnr_offset", "psnr_affine", "b_mean_255",
                   "b_median_255", "frac_b_positive", "frac_b_gt_5_255"]
    def mean_summary(parts):
        out = {key: float(np.mean([part[key] for part in parts])) for key in scalar_keys}
        if "haze_quartiles" in parts[0]:
            out["haze_quartiles"] = [mean_summary([part["haze_quartiles"][k] for part in parts]) for k in range(4)]
            for key in ("haze_le_0_15", "haze_gt_0_15"):
                out[key] = mean_summary([part[key] for part in parts])
        return out
    result["s11_3_seed_mean"] = mean_summary(summaries)
    b_vectors = [[r["b"] for r in result["models"][label]["rows"]] for label, _ in MODELS]
    result["b_correlation_labels"] = [label for label, _ in MODELS]
    result["b_correlation"] = np.corrcoef(b_vectors).tolist()
    result["runtime_s"] = time.monotonic() - start
    if OUT_JSON.exists() or OUT_MD.exists():
        raise FileExistsError("output exists; refusing to modify an existing file")
    OUT_JSON.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    OUT_MD.write_text(markdown(result))
    print(f"wrote {OUT_JSON} and {OUT_MD}; total {result['runtime_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
