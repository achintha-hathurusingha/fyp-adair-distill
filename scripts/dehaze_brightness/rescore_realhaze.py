"""Final-checkpoint scores on the available official real-haze test pairs."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter

from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr_ssim, psnr
from src.models.teacher_wrapper import load_teacher
from src.train.train import build_model
from src.utils.config import REPO_ROOT, teacher_checkpoint
from scripts.dehaze_brightness.rescore_all import MODELS, gpu_free_mib, MIN_FREE_MIB


ROOT = REPO_ROOT
REPORT = ROOT / "reports/dehaze_brightness"
SETS = {"NH-HAZE": ROOT / "data/test/dehaze/nhhaze",
        "O-HAZE": ROOT / "data/test/dehaze/ohaze"}
OUT_JSON = REPORT / "rescore_realhaze.json"
OUT_MD = REPORT / "rescore_realhaze.md"
OUT_PNG = REPORT / "realhaze_strip.png"


def haze_score(path: Path) -> float:
    a = np.asarray(Image.open(path).convert("RGB"), np.float64) / 255
    d = minimum_filter(a.min(-1), size=15)
    lum = a.mean(-1)
    return float(d[lum < np.quantile(lum, 0.9)].mean())


def model_load(label: str, relpath: str | None, device: str):
    if relpath is None:
        return load_teacher(teacher_checkpoint("all_in_one"), device=device)
    ck = torch.load(ROOT / relpath, map_location="cpu", weights_only=False)
    if ck["iteration"] != 90000:
        raise ValueError(f"{label}: iteration {ck['iteration']} != 90000")
    model = build_model(ck["config"])
    e = ck["ema"]
    e = e.get("shadow", e)
    model.load_state_dict({**ck["model"], **e})
    model.eval().to(device)
    del ck, e
    return model


def infer(model, x, teacher: bool, device: str):
    try:
        return model(x), False
    except torch.cuda.OutOfMemoryError:
        if not teacher or device != "cuda":
            raise
        torch.cuda.empty_cache()
        return model.forward_tiled(x, tile=512, overlap=64), True


def score_row(name: str, output: torch.Tensor, clean: torch.Tensor) -> dict:
    p = output[0].float().cpu().numpy().transpose(1, 2, 0).astype(np.float64)
    c = clean.numpy().transpose(1, 2, 0).astype(np.float64)
    if p.shape != c.shape:
        raise ValueError(f"{name}: prediction {p.shape} != GT {c.shape}")
    b = float(np.mean(c - p))
    xp, yc = p.ravel(), c.ravel()
    gain = float(np.mean((xp - xp.mean()) * (yc - yc.mean())) / max(xp.var(), 1e-12))
    offset = float(yc.mean() - gain * xp.mean())
    q, s = psnr_ssim(p, c, ADAIR_DEFAULT)
    return {"name": name, "psnr": q, "ssim": s,
            "psnr_offset": psnr(p + b, c, ADAIR_DEFAULT),
            "psnr_affine": psnr(gain * p + offset, c, ADAIR_DEFAULT),
            "b": b, "b_255": b * 255, "gain": gain,
            "affine_offset": offset}


def summarise(rows: list[dict]) -> dict:
    b = np.array([r["b"] for r in rows])
    return {"n": len(rows), "psnr": float(np.mean([r["psnr"] for r in rows])),
            "ssim": float(np.mean([r["ssim"] for r in rows])),
            "psnr_offset": float(np.mean([r["psnr_offset"] for r in rows])),
            "psnr_affine": float(np.mean([r["psnr_affine"] for r in rows])),
            "b_mean_255": float(np.mean(b) * 255),
            "b_median_255": float(np.median(b) * 255),
            "frac_b_positive": float(np.mean(b > 0))}


def score_sots_sanity(model, device: str) -> float:
    dataset = build_dataset("dehaze", ROOT / "data/test/dehaze/sots_clean")
    if len(dataset) != 424:
        raise ValueError(f"SOTS has {len(dataset)} images, expected 424")
    values = []
    with torch.inference_mode():
        for i, (name, deg, clean) in enumerate(dataset, 1):
            x = deg.unsqueeze(0).to(device)
            y, _ = infer(model, x, False, device)
            p = y[0].float().cpu().numpy().transpose(1, 2, 0)
            c = clean.numpy().transpose(1, 2, 0)
            values.append(psnr(p, c, ADAIR_DEFAULT))
            del x, y
            if i % 100 == 0:
                print(f"SOTS sanity: {i}/424", flush=True)
    return float(np.mean(values))


def run_model(label, relpath, datasets, selected, panels, sots_check=None, force_cpu=False):
    free = gpu_free_mib()
    device = "cuda" if not force_cpu and free is not None and free >= MIN_FREE_MIB and torch.cuda.is_available() else "cpu"
    print(f"{label}: free={free} MiB, device={device}", flush=True)
    start = time.monotonic()
    model = None
    try:
        model = model_load(label, relpath, device)
        if sots_check:
            value = score_sots_sanity(model, device)
            print(f"S48 SOTS sanity: {value:.6f} dB (reference 30.2936)", flush=True)
            if abs(value - 30.2936) > 0.01:
                raise RuntimeError(f"S48 SOTS sanity failed: {value:.6f} dB")
        else:
            value = None
        rows_by_set, tiled = {}, {}
        for set_name, dataset in datasets.items():
            rows, n_tiled = [], 0
            with torch.inference_mode():
                for i, (name, deg, clean) in enumerate(dataset, 1):
                    x = deg.unsqueeze(0).to(device)
                    y, was_tiled = infer(model, x, relpath is None, device)
                    n_tiled += int(was_tiled)
                    rows.append(score_row(name, y, clean))
                    if set_name in selected and name in selected[set_name]:
                        panels[set_name][name][label] = np.clip(
                            y[0].float().cpu().numpy().transpose(1, 2, 0), 0, 1)
                    del x, y
                    if i % 10 == 0 or i == len(dataset):
                        print(f"{label} {set_name}: {i}/{len(dataset)}", flush=True)
            rows_by_set[set_name], tiled[set_name] = rows, n_tiled
            if label == "S48-ENCKD":
                ranked = sorted(rows, key=lambda r: r["psnr"])
                picks = [ranked[-1], ranked[len(ranked) // 2], ranked[0]]
                selected[set_name] = {r["name"] for r in picks}
                panels[set_name] = {r["name"]: {} for r in picks}
                # S48 was scored before the selection was known; replay three images.
                with torch.inference_mode():
                    for name, deg, _ in dataset:
                        if name in selected[set_name]:
                            x = deg.unsqueeze(0).to(device)
                            y, _ = infer(model, x, False, device)
                            panels[set_name][name][label] = np.clip(
                                y[0].float().cpu().numpy().transpose(1, 2, 0), 0, 1)
                            del x, y
                panels[set_name]["_order"] = [("best", picks[0]["name"]),
                                                ("median", picks[1]["name"]),
                                                ("worst", picks[2]["name"])]
        return {"checkpoint": relpath or str(teacher_checkpoint("all_in_one")),
                "device": device, "gpu_free_mib_before": free,
                "tiled_images": tiled, "runtime_s": time.monotonic() - start,
                "sots_sanity_psnr": value,
                "sets": {k: {"summary": summarise(v), "rows": v} for k, v in rows_by_set.items()}}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def render_strip(datasets, result, panels):
    labels = ["hazy", "S11 seed 0", "S47-WAVSUB", "S48-ENCKD", "AdaIR teacher", "GT"]
    font = ImageFont.load_default()
    cell_w, cell_h = 390, 270
    nrows = sum(3 for _ in datasets)
    canvas = Image.new("RGB", (cell_w * 6, cell_h * nrows), "white")
    draw = ImageDraw.Draw(canvas)
    row_index = 0
    for set_name, dataset in datasets.items():
        by_name = {name: (deg, clean) for name, deg, clean in dataset}
        scores = {label: {r["name"]: r for r in result["models"][label]["sets"][set_name]["rows"]}
                  for label, _ in MODELS}
        for rank, name in panels[set_name]["_order"]:
            deg, clean = by_name[name]
            arrays = {"hazy": deg.numpy().transpose(1, 2, 0),
                      "GT": clean.numpy().transpose(1, 2, 0)}
            arrays.update(panels[set_name][name])
            c = arrays["GT"].astype(np.float64)
            for col, label in enumerate(labels):
                arr = arrays[label]
                x0, y0 = col * cell_w, row_index * cell_h
                im = Image.fromarray(np.uint8(np.rint(np.clip(arr, 0, 1) * 255)))
                im.thumbnail((cell_w - 6, cell_h - 38), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + 30))
                if label == "GT":
                    note = "GT"
                elif label == "hazy":
                    note = f"hazy {psnr(arr.astype(np.float64), c, ADAIR_DEFAULT):.2f} b={np.mean(c-arr)*255:+.1f}"
                else:
                    r = scores[label][name]
                    note = f"{label} {r['psnr']:.2f} b={r['b_255']:+.1f}"
                draw.text((x0 + 5, y0 + 5), f"{set_name} {name} {rank}: {note}", fill="black", font=font)
            row_index += 1
    # 2340 px is the maximum side, satisfying the 2400 px bound.
    if OUT_PNG.exists():
        raise FileExistsError(OUT_PNG)
    canvas.save(OUT_PNG)


def markdown(result):
    lines = ["# Real-haze final-test rescore", "",
             "Pairs were resized to a maximum side of 1024 px; the dataset loader then centre-crops both images to multiples of 16. PSNR and SSIM use ADAIR_DEFAULT. b = mean(GT − prediction) in /255. Offset and gain/offset are per-image oracles.", "",
             *[line for k, v in result["unavailable_sets"].items()
               for line in (f"{k} was skipped: {v}. No third-party copy was used.", "")]]
    for set_name, data in result["sets"].items():
        lines += [f"## {set_name} ({data['n']} pairs)", "",
                  "| Model | PSNR | SSIM | + offset PSNR | + gain/offset PSNR | Mean b /255 | Median b /255 | b > 0 | Device | Tiled | Runtime s |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
        for label, _ in MODELS:
            m = result["models"][label]
            s = m["sets"][set_name]["summary"]
            lines.append(f"| {label} | {s['psnr']:.3f} | {s['ssim']:.4f} | {s['psnr_offset']:.3f} | {s['psnr_affine']:.3f} | {s['b_mean_255']:+.2f} | {s['b_median_255']:+.2f} | {s['frac_b_positive']:.1%} | {m['device']} | {m['tiled_images'][set_name]} | {m['runtime_s']:.1f} |")
        s = data["s11_3_seed_mean"]
        lines.append(f"| S11 3-seed mean | {s['psnr']:.3f} | {s['ssim']:.4f} | {s['psnr_offset']:.3f} | {s['psnr_affine']:.3f} | {s['b_mean_255']:+.2f} | {s['b_median_255']:+.2f} | {s['frac_b_positive']:.1%} | — | — | — |")
        h = data["gt_haze"]
        lines += ["", f"GT dark-channel haze score: median {h['median']:.4f}, IQR [{h['q1']:.4f}, {h['q3']:.4f}].", "",
                  "Pearson correlation of per-image b:", "",
                  "| | " + " | ".join(label for label, _ in MODELS) + " |",
                  "|---|" + "---:|" * 6]
        for label, row in zip([label for label, _ in MODELS], data["b_correlation"]):
            lines.append("| " + label + " | " + " | ".join(f"{x:.3f}" for x in row) + " |")
        lines.append("")
    for name, s in result["reference_gt_haze"].items():
        lines.append(f"{name} GT dark-channel haze score: median {s['median']:.4f}, IQR [{s['q1']:.4f}, {s['q3']:.4f}].")
    lines += ["", f"S48 SOTS sanity: {result['models']['S48-ENCKD']['sots_sanity_psnr']:.4f} dB; reference 30.2936 dB.",
              f"Total runtime: {result['runtime_s']:.1f} s.", ""]
    return "\n".join(lines)


def main():
    start = time.monotonic()
    torch.set_num_threads(8)
    if any(p.exists() for p in (OUT_JSON, OUT_MD, OUT_PNG)):
        raise FileExistsError("one or more output files already exist")
    datasets = {name: build_dataset("dehaze", path) for name, path in SETS.items() if path.exists()}
    if not datasets:
        raise RuntimeError("no prepared real-haze sets")
    for name, ds in datasets.items():
        for item, deg, clean in ds:
            if deg.shape != clean.shape:
                raise ValueError(f"{name}/{item}: mismatched shapes")
        print(f"{name}: {len(ds)} validated pairs", flush=True)
    selected, panels = {}, {}
    result = {"sets": {}, "models": {}, "model_order": [x[0] for x in MODELS],
              "unavailable_sets": {"O-HAZE": "official ZIP HTTP 404"} if "O-HAZE" not in datasets else {}}
    for label, relpath in MODELS:
        try:
            entry = run_model(label, relpath, datasets, selected, panels,
                              sots_check=label == "S48-ENCKD")
        except torch.cuda.OutOfMemoryError:
            print(f"{label}: GPU OOM, restarting this model on CPU", flush=True)
            torch.cuda.empty_cache()
            entry = run_model(label, relpath, datasets, selected, panels,
                              sots_check=label == "S48-ENCKD", force_cpu=True)
        result["models"][label] = entry
    for set_name, ds in datasets.items():
        names = [p[0].stem for p in ds.pairs]
        b_vectors = []
        for label, _ in MODELS:
            rows = result["models"][label]["sets"][set_name]["rows"]
            if [r["name"] for r in rows] != names:
                raise ValueError(f"{label}/{set_name}: missing or reordered rows")
            b_vectors.append([r["b"] for r in rows])
        haze = np.array([haze_score(p[1]) for p in ds.pairs])
        q1, med, q3 = np.quantile(haze, [.25, .5, .75])
        s11 = [result["models"][f"S11 seed {i}"]["sets"][set_name]["summary"] for i in range(3)]
        result["sets"][set_name] = {
            "n": len(ds), "root": str(SETS[set_name]),
            "gt_haze": {"scores": dict(zip([p[1].stem for p in ds.pairs], haze.tolist())),
                        "q1": float(q1), "median": float(med), "q3": float(q3)},
            "s11_3_seed_mean": {k: float(np.mean([s[k] for s in s11])) for k in s11[0]},
            "b_correlation": np.corrcoef(b_vectors).tolist(),
            "strip_rows": panels[set_name]["_order"]}
    previous = json.loads((REPORT / "gt_haze.json").read_text())
    result["reference_gt_haze"] = {}
    for name, key in (("SOTS", "sots_gt"), ("OTS clear", "train_clear")):
        a = np.array(list(previous[key].values()))
        q1, med, q3 = np.quantile(a, [.25, .5, .75])
        result["reference_gt_haze"][name] = {"n": len(a), "q1": float(q1),
                                               "median": float(med), "q3": float(q3)}
    result["runtime_s"] = time.monotonic() - start
    render_strip(datasets, result, panels)
    OUT_JSON.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    OUT_MD.write_text(markdown(result))
    print(f"wrote report and strip; {result['runtime_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
