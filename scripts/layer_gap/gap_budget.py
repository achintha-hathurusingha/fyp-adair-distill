"""A1 full-set error budget; run only after sanity_{S48,teacher}.json pass."""
import gc
import json
import math
import time
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from src.eval.metrics import ADAIR_DEFAULT, psnr
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, teacher_checkpoint
from scripts.layer_gap.sanity import dataset, student

MODELS = {
    "S48": REPO_ROOT / "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/last.pth",
    "S47": REPO_ROOT / "runs/1p5b/S47-WAVSUB/S47-WAVSUB_seed0_20260927_175446/last.pth",
    "S11": REPO_ROOT / "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
    # S54 lives in another checkout (Nuwan/fyp-s53 on devon); point S54_CKPT at its last.pth.
    **({"S54": Path(os.environ["S54_CKPT"])} if os.environ.get("S54_CKPT") else {}),
    "teacher": None,
}
BANDS = ("low", "mid", "high")


def radial(err):
    _, _, h, w = err.shape
    power = torch.fft.rfft2(err, norm="ortho").abs().square().sum(1)[0]
    fy = torch.fft.fftfreq(h, device=err.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=err.device)[None, :]
    radius = (fy.square() + fx.square()).sqrt() * 2
    weight = torch.ones(w // 2 + 1, device=err.device)
    weight[1:-1 if w % 2 == 0 else None] = 2
    return [float((power * weight[None, :] * m).sum().cpu()) for m in
            (radius < .125, (radius >= .125) & (radius < .5), radius >= .5)]


def local_mask(y):
    gray = y.mean(1, keepdim=True)
    mu = F.avg_pool2d(gray, 7, 1, 3)
    var = F.avg_pool2d(gray.square(), 7, 1, 3) - mu.square()
    return var >= torch.quantile(var, .7)


@torch.no_grad()
def measure(net, device):
    haze = json.loads((REPO_ROOT / "reports/dehaze_brightness/gt_haze.json").read_text())["sots_gt"]
    result = {}
    for task in ("derain", "denoise15", "denoise25", "denoise50", "dehaze"):
        ds = dataset(task) if task in ("derain", "dehaze", "denoise25") else None
        if ds is None:
            from src.data.datasets import build_dataset
            from src.utils.config import load_paths
            root = Path(load_paths()["data_root"])
            if not root.is_absolute():
                root = REPO_ROOT / root
            ds = build_dataset("denoise", root / "test/denoise/bsd68", sigma=int(task[7:]), seed_mode="filename")
        rows = []
        spectra = torch.zeros(3, dtype=torch.float64)
        region = torch.zeros(4, dtype=torch.float64)
        for i, (name, xcpu, ycpu) in enumerate(ds, 1):
            if task == "dehaze" and haze[name.split("_")[0]] > .15:
                continue
            x, y = xcpu[None].to(device), ycpu[None].to(device)
            p = net(x).float().clamp(0, 1)
            e = p - y
            spectra += torch.tensor(radial(e), dtype=torch.float64)
            score = psnr(p[0].cpu().permute(1, 2, 0).numpy(),
                         ycpu.permute(1, 2, 0).numpy(), ADAIR_DEFAULT)
            row = {"name": name, "psnr": score, "mse": float(e.square().mean())}
            if task == "derain":
                mask = F.max_pool2d(((x-y).abs().amax(1, keepdim=True) > 8/255).float(), 3, 1, 1).bool()
            elif task.startswith("denoise"):
                mask = local_mask(y)
            else:
                dc = e.mean(dim=(-1, -2), keepdim=True)
                row["dc_energy"] = float(dc.square().sum() * y.shape[-1] * y.shape[-2])
                row["residual_energy"] = float((e-dc).square().sum())
                mask = None
            if mask is not None:
                m = e.square().mean(1, keepdim=True)
                region += torch.tensor([m[mask].sum(), mask.sum(), m[~mask].sum(), (~mask).sum()], dtype=torch.float64)
            rows.append(row)
            if i % 100 == 0:
                print(f"  {task} {i}/{len(ds)}", flush=True)
        out = {"n": len(rows), "mean_psnr": sum(r["psnr"] for r in rows)/len(rows),
               "band_error_energy": dict(zip(BANDS, spectra.tolist())),
               "band_error_fraction": dict(zip(BANDS, (spectra/spectra.sum()).tolist())),
               "rows": rows}
        if task == "dehaze":
            a = sum(r["dc_energy"] for r in rows)
            b = sum(r["residual_energy"] for r in rows)
            out["dc_fraction"] = a/(a+b)
            out["dc_energy"], out["residual_energy"] = a, b
        else:
            out["region"] = {"marked_mse": float(region[0]/region[1]),
                             "rest_mse": float(region[2]/region[3]),
                             "marked_fraction": float(region[1]/(region[1]+region[3])),
                             "marked_error_fraction": float(region[0]/(region[0]+region[2]))}
        result[task] = out
        print(f"  {task}: n={len(rows)}, PSNR={out['mean_psnr']:.4f}", flush=True)
    return result


def main():
    for key in ("S48", "teacher"):
        gate = json.loads((REPO_ROOT / f"reports/layer_gap/sanity_{key}.json").read_text())
        if not gate["pass"]:
            raise RuntimeError(f"{key} sanity failed")
    torch.set_num_threads(8)
    output = {}
    start = time.monotonic()
    for label, path in MODELS.items():
        out = REPO_ROOT / f"reports/layer_gap/gap_budget_{label}.json"
        if out.exists():
            output[label] = json.loads(out.read_text())["tasks"]
            continue
        free, _ = torch.cuda.mem_get_info()
        if free < 8*1024**3:
            raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
        net = student(path, "cuda") if path else load_teacher(teacher_checkpoint("all_in_one"), device="cuda")
        print(f"{label}: started, GPU free {free/2**30:.1f} GiB", flush=True)
        t = time.monotonic()
        tasks = measure(net, "cuda")
        out.write_text(json.dumps({"model": label, "checkpoint": str(path or teacher_checkpoint("all_in_one")),
                                   "runtime_s": time.monotonic()-t, "tasks": tasks}, indent=2) + "\n")
        output[label] = tasks
        del net
        gc.collect()
        torch.cuda.empty_cache()
    compared = {}
    for label in MODELS:
        if label == "teacher":
            continue
        compared[label] = {}
        for task in output[label]:
            s, t = output[label][task], output["teacher"][task]
            extra = {b: s["band_error_energy"][b]-t["band_error_energy"][b] for b in BANDS}
            compared[label][task] = {"psnr_minus_teacher": s["mean_psnr"]-t["mean_psnr"],
                                      "extra_band_error_energy": extra,
                                      "extra_band_fraction_of_net_difference": {b: extra[b]/sum(extra.values()) for b in BANDS}}
    path = REPO_ROOT / "reports/layer_gap/gap_budget_comparison.json"
    path.write_text(json.dumps({"comparisons": compared, "runtime_s": time.monotonic()-start}, indent=2) + "\n")


if __name__ == "__main__":
    main()
