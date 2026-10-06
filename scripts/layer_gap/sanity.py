"""Full-set, EMA-weight sanity gate for the layer gap audit."""
import argparse
import json
import time
from pathlib import Path

import torch

from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr
from src.models.teacher_wrapper import load_teacher
from src.train.train import build_model
from src.utils.config import REPO_ROOT, load_paths, teacher_checkpoint

S48 = REPO_ROOT / "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/last.pth"
EXPECTED = {"S48:derain": 37.134, "S48:dehaze": 30.294,
            "teacher:derain": 38.641, "teacher:denoise25": 31.46,
            "teacher:dehaze": 30.072}


def student(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model(ck["config"])
    ema = ck["ema"]
    ema = ema.get("shadow", ema)
    net.load_state_dict({**ck["model"], **ema}, strict=True)
    return net.eval().to(device)


def dataset(task):
    root = Path(load_paths()["data_root"])
    if not root.is_absolute():
        root = REPO_ROOT / root
    specs = {"derain": root / "test/derain/rain100L",
             "dehaze": root / "test/dehaze/sots_clean",
             "denoise25": root / "test/denoise/bsd68"}
    kw = {"sigma": 25, "seed_mode": "filename"} if task == "denoise25" else {}
    return build_dataset("denoise" if task == "denoise25" else task, specs[task], **kw)


@torch.no_grad()
def score(net, task, device):
    ds = dataset(task)
    vals = []
    for i, (_name, x, y) in enumerate(ds, 1):
        pred = net(x[None].to(device))[0].float().cpu().permute(1, 2, 0).numpy()
        gt = y.permute(1, 2, 0).numpy()
        vals.append(psnr(pred, gt, ADAIR_DEFAULT))
        if i % 100 == 0 or i == len(ds):
            print(f"{task}: {i}/{len(ds)}", flush=True)
    return sum(vals) / len(vals), len(vals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["S48", "teacher"], required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    free, total = torch.cuda.mem_get_info()
    if free < 8 * 1024**3:
        raise RuntimeError(f"GPU free {free / 2**30:.1f} GiB < 8 GiB")
    device = "cuda"
    net = student(S48, device) if args.which == "S48" else load_teacher(teacher_checkpoint("all_in_one"), device=device)
    tasks = ["derain", "dehaze"] if args.which == "S48" else ["derain", "denoise25", "dehaze"]
    result = {"model": args.which, "checkpoint": str(S48 if args.which == "S48" else teacher_checkpoint("all_in_one")),
              "gpu_free_gib_initial": free / 2**30, "scores": {}, "start_unix": time.time()}
    for task in tasks:
        t = time.monotonic()
        val, n = score(net, task, device)
        reference = EXPECTED[f"{args.which}:{task}"]
        tol = 0.01 if args.which == "S48" or task != "denoise25" else 0.05
        ok = abs(val - reference) <= tol
        result["scores"][task] = {"psnr": val, "n": n, "reference": reference,
                                  "difference": val-reference, "tolerance": tol, "pass": ok,
                                  "runtime_s": time.monotonic()-t}
        print(f"{args.which} {task}: {val:.6f}, reference {reference:.3f}, pass={ok}", flush=True)
        if not ok:
            break
    result["pass"] = len(result["scores"]) == len(tasks) and all(v["pass"] for v in result["scores"].values())
    out = REPO_ROOT / f"reports/layer_gap/sanity_{args.which}.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, indent=2) + "\n")
    if not result["pass"]:
        raise SystemExit("Sanity failed; stop the audit")


if __name__ == "__main__":
    main()
