"""Brightness check of S48 latest checkpoint: is the restored image darker than GT?

Per image (unclipped model output, [0,1]): mean of input / pred / clean, optimal global offset
b = mean(clean - pred) (b > 0 => prediction too dark), per-channel offsets, PSNR raw / +offset /
+affine through the locked ADAIR_DEFAULT metric. Both EMA (what validation scores) and raw weights.
"""
import json, sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
import numpy as np
import torch

from src.train.train import build_model
from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr as psnr_fn
from src.utils.config import REPO_ROOT, load_paths

CKPT = sys.argv[1]
OUT = sys.argv[2]
TASKS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["dehaze", "derain"]
root = Path(load_paths()["data_root"]); root = root if root.is_absolute() else REPO_ROOT / root
SETS = {"dehaze": root / "test/dehaze/sots_clean", "derain": root / "test/derain/rain100L"}

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
print("iteration", ck["iteration"], "keys", list(ck)[:12], flush=True)


def ema_state(ck, model):
    e = ck.get("ema")
    if isinstance(e, dict) and "shadow" in e:
        return e["shadow"]
    if isinstance(e, dict) and all(k in model.state_dict() for k in list(e)[:5]):
        return e
    return None


res = {"ckpt": CKPT, "iteration": ck["iteration"], "sets": {}}
for tag in ("ema", "raw"):
    model = build_model(ck["config"])
    sd = ck["model"] if tag == "raw" else ema_state(ck, model)
    if sd is None:
        print("no usable EMA; keys:", list(ck.get("ema", {}))[:5]); continue
    missing = model.load_state_dict(sd, strict=False)
    if tag == "ema":   # EMA may hold params only; buffers come from the raw state
        model.load_state_dict({**ck["model"], **sd})
    model.eval().cuda()
    for task in TASKS:
        rows = []
        with torch.no_grad():
            for name, deg, clean in build_dataset(task, SETS[task]):
                x = deg.unsqueeze(0).cuda() if deg.ndim == 3 else deg.cuda()
                p = model(x)[0].float().cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                c = (clean if clean.ndim == 3 else clean[0]).numpy().transpose(1, 2, 0).astype(np.float64)
                i = x[0].cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                r = c - p
                b = r.mean()
                xv, yv = p.ravel(), c.ravel()
                a = ((xv - xv.mean()) * (yv - yv.mean())).mean() / max(xv.var(), 1e-12)
                b2 = yv.mean() - a * xv.mean()
                rows.append(dict(
                    name=name, mean_in=i.mean(), mean_pred=p.mean(), mean_clean=c.mean(),
                    b=b, b_ch=r.reshape(-1, 3).mean(0).tolist(), a=a,
                    over1=float((p > 1).mean()), under0=float((p < 0).mean()),
                    psnr=psnr_fn(p, c, ADAIR_DEFAULT),
                    psnr_off=psnr_fn(p + b, c, ADAIR_DEFAULT),
                    psnr_aff=psnr_fn(a * p + b2, c, ADAIR_DEFAULT)))
        B = np.array([r_["b"] for r_ in rows])
        mc = np.array([r_["mean_clean"] for r_ in rows]); mi = np.array([r_["mean_in"] for r_ in rows])
        s = dict(
            n=len(rows),
            psnr=np.mean([r_["psnr"] for r_ in rows]),
            psnr_off=np.mean([r_["psnr_off"] for r_ in rows]),
            psnr_aff=np.mean([r_["psnr_aff"] for r_ in rows]),
            mean_in=mi.mean(), mean_pred=np.mean([r_["mean_pred"] for r_ in rows]), mean_clean=mc.mean(),
            b_mean_255=B.mean() * 255, b_median_255=np.median(B) * 255,
            b_absmed_255=np.median(np.abs(B)) * 255,
            frac_too_dark=float((B > 0).mean()), frac_dark_gt_2=float((B > 2 / 255).mean()),
            frac_dark_gt_5=float((B > 5 / 255).mean()), frac_bright_gt_2=float((B < -2 / 255).mean()),
            b_ch_mean_255=(np.array([r_["b_ch"] for r_ in rows]).mean(0) * 255).tolist(),
            gain_a_mean=np.mean([r_["a"] for r_ in rows]),
            corr_b_meanclean=float(np.corrcoef(B, mc)[0, 1]),
            corr_b_meanin=float(np.corrcoef(B, mi)[0, 1]),
            over1_mean=np.mean([r_["over1"] for r_ in rows]),
        )
        # brightness buckets of the clean scene
        q = np.quantile(mc, [0, .25, .5, .75, 1])
        s["by_clean_brightness_quartile"] = [
            dict(range=[float(q[k]), float(q[k + 1])],
                 b_mean_255=float(B[(mc >= q[k]) & (mc <= q[k + 1])].mean() * 255))
            for k in range(4)]
        worst = sorted(rows, key=lambda r_: -r_["b"])[:8]
        s["darkest8"] = [(w["name"], round(w["b"] * 255, 2), round(w["psnr"], 2), round(w["psnr_off"], 2)) for w in worst]
        res["sets"][f"{task}_{tag}"] = {**s, "rows": rows}
        print(tag, task, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                     for k, v in s.items() if k not in ("darkest8",)}, default=float), flush=True)
        print("  darkest:", s["darkest8"], flush=True)
json.dump(res, open(OUT, "w"), default=float)
print("wrote", OUT)
