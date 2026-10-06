import glob, os, sys, json, time
import numpy as np, torch
sys.path.insert(0, "/home/minura/fyp-adair-distill"); sys.path.insert(0, "/home/minura/fyp-adair-distill/reports/field_layer/v3"); os.chdir("/home/minura/fyp-adair-distill")
from src.data.datasets import load_rgb_uint8, to_tensor
from src.data.degradations import add_gaussian_noise
from arch_targets import fl_targets, consistency
torch.set_num_threads(8)
root = "data/test"; N = 24
sets = {"haze": [(p, glob.glob(f"{root}/dehaze/sots_clean/target/{os.path.basename(p).split('_')[0]}.*")[0]) for p in sorted(glob.glob(f"{root}/dehaze/sots_clean/input/*"))[::17][:N]],
        "rain": [(p, p.replace("/input/", "/target/")) for p in sorted(glob.glob(f"{root}/derain/rain100L/input/*"))[::4][:N]],
        "noise25": [("n", p) for p in sorted(glob.glob(f"{root}/denoise/bsd68/*"))[::2][:N]]}
out = {}
for task, items in sets.items():
    R = {k: [] for k in ["rec", "lofrac", "a_mean", "a_p99", "a_p01", "frac_a1", "field_only", "Lrms", "t_ms"]}
    for inp, tgt in items:
        if inp == "n":
            c = load_rgb_uint8(tgt); x = to_tensor(add_gaussian_noise(c, 25, filename=os.path.basename(tgt)))[None]; y = to_tensor(c)[None]
        else:
            x, y = to_tensor(load_rgb_uint8(inp))[None], to_tensor(load_rgb_uint8(tgt))[None]
        x, y = x[..., :256, :256], y[..., :256, :256]
        t0 = time.time(); t = fl_targets(x, y); R["t_ms"].append(1e3 * (time.time() - t0))
        c = consistency(x, y, t); R["rec"].append(c["recompose_psnr"]); R["lofrac"].append(c["lowpass_frac_of_L"])
        A = t["A"].flatten(); R["a_mean"].append(float(A.mean())); R["a_p99"].append(float(A.quantile(.99))); R["a_p01"].append(float(A.quantile(.01)))
        R["frac_a1"].append(float(((A - 1).abs() < 1e-6).float().mean()))
        fo = t["mu"] + t["d"] + t["a"] * (x - t["mu"])
        R["field_only"].append(float(10 * torch.log10(1 / ((fo.clamp(0, 1) - y) ** 2).mean())))
        R["Lrms"].append(float(t["L"].pow(2).mean().sqrt()))
    out[task] = {k: float(np.mean(v)) for k, v in R.items()}
    out[task]["a_p99_max"] = float(np.max(R["a_p99"]))
    print(task, " ".join(f"{k} {v:.4f}" for k, v in out[task].items()))
json.dump(out, open("/home/minura/fyp-adair-distill/reports/field_layer/v3/arch_targets_check.json", "w"), indent=1)
