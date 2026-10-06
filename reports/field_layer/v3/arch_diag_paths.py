import glob, os, sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/minura/fyp-adair-distill"); os.chdir("/home/minura/fyp-adair-distill")
from src.train.train import build_model
from src.data.datasets import load_rgb_uint8, to_tensor
from src.data.degradations import add_gaussian_noise
torch.set_num_threads(8)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = build_model(ck["config"]); m.load_state_dict(ck["model"]); m.eval()
print("iteration", ck["iteration"], type(m).__name__, "params %.2fM" % (sum(p.numel() for p in m.parameters())/1e6))
# params per component
comp = {}
for n, p in m.named_parameters():
    k = n.split(".")[0] if not n.startswith("body.") else "body." + n.split(".")[1]
    if k in ("encoders", "decoders", "body.encoders", "body.decoders"): k = k + "." + n.split(".")[2 if n.startswith("body.") else 1]
    comp[k] = comp.get(k, 0) + p.numel()
print({k: round(v/1e6, 3) for k, v in sorted(comp.items(), key=lambda t: -t[1]) if v > 5e3})
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
root = "data/test"
sets = {"haze": [(p, glob.glob(f"{root}/dehaze/sots_clean/target/{os.path.basename(p).split('_')[0]}.*")[0]) for p in sorted(glob.glob(f"{root}/dehaze/sots_clean/input/*"))[::37][:N]],
        "rain": [(p, p.replace("/input/", "/target/")) for p in sorted(glob.glob(f"{root}/derain/rain100L/input/*"))[::8][:N]],
        "noise": [("n", p) for p in sorted(glob.glob(f"{root}/denoise/bsd68/*"))[::5][:N]]}
def crop(x): return x[..., :256, :256]
def psnr(a, b): return float(10 * torch.log10(1 / F.mse_loss(a.clamp(0, 1), b)))
up = lambda t: F.interpolate(t, scale_factor=16, mode="bilinear", align_corners=False)
out_all = {}
for task, items in sets.items():
    rec = {k: [] for k in ["input", "full", "field_only", "layer_only", "a_mean", "a_p99", "a_max", "a_min", "need_p99", "need_max", "L_rms", "blk_field", "field_gap_hi"]}
    for inp, tgt in items:
        if inp == "n":
            c = load_rgb_uint8(tgt); x = to_tensor(add_gaussian_noise(c, 25, filename=os.path.basename(tgt)))[None]; y = to_tensor(c)[None]
        else:
            x, y = to_tensor(load_rgb_uint8(inp))[None], to_tensor(load_rgb_uint8(tgt))[None]
        x, y = crop(x), crop(y)
        with torch.no_grad():
            out = m(x)
        f = m.last_fields; a, d, L = f["a"], f["d"], f["L"]
        mu = up(F.avg_pool2d(x, 16))
        rec["input"].append(psnr(x, y)); rec["full"].append(psnr(out, y))
        rec["field_only"].append(psnr(mu + d + a * (x - mu), y)); rec["layer_only"].append(psnr(x - L, y))
        rec["a_mean"].append(float(a.mean())); rec["a_p99"].append(float(a.flatten().quantile(0.99)))
        rec["a_max"].append(float(a.max())); rec["a_min"].append(float(a.min())); rec["L_rms"].append(float(L.pow(2).mean().sqrt()))
        # needed gain: per-8x8-block regression of GT on input (restoration direction = shrinkage-biased lower bound)
        xb = F.avg_pool2d(x, 8); yb = F.avg_pool2d(y, 8)
        cov = F.avg_pool2d(x*y, 8) - xb*yb; var = F.avg_pool2d(x*x, 8) - xb*xb
        g = (cov / (var + 1e-5)).clamp(0, 16)
        vy = F.avg_pool2d(y*y, 8) - yb*yb
        gf = (vy / (cov.clamp_min(1e-6))).clamp(0, 16)  # forward-fit (upper bracket)
        bracket = torch.minimum(g, gf)  # least-amplifying inside Frisch bracket is between; take lower as conservative
        rec["need_p99"].append(float(g.flatten().quantile(0.99))); rec["need_max"].append(float(gf.flatten().quantile(0.99)))
        # field error concentrated at edges? PSNR of field-only on high-gradient pixels vs rest
        gy = (y[..., 1:, :-1] - y[..., :-1, :-1]).abs() + (y[..., :-1, 1:] - y[..., :-1, :-1]).abs()
        e = ((mu + d + a*(x - mu)).clamp(0,1) - y)[..., :-1, :-1].pow(2).mean(1, keepdim=True)
        msk = gy.mean(1, keepdim=True) > gy.mean(1, keepdim=True).flatten().quantile(0.9)
        rec["field_gap_hi"].append(float(10*torch.log10(1/e[msk].mean())) - float(10*torch.log10(1/e[~msk].mean())))
    mn = {k: float(np.mean(v)) for k, v in rec.items()}
    mn["a_max"] = float(np.max(rec["a_max"])); mn["a_min"] = float(np.min(rec["a_min"]))
    out_all[task] = mn
    print(task, " ".join(f"{k} {v:.3f}" for k, v in mn.items()))
json.dump(out_all, open(sys.argv[3], "w"), indent=1)
