import glob, os, sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/minura/fyp-adair-distill"); os.chdir("/home/minura/fyp-adair-distill")
from src.train.train import build_model
from src.data.datasets import load_rgb_uint8, to_tensor
from src.data.degradations import add_gaussian_noise
torch.set_num_threads(8)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = build_model(ck["config"]); m.load_state_dict(ck["model"]); m.eval()
root = "data/test"; N = 12
sets = {"haze": [(p, glob.glob(f"{root}/dehaze/sots_clean/target/{os.path.basename(p).split('_')[0]}.*")[0]) for p in sorted(glob.glob(f"{root}/dehaze/sots_clean/input/*"))[::37][:N]],
        "rain": [(p, p.replace("/input/", "/target/")) for p in sorted(glob.glob(f"{root}/derain/rain100L/input/*"))[::8][:N]],
        "noise": [("n", p) for p in sorted(glob.glob(f"{root}/denoise/bsd68/*"))[::5][:N]]}
r = 6; k = torch.exp(-torch.arange(-r, r + 1.) ** 2 / 8); k = (k / k.sum())
kh, kv = k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1)
G = lambda x: F.conv2d(F.pad(F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kh, groups=3), (0, 0, r, r), mode="reflect"), kv, groups=3)
up = lambda t: F.interpolate(t, scale_factor=16, mode="bilinear", align_corners=False)
psnr = lambda a, b: float(10 * torch.log10(1 / F.mse_loss(a.clamp(0, 1), b)))
res = {}
for task, items in sets.items():
    rec = {k: [] for k in ["gplain", "gblg", "cos", "ratio", "raw", "off", "aff", "lf16"]}
    for inp, tgt in items:
        if inp == "n":
            c = load_rgb_uint8(tgt); x = to_tensor(add_gaussian_noise(c, 25, filename=os.path.basename(tgt)))[None]; y = to_tensor(c)[None]
        else:
            x, y = to_tensor(load_rgb_uint8(inp))[None], to_tensor(load_rgb_uint8(tgt))[None]
        x, y = x[..., :256, :256], y[..., :256, :256]
        with torch.no_grad():
            out = m(x)
        f = m.last_fields; mu = up(F.avg_pool2d(x, 16))
        X = x - f["L"] - mu
        gs = []
        if os.environ.get("INIT"):
            f = {"a": torch.ones_like(x), "d": torch.zeros_like(x), "L": torch.zeros_like(x)}; X = x - mu
        for blg in (False, True):
            a = f["a"].clone().requires_grad_(True)
            o = mu + f["d"] + (a * G(X) + a.detach() * (X - G(X)) if blg else a * X)
            torch.sqrt((o - y) ** 2 + 1e-6).mean().backward()
            gs.append(F.avg_pool2d(a.grad, 16).flatten() * 256)   # node-level gradient
        g0, g1 = gs
        rec["gplain"].append(1e3 * float(g0.mean())); rec["gblg"].append(1e3 * float(g1.mean()))
        rec["cos"].append(float(F.cosine_similarity(g0, g1, dim=0))); rec["ratio"].append(float(g1.norm() / g0.norm()))
        # headroom of the output: per-image per-channel DC offset, per-channel global affine, and a 1/16 smooth offset
        e = (y - out)
        rec["raw"].append(psnr(out, y))
        rec["off"].append(psnr(out + e.mean((2, 3), keepdim=True), y))
        o = out.flatten(2); t = y.flatten(2)
        om, tm = o.mean(-1, keepdim=True), t.mean(-1, keepdim=True)
        s = ((o - om) * (t - tm)).mean(-1, keepdim=True) / ((o - om) ** 2).mean(-1, keepdim=True)
        rec["aff"].append(psnr((s * (o - om) + tm).view_as(out), y))
        rec["lf16"].append(psnr(out + up(F.avg_pool2d(e, 16)), y))
    res[task] = {k: float(np.mean(v)) for k, v in rec.items()}
    print(task, " ".join(f"{k} {v:+.3f}" for k, v in res[task].items() if k in ("gplain","gblg","cos","ratio")))
json.dump(res, open(sys.argv[2], "w"), indent=1)
