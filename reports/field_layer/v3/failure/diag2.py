"""Is FOLD-NAF's dehaze darkening a train/test RESOLUTION mismatch of its global operators, or a generalisation gap?

For each model, on SOTS-clean (test) and on RESIDE-OTS training pairs, at the same images:
  full  -- the whole image in one forward (what validation does)
  tiled -- non-overlapping 128x128 tiles, the training patch size, stitched back
reporting PSNR and brightness bias (mean(out - gt)). Global pooling (GAP / GMP / strip pooling) sees a different
extent in the two modes; per-pixel convolutions do not (up to tile borders).
"""
import glob, os, random, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/minura/fyp-adair-distill"); os.chdir("/home/minura/fyp-adair-distill")
from src.train.train import build_model
from src.data.datasets import load_rgb_uint8, to_tensor
torch.set_num_threads(8)
D = os.path.dirname(os.path.abspath(__file__))
models = {"FOLD-NAF": os.path.join(D, "fold_naf_39k.pth"), "S11-FL": os.path.join(D, "s11fl_69k.pth"),
          "S11-W24-KD": "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"}
psnr = lambda a, b: float(10 * torch.log10(1 / F.mse_loss(a.clamp(0, 1), b).clamp_min(1e-12)))
T = 128

test = [(p, glob.glob(f"data/test/dehaze/sots_clean/target/{os.path.basename(p).split('_')[0]}.*")[0])
        for p in sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[::11]]
random.seed(0)
tr_all = sorted(glob.glob("data/Train/Dehaze/synthetic/part*/*"))
train = [(p, f"data/Train/Dehaze/clear/{os.path.basename(p).split('_')[0]}.jpg") for p in random.sample(tr_all, 40)]
train = [t for t in train if os.path.exists(t[1])]


def tiled(m, x):
    h, w = (x.shape[-2] // T) * T, (x.shape[-1] // T) * T
    x = x[..., :h, :w]
    t = x.unfold(2, T, T).unfold(3, T, T)                          # 1,3,nh,nw,T,T
    nh, nw = t.shape[2], t.shape[3]
    t = t.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, T, T)
    with torch.no_grad():
        o = torch.cat([m(t[i:i + 16]) for i in range(0, len(t), 16)])
    o = o.reshape(1, nh, nw, 3, T, T).permute(0, 3, 1, 4, 2, 5).reshape(1, 3, nh * T, nw * T)
    return o, (h, w)


for name, path in models.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"]); m.load_state_dict(ck["model"]); m.eval()
    for split, pairs in (("test", test), ("train", train)):
        rf, rt, bf, bt = [], [], [], []
        for p, q in pairs:
            x, y = to_tensor(load_rgb_uint8(p))[None], to_tensor(load_rgb_uint8(q))[None]
            hh, ww = min(x.shape[-2], y.shape[-2]), min(x.shape[-1], y.shape[-1]); x, y = x[..., :hh, :ww], y[..., :hh, :ww]
            ot, (h, w) = tiled(m, x)
            xc, yc = x[..., :h, :w], y[..., :h, :w]                  # same pixels for both modes
            with torch.no_grad():
                of = m(xc)
            rf.append(psnr(of, yc)); rt.append(psnr(ot, yc))
            bf.append(float((of.clamp(0, 1) - yc).mean())); bt.append(float((ot.clamp(0, 1) - yc).mean()))
        print(f"{name:11s} {split:5s} n={len(pairs):2d}  full {np.mean(rf):6.3f} (bias {np.mean(bf):+.4f})   "
              f"tiled-128 {np.mean(rt):6.3f} (bias {np.mean(bt):+.4f})   tiled-full {np.mean(rt) - np.mean(rf):+.3f}",
              flush=True)
