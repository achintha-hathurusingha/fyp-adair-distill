"""Is the global-context branch injecting a fixed blocky grid, or a smooth field?

Claim under test: nearest-neighbour upsampling from 1x1/2x2/4x4 back to the bottleneck
gives a piecewise-CONSTANT field, so the branch injects step edges at fixed positions that
carry no image information -- and dehaze, being mostly smooth gradients, pays for it.

Measured on the TRAINED S18 checkpoint: take what the branch actually adds,
y = mid_gctx(x) - x, and compare its blockiness against the same field produced with
bilinear upsampling. Blockiness = mean |difference| across block boundaries divided by mean
|difference| inside blocks. A smooth field scores ~1; a blocky one scores much higher.
"""
import glob, os, sys
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import numpy as np, torch, torch.nn.functional as F, yaml
from PIL import Image
from src.train.train import ARMS
from src.models.student_v3 import build_student_v3

m = build_student_v3(ARMS["S18-GCTX"]["norm"])
ck = sorted(glob.glob("runs/s18_gctx/*/*/last.pth"), key=os.path.getmtime)[-1]
sd = torch.load(ck, map_location="cpu", weights_only=False)
m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.get("model", sd).items()},
                  strict=False)
m = m.cuda().eval()
g = m.mid_gctx
print("  checkpoint: %s" % ck.split("/")[1])
print("  fuse weight absmax = %.5f  (0 would mean the branch is still inert)"
      % g.fuse.weight.abs().max().item())

cap = {}
def hook(mod, i, o):
    cap["x"] = i[0].detach()
g.register_forward_hook(hook)

imgs = sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[:12]
def load(p, n=256):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    a = a[:n, :n]
    return None if a.shape[0] < n or a.shape[1] < n else \
        torch.from_numpy(a).permute(2, 0, 1)[None].cuda()

def inject(x, mode):
    """Exactly the branch's arithmetic, with the upsampler swapped."""
    h, w = x.shape[-2], x.shape[-1]
    outs = [x]
    for s, conv in zip(g.scales, g.branch):
        p = F.adaptive_avg_pool2d(x, 1) if s == 1 else \
            F.avg_pool2d(x, kernel_size=max(int(h) // s, 1),
                         stride=max(int(h) // s, 1), ceil_mode=True)
        p = g.act(conv(p))
        if p.shape[-1] != w or p.shape[-2] != h:
            p = F.interpolate(p, size=(h, w), mode=mode,
                              **({} if mode == "nearest" else {"align_corners": False}))
        outs.append(p)
    return g.fuse(torch.cat(outs, dim=1))

def blockiness(y, block):
    """|step| across block boundaries vs |step| inside them. Smooth field -> ~1."""
    d = (y[..., :, 1:] - y[..., :, :-1]).abs()
    cols = torch.arange(d.shape[-1], device=d.device)
    on = ((cols + 1) % block == 0)
    if on.sum() == 0 or (~on).sum() == 0:
        return float("nan")
    return (d[..., on].mean() / d[..., ~on].mean().clamp_min(1e-9)).item()

res = {"nearest": [], "bilinear": []}
for p in imgs:
    x = load(p)
    if x is None:
        continue
    with torch.no_grad():
        m(x)
        bx = cap["x"]
        for mode in res:
            y = inject(bx, mode)
            res[mode].append(blockiness(y, max(bx.shape[-1] // 4, 2)))

print("  bottleneck spatial size: %d x %d, so the 4x4 branch replicates %d-wide blocks"
      % (cap["x"].shape[-2], cap["x"].shape[-1], max(cap["x"].shape[-1] // 4, 2)))
for mode, v in res.items():
    v = [q for q in v if q == q]
    print("  %-9s blockiness = %.3f  (1.0 = smooth; higher = hard edges on the block grid)"
          % (mode, sum(v) / len(v)))
r = (sum(res["nearest"]) / len(res["nearest"])) / (sum(res["bilinear"]) / len(res["bilinear"]))
print("  -> nearest is %.2fx blockier than bilinear on the same trained weights" % r)
