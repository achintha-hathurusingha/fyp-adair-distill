"""Is the teacher's mask rate FREQUENCY knowledge, or just a luminance/contrast proxy?

The rate is blind to additive noise (clean 0.1304 vs sigma-50 0.1317) yet separates haze
(0.2064) and rain (0.1527). Haze raises mean luminance and lowers contrast; rain raises
high-frequency energy. If the rate is predictable from first-order pixel statistics alone,
it is not frequency understanding and FSD would be distilling a brightness detector.

Regresses rate on (mean, std) and on true spectral features, and compares.
"""
import os, sys, glob
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import torch, numpy as np
from PIL import Image
from src.utils.config import REPO_ROOT
sys.path.insert(0, str(REPO_ROOT / "third_party" / "AdaIR"))
from net.model import AdaIR

sd = torch.load("weights_stable/models/adair3d_freqfix.pt", map_location="cpu",
                weights_only=False)
for k in ("state_dict", "params", "model", "net"):
    if isinstance(sd, dict) and k in sd:
        sd = sd[k]; break
sd = {k.replace("net.", "", 1).replace("module.", "", 1): v for k, v in sd.items()}
m = AdaIR(); m.load_state_dict(sd, strict=False); m = m.cuda().eval()
store = {}
for n_, mod in m.named_modules():
    if n_.endswith("rate_conv"):
        mod.register_forward_hook(
            lambda s, i, o, n=n_: store.setdefault(n, []).append(o.detach().float().cpu()))

rows = []
g = torch.Generator(device="cuda").manual_seed(0)


def add(x, tag):
    store.clear()
    with torch.no_grad():
        m(x)
    r = torch.cat([v[0].flatten() for v in store.values()]).mean().item()
    a = x[0].mean(0)
    F_ = torch.fft.fft2(a.float())
    mag = torch.fft.fftshift(F_.abs())
    H, W = mag.shape
    cy, cx = H // 2, W // 2
    yy, xx = torch.meshgrid(torch.arange(H, device=a.device) - cy,
                            torch.arange(W, device=a.device) - cx, indexing="ij")
    rad = (yy.float() ** 2 + xx.float() ** 2).sqrt()
    tot = mag.sum()
    hf = mag[rad > 0.35 * min(H, W) / 2].sum() / tot     # high-frequency energy fraction
    rows.append((tag, r, a.mean().item(), a.std().item(), hf.item()))


def load(p):
    v = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    v = v[:128, :128]
    return None if v.shape[0] < 128 or v.shape[1] < 128 else \
        torch.from_numpy(v).permute(2, 0, 1)[None].cuda()


for p in sorted(glob.glob("data/test/denoise/bsd68/*"))[:14]:
    x = load(p)
    if x is None:
        continue
    add(x, "clean")
    add((x + (25 / 255) * torch.randn(x.shape, device="cuda", generator=g)).clamp(0, 1), "noise25")
for p in sorted(glob.glob("data/test/derain/rain100L/input/*"))[:14]:
    x = load(p)
    if x is not None:
        add(x, "rain")
for p in sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[:14]:
    x = load(p)
    if x is not None:
        add(x, "haze")

import numpy as np
r = np.array([x[1] for x in rows]); mu = np.array([x[2] for x in rows])
sdv = np.array([x[3] for x in rows]); hf = np.array([x[4] for x in rows])
print("  n = %d samples" % len(rows))
for nm, v in (("mean luminance", mu), ("contrast (std)", sdv), ("HF energy fraction", hf)):
    c = np.corrcoef(r, v)[0, 1]
    print("  corr(rate, %-20s) = %+.3f" % (nm, c))

X = np.stack([mu, sdv, np.ones_like(mu)], 1)
b, *_ = np.linalg.lstsq(X, r, rcond=None)
r2_lum = 1 - ((r - X @ b) ** 2).sum() / ((r - r.mean()) ** 2).sum()
X2 = np.stack([hf, np.ones_like(hf)], 1)
b2, *_ = np.linalg.lstsq(X2, r, rcond=None)
r2_hf = 1 - ((r - X2 @ b2) ** 2).sum() / ((r - r.mean()) ** 2).sum()
print("\n  R^2 predicting rate from (mean, contrast) ONLY : %.3f" % r2_lum)
print("  R^2 predicting rate from HF energy fraction    : %.3f" % r2_hf)
print("  -> %s" % ("rate is largely a LUMINANCE/CONTRAST proxy, not frequency knowledge"
                   if r2_lum > 0.6 and r2_lum > r2_hf else
                   "rate carries information beyond first-order statistics"))
for tag in ("clean", "noise25", "rain", "haze"):
    v = [x[1] for x in rows if x[0] == tag]
    lm = [x[2] for x in rows if x[0] == tag]
    if v:
        print("    %-8s rate %.4f   mean-luminance %.4f" % (tag, np.mean(v), np.mean(lm)))
