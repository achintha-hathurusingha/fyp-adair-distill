"""Dark-channel prior (He et al.) haze score of the GROUND-TRUTH images. Haze-free outdoor images have
a dark channel near 0 outside the sky; hazy ones do not. Score = mean of the 15x15 min-filtered
per-pixel RGB minimum, over pixels outside the brightest 10% (rough sky exclusion)."""
import os, json, numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import REPO_ROOT, load_paths
D = load_paths()["data_root"]; D = D if os.path.isabs(D) else str(REPO_ROOT / D)
def dc(path):
    a = np.asarray(Image.open(path).convert("RGB"), np.float64) / 255
    d = minimum_filter(a.min(-1), size=15)
    lum = a.mean(-1); keep = lum < np.quantile(lum, 0.9)
    return float(d[keep].mean())
rows = json.load(open(os.environ["S"] + "/s48_brightness.json"))["sets"]["dehaze_ema"]["rows"]
gts = sorted({r["name"].split("_")[0] for r in rows})
tr = sorted(os.listdir(f"{D}/Train/Dehaze/clear"))
with ProcessPoolExecutor(12) as ex:
    g = dict(zip(gts, ex.map(dc, [f"{D}/test/dehaze/sots_clean/target/{k}.png" for k in gts])))
    t = list(ex.map(dc, [f"{D}/Train/Dehaze/clear/{f}" for f in tr], chunksize=16))
b = np.array([r["b"] * 255 for r in rows]); s = np.array([g[r["name"].split("_")[0]] for r in rows])
p = np.array([r["psnr"] for r in rows]); po = np.array([r["psnr_off"] for r in rows])
print(f"GT dark-channel score: SOTS GT ({len(gts)} scenes) median {np.median(list(g.values())):.3f} | train clear ({len(tr)}) median {np.median(t):.3f}")
for thr in (0.10, 0.15, 0.20, 0.25):
    print(f"  share with score > {thr:.2f}:  SOTS GT {np.mean(np.array(list(g.values()))>thr):5.1%}   train clear {np.mean(np.array(t)>thr):5.1%}")
print(f"corr(GT haze score, S48 too-dark-by) over 424 images = {np.corrcoef(s, b)[0,1]:+.3f}")
q = np.quantile(s, [0, .25, .5, .75, 1])
print("GT haze-score quartile | n | S48 too dark by (/255) | S48 PSNR | PSNR after oracle offset")
for k in range(4):
    m = (s >= q[k]) & (s <= q[k + 1])
    print(f"  [{q[k]:.3f},{q[k+1]:.3f}]  {m.sum():3d}   {b[m].mean():+6.2f}   {p[m].mean():6.2f}   {po[m].mean():6.2f}")
for thr in (0.15, 0.20):
    m = s <= thr
    print(f"S48 on images whose GT score <= {thr:.2f} (n={m.sum()}): too dark by {b[m].mean():+.2f}/255, PSNR {p[m].mean():.2f}  | rest (n={(~m).sum()}): {b[~m].mean():+.2f}/255, PSNR {p[~m].mean():.2f}")
top = sorted(g.items(), key=lambda kv: -kv[1])[:12]
print("haziest GT scenes:", [(k, round(v, 3)) for k, v in top])
json.dump({"sots_gt": g, "train_clear": dict(zip(tr, t))}, open(os.environ["S"] + "/gt_haze.json", "w"))
