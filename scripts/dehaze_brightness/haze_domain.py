import os, random, numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import REPO_ROOT, load_paths
D = load_paths()["data_root"]; D = D if os.path.isabs(D) else str(REPO_ROOT / D)
C = os.environ["CDD11_ROOT"]  # the CDD-11 test folder, e.g. <datasets>/CDD-11/test
def stats(pair):
    h, c = pair
    a = np.asarray(Image.open(h).convert("RGB"), np.float64) / 255
    g = np.asarray(Image.open(c).convert("RGB"), np.float64) / 255
    if a.shape != g.shape:
        H, W = min(a.shape[0], g.shape[0]), min(a.shape[1], g.shape[1]); a, g = a[:H, :W], g[:H, :W]
    x, y = g.ravel(), a.ravel()
    t = ((x - x.mean()) * (y - y.mean())).mean() / x.var()       # hazy ~= t*clean + A(1-t)
    A = (y.mean() - t * x.mean()) / (1 - t) if t < 0.98 else np.nan
    resid = y - (t * x + (y.mean() - t * x.mean()))
    fit = 1 - resid.var() / y.var()
    sat = lambda z: (z.max(-1) - z.min(-1)).mean()
    return dict(hazy=a.mean(), clean=g.mean(), t=t, A=A, r2=fit, sat_h=sat(a), sat_c=sat(g), px=a.shape[0] * a.shape[1])
sets = {}
tr = []
for p in ("part1", "part2", "part3", "part4"):
    tr += [(f"{D}/Train/Dehaze/synthetic/{p}/{f}", f"{D}/Train/Dehaze/clear/{f.split('_')[0]}.jpg") for f in os.listdir(f"{D}/Train/Dehaze/synthetic/{p}")]
random.seed(0); sets["RESIDE-OTS train (1500 sampled of %d)" % len(tr)] = random.sample(tr, 1500)
sets["SOTS test (sots_clean)"] = [(f"{D}/test/dehaze/sots_clean/input/{f}", f"{D}/test/dehaze/sots_clean/target/{f.split('_')[0]}.png") for f in sorted(os.listdir(f"{D}/test/dehaze/sots_clean/input"))]
sets["CDD-11 haze"] = [(f"{C}/haze/{f}", f"{C}/clear/{f}") for f in sorted(os.listdir(f"{C}/haze"))]
sets["CDD-11 low_haze"] = [(f"{C}/low_haze/{f}", f"{C}/clear/{f}") for f in sorted(os.listdir(f"{C}/low_haze"))]
q = lambda v: f"{np.nanmedian(v):.3f} [{np.nanpercentile(v,10):.2f}-{np.nanpercentile(v,90):.2f}]"
with ProcessPoolExecutor(12) as ex:
    for name, pairs in sets.items():
        R = list(ex.map(stats, pairs, chunksize=8))
        g = lambda k: np.array([r[k] for r in R], float)
        print(f"\n== {name}  n={len(R)}  median size {np.median(g('px'))/1e3:.0f} kpx")
        print(f"  mean brightness  hazy {g('hazy').mean()*255:6.1f}  clean {g('clean').mean()*255:6.1f}  clean-hazy {np.mean(g('clean')-g('hazy'))*255:+6.1f}/255")
        print(f"  transmission t   median [p10-p90] {q(g('t'))}   (1 = no haze)")
        print(f"  airlight A       median [p10-p90] {q(g('A'))}")
        print(f"  affine-model fit R^2 median {np.median(g('r2')):.3f}   saturation hazy {g('sat_h').mean():.3f} clean {g('sat_c').mean():.3f}")
