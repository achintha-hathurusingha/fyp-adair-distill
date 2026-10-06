import json, sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
from pathlib import Path
from src.train.train import build_model
from src.data.datasets import build_dataset
from src.utils.config import REPO_ROOT, load_paths
root = Path(load_paths()["data_root"]); root = root if root.is_absolute() else REPO_ROOT / root
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = build_model(ck["config"]); e = ck["ema"]; e = e.get("shadow", e)
m.load_state_dict({**ck["model"], **e}); m.eval().cuda()
edges = np.array([0, .2, .4, .6, .8, .9, 1.01])
sum_r = np.zeros(6); cnt = np.zeros(6); sum_sq = np.zeros(6)
byA, byB = {}, {}
with torch.no_grad():
    for name, deg, clean in build_dataset("dehaze", root / "test/dehaze/sots_clean"):
        p = m(deg.unsqueeze(0).cuda())[0].float().cpu().numpy()
        c = clean.numpy(); r = c - p
        y = c.mean(0)                              # clean luminance proxy
        k = np.digitize(y, edges) - 1
        for j in range(6):
            sel = k == j; rr = r[:, sel]
            sum_r[j] += rr.sum(); sum_sq[j] += (rr ** 2).sum(); cnt[j] += rr.size
        _, A, beta = name.split("_")[:3]
        byA.setdefault(A, []).append(r.mean()); byB.setdefault(beta, []).append(r.mean())
tot = cnt.sum(); mse = sum_sq.sum() / tot
print("clean-intensity bin | pixel share | mean residual (/255, +=too dark) | share of total MSE")
for j in range(6):
    print(f"[{edges[j]:.1f},{min(edges[j+1],1):.1f})  {cnt[j]/tot:6.1%}  {sum_r[j]/max(cnt[j],1)*255:+7.2f}  {sum_sq[j]/tot/mse:6.1%}")
print("by airlight A :", {a: (len(v), round(float(np.mean(v)) * 255, 2)) for a, v in sorted(byA.items())})
print("by beta       :", {b: (len(v), round(float(np.mean(v)) * 255, 2)) for b, v in sorted(byB.items())})
