"""Strip-pooling evidence: what the gate computes, per degradation, in a TRAINED net.

The gate is  x + fuse(conv_h(mean_W(reduce(x))) + conv_w(mean_H(reduce(x)))).
Its two halves are a row profile (one value per image row, global along W) and a
column profile (one value per column, global along H). This script pulls both out
of the converged S11-W24-KD and asks the question the design rationale implies:

    the gate was added for DEHAZE (a smooth, global, low-frequency field).
    Does it actually do more work on haze than on rain or noise?

Measured per task:
  contribution  ||residual|| / ||x||  -- how much the gate changes its input
  anisotropy    ||yh|| / (||yh||+||yw||) -- is it using rows, columns, or both

Figure: 3 degradations x 5 panels -- input, the feature entering the gate, the row
profile, the column profile, and the residual the gate actually adds.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

from src.data.datasets import build_dataset
from src.models.theory_blocks import StripPoolingGate
from src.train.train import build_model
from src.utils.config import load_paths
from pathlib import Path

RUN = "runs/s11_w24_kd/*/*"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = [
    ("denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename"), 3),
    ("derain", "test/derain/rain100L", {}, 1),
    ("dehaze", "test/dehaze/sots_clean", {}, 4),
]
N_STATS = 20
CAP = {}


def patched(self, x):
    y = self.reduce(x)
    yh = self.conv_h(y.mean(dim=3, keepdim=True))
    yw = self.conv_w(y.mean(dim=2, keepdim=True))
    res = self.fuse(yh + yw)
    CAP.setdefault(id(self), []).append(dict(
        x_rms=float(x.pow(2).mean().sqrt()),
        res_rms=float(res.pow(2).mean().sqrt()),
        yh_n=float(yh.pow(2).mean().sqrt()),
        yw_n=float(yw.pow(2).mean().sqrt()),
        feat=x.mean(1)[0].detach().cpu().numpy(),
        yh=yh.mean(1)[0].detach().cpu().numpy(),
        yw=yw.mean(1)[0].detach().cpu().numpy(),
        res=res.mean(1)[0].abs().detach().cpu().numpy()))
    return x + res


def root(rel):
    dr = Path(load_paths()["data_root"])
    return (dr if dr.is_absolute() else Path("/home/minura/fyp-adair-distill") / dr) / rel


def main():
    ck = torch.load(sorted(glob.glob(RUN + "/last.pth"))[-1], map_location="cpu",
                    weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    model.eval().to(DEV)
    gates = [m for m in model.modules() if isinstance(m, StripPoolingGate)]
    n_par = sum(p.numel() for g in gates for p in g.parameters())
    tot = sum(p.numel() for p in model.parameters())
    print("gates: %d   params: %d  (%.3f%% of %d)" % (len(gates), n_par, 100.0 * n_par / tot, tot))
    StripPoolingGate.forward = patched

    # ---------- population statistics ----------
    print("\n%-9s %14s %14s %12s" % ("task", "contribution", "anisotropy", "n"))
    print("-" * 52)
    stats = {}
    for task, rel, kw, _ in TASKS:
        ds = build_dataset(task, str(root(rel)), **kw)
        CAP.clear()
        with torch.no_grad():
            for i, (_n, deg, _c) in enumerate(ds):
                if i >= N_STATS:
                    break
                model(deg[None].to(DEV))
        rows = [r for v in CAP.values() for r in v]
        contrib = float(np.mean([r["res_rms"] / max(r["x_rms"], 1e-9) for r in rows]))
        aniso = float(np.mean([r["yh_n"] / max(r["yh_n"] + r["yw_n"], 1e-9) for r in rows]))
        stats[task] = dict(contribution=contrib, anisotropy=aniso, n=len(rows))
        print("%-9s %13.4f%% %13.3f %12d" % (task, 100 * contrib, aniso, len(rows)))

    # ---------- figure ----------
    fig, axes = plt.subplots(3, 5, figsize=(16.2, 9.4))
    for r, (task, rel, kw, idx) in enumerate(TASKS):
        ds = build_dataset(task, str(root(rel)), **kw)
        it = iter(ds)
        for _ in range(idx):
            next(it)
        name, deg, _clean = next(it)
        CAP.clear()
        with torch.no_grad():
            model(deg[None].to(DEV))
        c = CAP[id(gates[0])][0]                      # the bottleneck gate
        rgb = deg.permute(1, 2, 0).numpy()
        yh = c["yh"]; yw = c["yw"]
        panels = [
            ("Degraded input", np.clip(rgb, 0, 1), None),
            ("Feature into gate", c["feat"], "viridis"),
            ("Row profile  mean$_W$  (H,1)", np.repeat(yh, max(8, yh.shape[0] // 3), 1), "coolwarm"),
            ("Col profile  mean$_H$  (1,W)", np.repeat(yw, max(8, yw.shape[1] // 3), 0), "coolwarm"),
            ("|residual| the gate adds", c["res"], "magma"),
        ]
        for ci, (lab, img, cmap) in enumerate(panels):
            ax = axes[r, ci]
            ax.imshow(img, cmap=cmap, aspect="auto" if ci in (2, 3) else None)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(lab, fontsize=10.5, weight="bold", pad=6)
            if ci == 0:
                ax.set_ylabel(task.upper(), fontsize=12, weight="bold", labelpad=8)
            if ci == 4:
                ax.set_xlabel("contribution %.2f%%" % (100 * stats[task]["contribution"]),
                              fontsize=9.5, color="#B71C1C", weight="bold")
    fig.suptitle("The strip-pooling gate inside the trained student — one full-axis average "
                 "per direction, then a 3x1 / 1x3 conv\n"
                 "Row and column profiles are GLOBAL along the collapsed axis: every column "
                 "contributes to the row profile, and vice versa",
                 fontsize=12.5, weight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = "reports/figures/strip_pooling.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=115, bbox_inches="tight")
    print("\nwrote", out)

    Path("reports/strip_pooling.json").write_text(json.dumps(
        dict(gates=len(gates), params=n_par, total=tot, stats=stats), indent=2))
    print("wrote reports/strip_pooling.json")


if __name__ == "__main__":
    main()
