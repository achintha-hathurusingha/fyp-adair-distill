"""Dark-channel-prior evidence: 5-image strips + quantitative channel statistics.

Strip per degradation: degraded input | R | G | B | DCP (the 4th input channel).
Statistics: does the DCP channel actually respond to haze, and only to haze?
"""
import glob, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
from src.data.datasets import build_dataset
from src.models.theory_blocks import dark_channel_prior

DATA = "/home/minura/fyp-adair-distill/data"
TASKS = [
    ("denoise", os.path.join(DATA, "test/denoise/bsd68"), dict(sigma=25, seed_mode="filename"), 3),
    ("derain",  os.path.join(DATA, "test/derain/rain100L"), {}, 1),
    ("dehaze",  os.path.join(DATA, "test/dehaze/sots_clean"), {}, 4),
]

def sample(task, root, kw, idx):
    ds = build_dataset(task, root, **kw)
    it = iter(ds)
    for _ in range(idx):
        next(it)
    return next(it)

# ---------------- figure: 3 tasks x 5 panels ----------------
fig, axes = plt.subplots(3, 5, figsize=(16.2, 9.6))
stats = []
for r, (task, root, kw, idx) in enumerate(TASKS):
    name, deg, clean = sample(task, root, kw, idx)
    d = dark_channel_prior(deg[None])[0, 0].numpy()          # DCP of the DEGRADED input
    c = dark_channel_prior(clean[None])[0, 0].numpy()        # DCP of the CLEAN target
    rgb = deg.permute(1, 2, 0).numpy()
    panels = [
        ("Degraded input  I", rgb, None),
        ("R channel", deg[0].numpy(), "Reds"),
        ("G channel", deg[1].numpy(), "Greens"),
        ("B channel", deg[2].numpy(), "Blues"),
        ("DCP  D(I)  — 4th channel", d, "inferno"),
    ]
    for cidx, (lab, img, cmap) in enumerate(panels):
        ax = axes[r, cidx]
        ax.imshow(np.clip(img, 0, 1), cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(lab, fontsize=10.5, weight="bold", pad=6)
        if cidx == 0:
            ax.set_ylabel(task.upper(), fontsize=12, weight="bold", labelpad=8)
        if cidx == 4:
            ax.set_xlabel("mean %.3f" % float(d.mean()), fontsize=9.5,
                          color="#B71C1C", weight="bold")
    stats.append((task, name, float(d.mean()), float(c.mean()),
                  float(d.mean()) - float(c.mean())))
    print("  %-8s %-18s DCP(degraded)=%.4f  DCP(clean)=%.4f  rise=%+.4f"
          % (task, name, stats[-1][2], stats[-1][3], stats[-1][4]))

fig.suptitle("The dark channel prior as a 4th input channel — degraded image, its R/G/B "
             "channels, and D(I)\nBright = high dark-channel value = locally hazy",
             fontsize=13, weight="bold", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = "reports/figures/dcp_channels.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=115, bbox_inches="tight")
print("wrote", out)

# ---------------- population statistics: is DCP haze-specific? ----------------
print("\n=== population statistics (n=20 per task) ===")
print("  %-8s %-16s %-16s %-14s" % ("task", "DCP degraded", "DCP clean", "rise (deg-clean)"))
POP = []
for task, root, kw, _ in TASKS:
    ds = build_dataset(task, root, **kw)
    dd, cc = [], []
    for i, (nm, deg, clean) in enumerate(ds):
        if i >= 20:
            break
        dd.append(float(dark_channel_prior(deg[None]).mean()))
        cc.append(float(dark_channel_prior(clean[None]).mean()))
    POP.append((task, np.mean(dd), np.std(dd), np.mean(cc), np.std(cc)))
    print("  %-8s %.4f +/- %.4f   %.4f +/- %.4f   %+.4f"
          % (task, np.mean(dd), np.std(dd), np.mean(cc), np.std(cc),
             np.mean(dd) - np.mean(cc)))
np.save("/tmp/dcp_pop.npy", np.array([(p[1], p[3]) for p in POP]))
