"""Visual degradation -> restoration comparison across 4 models, all 3 degradations.

Grid: rows = {denoise, derain, dehaze}; columns = degraded | 4 models | ground truth.
Each panel is labelled with its PSNR against the ground truth.

Samples come from build_dataset(), i.e. the exact same pipeline the eval harness uses,
so what is shown is what is scored.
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
from src.models.teacher_wrapper import load_teacher
from src.train.train import build_model
from src.utils.config import load_paths, teacher_checkpoint

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = "/home/minura/fyp-adair-distill/data"

# (label, checkpoint copied to /tmp)  -- copies made by the caller to avoid mid-write reads
STUDENTS = [
    ("S11-W24-KD\n16.63M (45k)", "/tmp/vc_s11.pth"),
    ("B0V3-KD-FEAT\n7.45M (90k)", "/tmp/vc_kdfeat.pth"),
    ("w16+KD LayerNorm\n7.45M (78k)", "/tmp/vc_ln.pth"),
]
TASKS = [
    ("denoise", os.path.join(DATA, "test/denoise/bsd68"), dict(sigma=25, seed_mode="filename"), 3),
    ("derain",  os.path.join(DATA, "test/derain/rain100L"), {}, 1),
    ("dehaze",  os.path.join(DATA, "test/dehaze/sots_clean"), {}, 4),
]


def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if m <= 0 else 10.0 * np.log10(1.0 / m)


def run(model_fn, x):
    """x: CHW float [0,1]. Pad to /8, run, crop back."""
    t = x[None].to(DEV)
    h, w = t.shape[-2:]
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        y = model_fn(t)
    return y[..., :h, :w].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()


print("loading teacher ...")
teacher = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)

def teacher_fn(t):
    try:
        return teacher(t)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return teacher.forward_tiled(t)

models = [("AdaIR teacher\n28.78M", teacher_fn)]
for label, ck in STUDENTS:
    if not os.path.exists(ck):
        print("  MISSING %s" % ck); continue
    d = torch.load(ck, map_location="cpu", weights_only=False)
    m = build_model(d["config"]).to(DEV).eval()
    m.load_state_dict(d["model"])
    models.append((label, m))
    print("  loaded %s  (it=%s)" % (label.split(chr(10))[0], d.get("iteration")))

ncol = 1 + len(models) + 1          # degraded + models + GT
fig, axes = plt.subplots(len(TASKS), ncol, figsize=(3.0 * ncol, 3.25 * len(TASKS)))

for r, (task, root, kw, idx) in enumerate(TASKS):
    ds = build_dataset(task, root, **kw)
    # datasets are iterables, not subscriptable -- walk to the chosen sample
    it = iter(ds)
    for _ in range(idx):
        next(it)
    name, deg, clean = next(it)
    gt = clean.permute(1, 2, 0).numpy()
    dg = deg.permute(1, 2, 0).numpy()

    panels = [("Degraded input", dg, psnr(dg, gt))]
    for label, mf in models:
        out = run(mf if callable(mf) else mf, deg)
        panels.append((label, out, psnr(out, gt)))
    panels.append(("Ground truth", gt, None))

    for c, (label, img, p) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(np.clip(img, 0, 1))
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(label, fontsize=9.5, weight="bold", pad=6)
        if p is not None:
            ax.set_xlabel("%.2f dB" % p, fontsize=9,
                          color="#1B5E20" if c > 0 else "#B71C1C")
        if c == 0:
            ax.set_ylabel(task.upper(), fontsize=11, weight="bold", labelpad=8)
    print("  %-8s %s  done" % (task, name))

fig.suptitle("Degradation → Restoration, all three tasks  ·  PSNR vs ground truth",
             fontsize=13, weight="bold", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.975])
out = "reports/figures/visual_comparison.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=115, bbox_inches="tight")
print("wrote", out)
