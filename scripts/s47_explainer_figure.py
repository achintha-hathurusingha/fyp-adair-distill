"""One-page visual explanation of S47-WAVSUB: where the wavelet part sits.

Top: the training-time data flow -- student (the deployed network), frozen teacher,
the three S11 loss terms, and the NEW wavelet-subband loss. Bottom, on Rain100L rain-016
with the trained S11-W24-KD seed-0 student: (a) the student's error and the rain mask,
(b) the 3-level Haar mosaic of that error with the three penalised subbands outlined,
(c) where the student-minus-teacher derain excess sits, per subband, from
reports/residual_localisation/diagnostics.json (3 seeds, 100 images) -- read, not typed.

    python scripts/s47_explainer_figure.py
"""
import json, math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.datasets import load_rgb_uint8, to_tensor       # noqa: E402
from src.losses.wavelet import haar_subbands                  # noqa: E402
from src.utils.config import load_paths                       # noqa: E402

OUT = REPO / "reports" / "residual_localisation" / "s47_wavelet_loss_explained.png"
NAME = "rain-016"
S11 = "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"
NEW, GREY, INK, STU, TEA = "#b5179e", "#98a2b3", "#101828", "#2a78d6", "#067647"
BANDS = [f"L{j}{o}" for j in range(1, 5) for o in "HVD"] + ["LL4"]


def box(ax, x, y, w, h, text, fc, ec, fs=8.5, bold=False, tc=INK, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, c=INK, ls="-", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=c, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def diagram(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
    ax.text(50, 54.2, "S47 adds NO layer to the student. The wavelet part is a TRAINING-ONLY loss "
            "on the student's error -- the deployed network is exactly the S11 architecture.",
            ha="center", fontsize=10.5, fontweight="bold", color=NEW)
    # input / GT
    box(ax, 0.5, 30, 10.5, 9, "degraded input x\n(rain / haze / noise)", "#f8fafc", GREY)
    box(ax, 55, 46.5, 10, 5, "clean target y", "#f8fafc", GREY)
    # student (deployed)
    ax.add_patch(FancyBboxPatch((14, 17), 34.5, 33, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#eef4fd", ec=STU, lw=2))
    ax.text(31.2, 48.2, "STUDENT  StudentV3-w24, 16.6M params  --  this is what runs on the NPU",
            ha="center", fontsize=8.8, fontweight="bold", color=STU)
    enc = [("stem\n+ dark-channel\nprior", 15.0, 38.5), ("enc0", 19.6, 35.5), ("enc1", 23.2, 32.5),
           ("enc2", 26.8, 29.5), ("enc3", 30.4, 26.5)]
    for t, x, y in enc:
        box(ax, x, y, 3.4 if t != enc[0][0] else 4.2, 4.2 if t != enc[0][0] else 6.5, t, "#dbe8fb", STU, fs=6.8)
    box(ax, 30.2, 18.6, 7.4, 5.2, "middle x12\n+ strip pooling\n(feature-KD hook)", "#dbe8fb", STU, fs=6.6)
    dec = [("dec0\n+ strip\npooling", 34.4, 26.5), ("dec1", 38.2, 29.5),
           ("dec2\n+ oriented\nstreak gate", 41.6, 32.5), ("dec3\n+ oriented\nstreak gate", 43.6, 39.8)]
    for t, x, y in dec:
        box(ax, x, y, 3.6 if t == "dec1" else 4.3, 5.4 if "\n" in t else 4.2, t, "#dbe8fb", STU, fs=6.1)
    for (x0, y0), (x1, y1) in [((34.2, 28.6), (34.6, 28.6))]:
        pass
    arrow(ax, (11, 34.5), (15, 41.5))
    # output
    box(ax, 52, 36, 9.5, 7, "restored\nimage  ŝ", "#eef4fd", STU, bold=True)
    arrow(ax, (47.8, 41.5), (52, 40))
    # teacher
    box(ax, 14, 3.5, 34.5, 8.5, "AdaIR TEACHER  (28.8M, frozen, fp32)  --  training only, never deployed",
        "#ecfdf3", TEA, fs=8.6, bold=True, tc=TEA)
    arrow(ax, (5.5, 30), (16, 12), rad=0.15)
    # loss column
    box(ax, 69, 44.5, 30, 5.6, "① ground-truth loss   Charbonnier(ŝ, y)", "#f8fafc", GREY, fs=8.4)
    box(ax, 69, 36.8, 30, 5.6, "② response KD ×1.0   Charbonnier(ŝ, T(x))", "#f8fafc", GREY, fs=8.4)
    box(ax, 69, 29.1, 30, 5.6, "③ feature KD ×0.01   | A(middle) − teacher latent |", "#f8fafc", GREY, fs=8.4)
    box(ax, 62.5, 1.5, 36.8, 23.5,
        "④  NEW in S47  --  wavelet-subband loss ×1.0\n(derain samples only)\n\n"
        "1. error  e = ŝ − y\n"
        "2. 3-level orthonormal Haar transform of e\n"
        "3. keep ONLY L1V, L2V, L3V\n    (vertical detail at 2, 4, 8 px)\n"
        "4. keep only coefficients over rain pixels\n    ( |x − y| > 8/255, dilated 1 px )\n"
        "5. Charbonnier on what is left",
        "#fdf2fa", NEW, fs=8.4, tc=INK, lw=2.2)
    arrow(ax, (61.5, 41), (69, 47.2)); arrow(ax, (61.5, 39.5), (69, 39.6)); arrow(ax, (57, 36), (70, 25), c=NEW, lw=2)
    arrow(ax, (65, 49), (69, 47.8), c=GREY); arrow(ax, (63.5, 46.5), (78, 25), c=NEW, lw=1.6, ls="--", rad=-0.1)
    arrow(ax, (48.5, 8), (69, 38), c=TEA, ls="--", rad=0.25)
    arrow(ax, (48.5, 6), (69, 30.2), c=TEA, ls="--", rad=0.18)
    arrow(ax, (37.6, 21.2), (69, 31.4), c=STU, ls=":", rad=-0.08)
    ax.text(52.2, 13.2, "T(x), teacher latent", fontsize=7.2, color=TEA)
    ax.text(49.5, 22.4, "adapter A (training only)", fontsize=7.2, color=STU)
    ax.text(58.8, 31.0, "ŝ, y, x", fontsize=7.4, color=NEW)


def main():
    root = Path(load_paths()["data_root"]); root = (root if root.is_absolute() else REPO / root) / "test/derain/rain100L"
    clean_u = load_rgb_uint8(root / "target" / f"{NAME}.png"); rain_u = load_rgb_uint8(root / "input" / f"{NAME}.png")
    from src.train.train import build_model
    ck = torch.load(REPO / S11, map_location="cpu", weights_only=False)
    m = build_model(ck["config"]); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        y = m(to_tensor(rain_u)[None])[0].clamp(0, 1).permute(1, 2, 0).double().numpy()
    clean = clean_u / 255.0
    e = (y - clean).mean(axis=2)
    d = np.abs(rain_u / 255.0 - clean).max(axis=2)
    mask = F.max_pool2d(torch.from_numpy((d > 8 / 255).astype(np.float64))[None, None], 3, 1, 1)[0, 0].numpy() > 0
    b = {k: v[0, 0].numpy() for k, v in haar_subbands(torch.from_numpy(e)[None, None], 3).items()}
    H, W = e.shape
    def nz(k):
        v = np.abs(b[k]); return np.clip(v / (np.percentile(v, 99.5) + 1e-12), 0, 1)
    A = nz("LL3")
    for j in (3, 2, 1):
        A = np.block([[A, nz(f"L{j}V")], [nz(f"L{j}H"), nz(f"L{j}D")]])
    # excess share per subband (3 seeds), from the diagnostics
    R = json.load(open(REPO / "reports/residual_localisation/diagnostics.json"))["rows"]
    by = {}
    for r in R:
        if r["task"] == "derain":
            by.setdefault(r["model"], {})[r["name"]] = r
    T = by["teacher"]; share = np.zeros(13)
    for s in ("S11-s0", "S11-s1", "S11-s2"):
        S = by[s]; tot = sum(sum(S[n]["E"]) - sum(T[n]["E"]) for n in T)
        share += np.array([sum(S[n]["E"][i] - T[n]["E"][i] for n in T) for i in range(13)]) / tot / 3

    fig = plt.figure(figsize=(17, 13.5))
    diagram(fig.add_axes([0.02, 0.42, 0.96, 0.56]))
    ax1 = fig.add_axes([0.03, 0.04, 0.30, 0.33]); ax2 = fig.add_axes([0.36, 0.04, 0.30, 0.33])
    ax3 = fig.add_axes([0.71, 0.07, 0.27, 0.28])
    ax1.imshow(np.abs(e), cmap="inferno", vmax=np.percentile(np.abs(e), 99.5))
    ax1.contour(mask, levels=[0.5], colors="#38bdf8", linewidths=0.4)
    ax1.set_title("(a) student error |ŝ − y| on rain-016 (S11-W24-KD)\nblue outline = rain pixels the new loss looks at", fontsize=9.5)
    ax1.axis("off")
    ax2.imshow(A, cmap="inferno"); ax2.axis("off")
    for j in (1, 2, 3):
        hj, wj = H / 2 ** j, W / 2 ** j
        ax2.add_patch(Rectangle((wj - 0.5, -0.5), wj, hj, fill=False, ec=NEW, lw=2.4))
        ax2.text(wj + wj / 2, hj / 2, f"L{j}V", color="white", fontsize=11 - j, fontweight="bold",
                 ha="center", va="center", bbox=dict(fc=NEW, ec="none", alpha=0.85, pad=1.5))
    ax2.set_title("(b) Haar transform of that error: the loss penalises ONLY\nthe three outlined vertical-detail subbands (inside the rain mask)", fontsize=9.5)
    cols = [NEW if BANDS[i].endswith("V") and BANDS[i] != "L4V" else "#cbd5e1" for i in range(13)]
    ax3.bar(range(13), 100 * share, color=cols)
    ax3.set_xticks(range(13)); ax3.set_xticklabels(BANDS, rotation=60, fontsize=8)
    ax3.set_ylabel("% of student-minus-teacher\nderain error (3 seeds, 100 images)", fontsize=8.5)
    ax3.set_title("(c) why these three: L1V + L2V + L3V hold %.0f%%\nof the student's excess derain error" % (100 * sum(share[[1, 4, 7]])), fontsize=9.5)
    for i in (1, 4, 7):
        ax3.text(i, 100 * share[i] + 0.6, "%.1f" % (100 * share[i]), ha="center", fontsize=8, color=NEW)
    ax3.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT, dpi=110); plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
