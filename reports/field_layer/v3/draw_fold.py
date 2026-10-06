"""Architecture figure for FOLD-Net (src/models/fold.py; design reports/field_layer/v3/ARCH_DESIGN.md).

    python reports/field_layer/v3/draw_fold.py      # -> reports/field_layer/v3/fold_architecture.png

The bottom strip decomposes two real test images with the per-path TARGETS (src/models/fold.py::fl_targets) computed
from the ground truth -- an illustration of what each path is asked to explain, not a model output.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); os.chdir(REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from PIL import Image

from src.models.fold import FOLDNet, fl_targets, param_breakdown

OUT = Path(__file__).with_name("fold_architecture.png")
INK, MUTED, BG = "#1c2230", "#5d6577", "#ffffff"
ENC = ("#e3eaf6", "#3d5a8a")
MID = ("#cfdaf0", "#27406b")
FLD = ("#fff3d9", "#c07a12")      # field = light & atmosphere (gold)
LAY = ("#ece5fa", "#5b3fa0")      # layer = structure (violet)
CMP = ("#1f2a44", "#1f2a44")
OUTC = ("#e3f4e6", "#2f7a45")


def rbox(ax, x, y, w, h, col, lw=1.5, r=0.9, z=3, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.15,rounding_size={r}",
                                fc=col[0], ec=col[1], lw=lw, zorder=z, alpha=alpha))


def txt(ax, x, y, s, fs=9, c=INK, w=None, ha="center", va="center", z=6, **kw):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, zorder=z, **kw)


def arr(ax, p, q, c=INK, lw=1.4, ls="-", rad=0.0, ms=11, z=2):
    ax.annotate("", xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=ms,
                                connectionstyle=f"arc3,rad={rad}"))


def load(p, box):
    im = Image.open(p).convert("RGB").crop(box)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


# ------------------------------------------------------------------ real decompositions (targets from ground truth)
D = Path("data/test")
haze_I = load(D / "dehaze/sots_clean/input/0001_0.8_0.2.jpg", (48, 32, 48 + 368, 32 + 272))
haze_J = load(D / "dehaze/sots_clean/target/0001.png", (48, 32, 48 + 368, 32 + 272))
rain_I = load(D / "derain/rain100L/input/rain-001.png", (0, 0, 368, 272))
rain_J = load(D / "derain/rain100L/target/rain-001.png", (0, 0, 368, 272))
tH, tR = fl_targets(haze_I, haze_J), fl_targets(rain_I, rain_J)
np_img = lambda t: t[0].permute(1, 2, 0).clamp(0, 1).numpy()

pb_naf, pb_hsb = param_breakdown(FOLDNet(block="naf")), param_breakdown(FOLDNet(block="haar", alternate_shift=True))

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(22, 14.2), dpi=160, facecolor=BG)
fig.text(0.013, 0.978, "FOLD-Net", fontsize=30, weight="bold", color=INK, va="top")
fig.text(0.128, 0.9705, "Field-Over-Layer Decomposition  ·  an all-in-one restorer that inverts how images degrade",
         fontsize=15, color=MUTED, va="top")
# the equation, colour-coded by path
eq = [("I", INK), ("  =  t ⊙ J + b + L", MUTED), ("        ⟹        ", MUTED), ("Ĵ", INK), ("  =  ", INK),
      ("μ + d̄", FLD[1]), ("  +  ", INK), ("ā", FLD[1]), (" ⊙ ( I  −  ", INK), ("L̂", LAY[1]), ("  −  ", INK),
      ("μ", FLD[1]), (" )", INK)]
x0 = 0.013
for s, c in eq:
    t = fig.text(x0, 0.925, s, fontsize=19, color=c, va="top", weight="bold" if c != MUTED else None,
                 family="DejaVu Sans")
    fig.canvas.draw()
    x0 += t.get_window_extent().width / fig.bbox.width
fig.text(0.013, 0.893, "gold = FIELD path (light, atmosphere, colour: haze, low light, casts)      "
         "violet = LAYER path (structure: rain, noise, texture)      both always run -- one static graph, no routing",
         fontsize=11.5, color=MUTED, va="top")

ax = fig.add_axes([0.005, 0.345, 0.99, 0.535]); ax.set_xlim(0, 104); ax.set_ylim(-1, 58); ax.axis("off")

# lanes (soft backgrounds)
ax.add_patch(FancyBboxPatch((26.5, 40.5), 55.5, 15.2, boxstyle="round,pad=0.2,rounding_size=2.5",
                            fc=FLD[0], ec="none", alpha=0.55, zorder=0))
txt(ax, 27.8, 54.6, "FIELD PATH  ·  at 1/16 resolution  ·  0.76 M params", fs=10.5, c=FLD[1], w="bold", ha="left")
ax.add_patch(FancyBboxPatch((39.5, 3.0), 39.8, 34.5, boxstyle="round,pad=0.2,rounding_size=2.5",
                            fc=LAY[0], ec="none", alpha=0.45, zorder=0))
txt(ax, 40.6, 4.4, "LAYER PATH  ·  decoder back to full resolution  ·  1.11 M params", fs=10.5, c=LAY[1], w="bold",
    ha="left")
txt(ax, 1.2, 4.4, "SHARED ENCODER + MIDDLE  ·  14.3 M params", fs=10.5, c=ENC[1], w="bold", ha="left")

# input thumbnail
ax.imshow(np_img(haze_I), extent=(0.4, 8.8, 19.5, 29.5), zorder=4, aspect="auto")
ax.add_patch(Rectangle((0.4, 19.5), 8.4, 10, fill=False, ec=INK, lw=1.2, zorder=5))
txt(ax, 4.6, 31.0, "input  I", fs=11, w="bold")
txt(ax, 4.6, 17.6, "any degradation\n3 × H × W", fs=8.5, c=MUTED)

# hourglass body: slab height ~ spatial resolution
Y = 24.5
slabs = [("E0", 11.5, 3.2, 16, "24 ch\nH", "2×", ENC), ("E1", 17.0, 3.4, 11, "48 ch\nH/2", "2×", ENC),
         ("E2", 22.5, 3.6, 7.6, "96\nH/4", "4×", ENC), ("E3", 28.2, 3.8, 5.2, "192\nH/8", "8×", ENC)]
for name, x, w, h, sub, n, col in slabs:
    rbox(ax, x, Y, w, h, col, r=0.6)
    txt(ax, x, Y + 0.9 if h > 8 else Y + 0.5, name, fs=10.5, w="bold")
    txt(ax, x, Y - 1.6 if h > 8 else Y - 1.0, sub, fs=7.3, c=MUTED)
    txt(ax, x, Y - h / 2 - 1.3, n + " block", fs=7.5, c=ENC[1])
arr(ax, (8.9, Y), (11.5 - 1.7, Y), lw=1.5)
for (a, b) in [(11.5, 17.0), (17.0, 22.5), (22.5, 28.2)]:
    arr(ax, (a + 1.8, Y), (b - 1.8, Y), c=ENC[1], lw=1.3)
arr(ax, (30.2, Y), (32.6, Y), c=ENC[1], lw=1.3)
# middle hub
rbox(ax, 36.3, Y, 7.0, 4.2, MID, r=0.8, lw=1.8)
txt(ax, 36.3, Y + 0.7, "MIDDLE  11×", fs=9.5, w="bold")
txt(ax, 36.3, Y - 0.9, "384 ch · H/16", fs=7.5, c=MUTED)

# decoder (layer path)
dec = [("D3", 44.0, 3.8, 5.2, "192\nH/8", ""), ("D2", 49.8, 3.6, 7.6, "96\nH/4", ""),
       ("D1", 55.5, 3.4, 11, "48 ch\nH/2", "+ streak gate"), ("D0", 61.2, 3.2, 16, "24 ch\nH", "+ streak gate")]
arr(ax, (39.9, Y), (42.1, Y), c=LAY[1], lw=1.3)
for i, (name, x, w, h, sub, extra) in enumerate(dec):
    rbox(ax, x, Y, w, h, LAY, r=0.6)
    txt(ax, x, Y + 0.9 if h > 8 else Y + 0.5, name, fs=10.5, w="bold")
    txt(ax, x, Y - 1.6 if h > 8 else Y - 1.0, sub, fs=7.3, c=MUTED)
    txt(ax, x, Y - h / 2 - 1.3, "2× block" + ("\n" + extra if extra else ""), fs=7.5, c=LAY[1], va="top")
    if i < 3:
        arr(ax, (x + w / 2 + 0.1, Y), (dec[i + 1][1] - dec[i + 1][2] / 2 - 0.1, Y), c=LAY[1], lw=1.3)
# skips as arcs under the hourglass
for (ex, eh), (dx, dh) in zip([(11.5, 16), (17.0, 11), (22.5, 7.6), (28.2, 5.2)],
                              [(61.2, 16), (55.5, 11), (49.8, 7.6), (44.0, 5.2)]):
    arr(ax, (ex, Y - eh / 2 - 2.6), (dx, Y - dh / 2 - 2.6), c="#9aa3b5", lw=1.0, ls=(0, (3, 2.5)), rad=0.32, ms=8)
txt(ax, 36.3, 8.4, "skip connections (+)", fs=8, c="#8a93a6")

# layer head
rbox(ax, 68.3, Y, 6.2, 6.6, LAY, r=0.8)
txt(ax, 68.3, Y + 1.8, "L̂", fs=15, w="bold", c=LAY[1])
txt(ax, 68.3, Y - 1.0, "clip(conv 3×3)\n|L̂| ≤ 1", fs=7.6, c=MUTED)
arr(ax, (62.9, Y), (65.1, Y), c=LAY[1], lw=1.4)
rbox(ax, 75.6, Y, 6.2, 6.6, LAY, r=0.8)
txt(ax, 75.6, Y + 1.7, "high-pass", fs=9, w="bold", c=LAY[1])
txt(ax, 75.6, Y - 0.9, "P_hi L̂\n(exact projector:\nno low-freq leak)", fs=7.2, c=MUTED)
arr(ax, (71.5, Y), (72.4, Y), c=LAY[1], lw=1.4)

# field lane
FY = 47.5
arr(ax, (36.3, Y + 2.2), (36.3, FY - 3.3), c=FLD[1], lw=1.6)                 # middle -> field trunk input
txt(ax, 37.0, 36.0, "bottleneck", fs=7.5, c=FLD[1], ha="left")
arr(ax, (28.2, Y + 2.7), (33.2, FY - 2.6), c=FLD[1], lw=1.1, ls=(0, (3, 2)), rad=-0.15, ms=9)   # E3 readout
arr(ax, (22.5, Y + 3.9), (32.6, FY - 1.6), c=FLD[1], lw=1.1, ls=(0, (3, 2)), rad=-0.2, ms=9)    # E2 readout
txt(ax, 24.6, 34.8, "multi-scale\nreadout E2, E3", fs=7.3, c=FLD[1])
# physics stats from the input
arr(ax, (4.6, 32.4), (31.8, FY + 1.2), c=FLD[1], lw=1.2, ls=(0, (1.5, 2)), rad=-0.18, ms=9)
txt(ax, 0.6, 52.0, "physics priors from I:\nthumbnail  t = AvgPool16(I)\ndark channel on 16×16 patches",
    fs=8.5, c=FLD[1], ha="left")
rbox(ax, 36.0, FY, 8.2, 6.2, FLD, r=0.8)
txt(ax, 36.0, FY + 1.6, "gather", fs=9.5, w="bold")
txt(ax, 36.0, FY - 0.9, "concat → 1×1\n→ 160 ch", fs=7.4, c=MUTED)
rbox(ax, 46.2, FY, 8.6, 6.2, FLD, r=0.8)
txt(ax, 46.2, FY + 1.6, "field trunk", fs=9.5, w="bold")
txt(ax, 46.2, FY - 0.9, "3 blocks (LN)\n+ strip-pool gate", fs=7.4, c=MUTED)
arr(ax, (40.2, FY), (41.8, FY), c=FLD[1], lw=1.4)
# global token as a sun
SX = 0.62                                                   # x-units per y-unit for a round sun on this axes
ax.add_patch(Ellipse((56.6, FY), 2 * 3.3 * SX, 2 * 3.3, fc="#ffe3a3", ec=FLD[1], lw=1.8, zorder=3))
for k in range(12):
    th = k * np.pi / 6
    ax.plot([56.6 + 3.7 * SX * np.cos(th), 56.6 + 4.6 * SX * np.cos(th)], [FY + 3.7 * np.sin(th), FY + 4.6 * np.sin(th)],
            color=FLD[1], lw=1.4, zorder=3)
txt(ax, 56.6, FY + 0.8, "global", fs=9, w="bold")
txt(ax, 56.6, FY - 0.9, "GAP + GMP", fs=7.2, c=MUTED)
arr(ax, (50.6, FY), (54.3, FY), c=FLD[1], lw=1.4)
txt(ax, 56.6, FY - 5.6, "one per-image gain + offset\n(airlight, exposure, colour cast)", fs=7.6, c=FLD[1])
rbox(ax, 67.4, FY, 9.2, 6.2, FLD, r=0.8)
txt(ax, 67.4, FY + 1.6, "local + global field", fs=9.5, w="bold")
txt(ax, 67.4, FY - 0.9, "a = (1 + z/16)¹⁶ ∈ [0.25, 8]\nd ∈ [−1, 1],  K = 2 fields", fs=7.3, c=MUTED)
arr(ax, (58.9, FY), (62.7, FY), c=FLD[1], lw=1.4)
rbox(ax, 77.6, FY, 7.0, 6.2, FLD, r=0.8)
txt(ax, 77.6, FY + 1.6, "luminance blend", fs=9, w="bold")
txt(ax, 77.6, FY - 0.9, "ā, d̄ from 2 fields\nby brightness of I", fs=7.3, c=MUTED)
arr(ax, (72.1, FY), (74.0, FY), c=FLD[1], lw=1.4)

# compose
CX, CY = 91.2, 33.5
rbox(ax, CX, CY, 12.4, 13.5, CMP, r=1.2, lw=2)
txt(ax, CX, CY + 5.0, "COMPOSE", fs=12, w="bold", c="white")
txt(ax, CX, CY + 1.2, "Ĵ = μ + d̄\n   + ā ⊙ (I − L̂ − μ)", fs=10.5, c="white", w="bold")
txt(ax, CX, CY - 3.6, "one packed ×16 resize\n(15 ch), 8 full-res ops\ninit: ā = 1, d̄ = L̂ = 0 → Ĵ = I",
    fs=7.6, c="#c9d3e6")
arr(ax, (81.1, FY), (CX - 2.5, CY + 6.8), c=FLD[1], lw=2.0, rad=-0.25)
txt(ax, 86.8, 45.6, "ā, d̄", fs=10, c=FLD[1], w="bold")
arr(ax, (78.7, Y), (CX - 6.2, CY - 4.5), c=LAY[1], lw=2.0, rad=0.15)
txt(ax, 82.4, 25.1, "L̂", fs=11, c=LAY[1], w="bold")
# output thumbnail (illustration)
ax.imshow(np_img(haze_J), extent=(86.7, 95.7, 6.0, 16.7), zorder=4, aspect="auto")
ax.add_patch(Rectangle((86.7, 6.0), 9.0, 10.7, fill=False, ec=OUTC[1], lw=1.6, zorder=5))
arr(ax, (CX, CY - 6.8), (CX, 16.9), c=OUTC[1], lw=1.8)
txt(ax, 91.2, 4.6, "restored  Ĵ", fs=11, w="bold", c=OUTC[1])
txt(ax, 91.2, 2.9, "(shown: ground truth)", fs=7.5, c=MUTED)

# ------------------------------------------------------------------ bottom-left: what each path explains
fig.text(0.013, 0.332, "What each path is asked to explain", fontsize=14, weight="bold", color=INK, va="top")
fig.text(0.013, 0.310, "real test images; the targets come from src/models/fold.py::fl_targets with the ground truth "
         "in place of the teacher -- an illustration, not a model output", fontsize=9.5, color=MUTED, va="top")
cols = ["input  I", "field gain  ā   (gold > 1 lifts contrast)", "layer  |L̂|   (violet = structure removed)",
        "clean  J"]
rows = [("haze · SOTS", haze_I, haze_J, tH), ("rain · Rain100L", rain_I, rain_J, tR)]
W, H0, gx, gy = 0.128, 0.118, 0.006, 0.012
for r, (lab, I, J, t) in enumerate(rows):
    yb = 0.160 - r * (H0 + gy) + 0.0
    fig.text(0.013, yb + H0 / 2, lab, fontsize=10.5, weight="bold", color=INK, rotation=90, va="center",
             ha="center")
    ims = [np_img(I), t["a"][0].mean(0).numpy(), t["L"][0].abs().mean(0).numpy(), np_img(J)]
    for c, im in enumerate(ims):
        a2 = fig.add_axes([0.024 + c * (W + gx), yb, W, H0]); a2.axis("off")
        if c == 1:
            a2.imshow(im, cmap="YlOrBr", vmin=0.6, vmax=2.6)
            a2.text(0.02, 0.04, "mean ā = %.2f" % float(im.mean()), transform=a2.transAxes, fontsize=8.5,
                    color="white", weight="bold", bbox=dict(fc="#00000066", ec="none", pad=1.5))
        elif c == 2:
            a2.imshow(im, cmap="Purples", vmin=0, vmax=max(0.08, float(np.quantile(im, 0.995))))
        else:
            a2.imshow(im)
        if r == 0:
            fig.text(0.024 + c * (W + gx) + W / 2, yb + H0 + 0.006, cols[c], fontsize=9.5, color=MUTED,
                     ha="center", va="bottom")

# ------------------------------------------------------------------ bottom-right: three ideas + status
bx = fig.add_axes([0.575, 0.012, 0.415, 0.325]); bx.set_xlim(0, 100); bx.set_ylim(0, 100); bx.axis("off")
cards = [
    (FLD, "1  Global + local field",
     "The measured dehaze error is mostly ONE correction per image (+4.3 dB if fixed per image, per channel).\n"
     "A GAP+GMP 'sun' token adds a per-image gain/offset on top of the local 1/16 field; the field path gets its\n"
     "own 0.76 M params, a multi-scale readout and a dark-channel prior."),
    (LAY, "2  Band-limited gain gradient  (training only)",
     "Ĵ = m + a·G_σX + sg(a)·(X − G_σX): same forward value, but the gain only sees the smooth part of X,\n"
     "so noise and rain no longer reward the field for shrinking (a < 1). Removed at export: zero NPU cost."),
    (ENC, "3  Per-path teacher-forced targets",
     "From the AdaIR teacher's output, closed-form field targets (a*, d*) and a layer target L* (THEORY Alg. 1).\n"
     "The field is scored against L*, the layer against (a*, d*): neither path is paid for the other's job."),
]
for i, (col, title, body) in enumerate(cards):
    y = 88 - i * 26
    bx.add_patch(FancyBboxPatch((0.5, y - 20.5), 99, 22, boxstyle="round,pad=0.3,rounding_size=2.2", fc=col[0],
                                ec=col[1], lw=1.4))
    bx.text(3, y - 2.5, title, fontsize=11.5, weight="bold", color=col[1], va="center")
    bx.text(3, y - 12.5, body, fontsize=8.6, color=INK, va="center", linespacing=1.45)
bx.text(1, 5.5, "FOLD-NAF (S11 NAFBlock)  %.2f M params   ·   FOLD-HSB (HaarShrinkBlock)  %.2f M   ·   S11 16.63 M"
        % (pb_naf["total"] / 1e6, pb_hsb["total"] / 1e6), fontsize=9.3, color=INK, weight="bold")
bx.text(1, 0.8, "NPU-legal ops only (Conv, DW-Conv, Mul/Add, Sigmoid, Clip, Pool, Resize, DepthToSpace); "
        "FOLD-NAF training on qbits since 2026-09-29", fontsize=8.4, color=MUTED)

ax.set_xlim(0, 104); ax.set_ylim(-1, 58); ax.set_aspect("auto")
fig.savefig(OUT, dpi=160, facecolor=BG)
print("wrote", OUT)
