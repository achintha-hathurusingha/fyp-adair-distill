"""Architecture figure for FL-V2 (src/models/fieldlayer.py FieldLayerNet, arm FL-V2 in src/train/train.py).

    python reports/field_layer/draw_fl_v2.py      # -> reports/field_layer/fl_v2_architecture.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("fl_v2_architecture.png")

INK, MUTED = "#1f2430", "#5b6272"
AFF = ("#e3ebf4", "#46688c")     # affine + clip8 stages (full res, 1/2)
LN = ("#f7e6c9", "#a46a17")      # LayerNorm stages (1/4 .. 1/16)
FLD = ("#dcefdc", "#3b7a47")     # field head
LAY = ("#ebe1f3", "#684a8c")     # layer head output + projection
IO = ("#f1f1f1", "#6a6a6a")
CMP = ("#26304a", "#26304a")


def box(ax, x, y, w, h, text, col, fs=8.6, bold_first=True, tc=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=col[0], ec=col[1], lw=1.4, zorder=3))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x, y + h / 2 - 1.15, lines[0], ha="center", va="top", fontsize=fs + 0.6, weight="bold", color=tc, zorder=4)
        ax.text(x, y - 0.55, "\n".join(lines[1:]), ha="center", va="center", fontsize=fs, color=tc, zorder=4,
                linespacing=1.35)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4, weight="bold" if bold_first else None)


def arrow(ax, p, q, col=INK, lw=1.3, ls="-", rad=0.0, label=None, lpos=0.5, loff=(0, 0.9), lfs=7.4, head=True):
    ax.annotate("", xy=q, xytext=p, zorder=2,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=11, connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=lfs, color=MUTED, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6))


def poly(ax, pts, col=INK, lw=1.3, ls="-"):
    """Orthogonal wire through pts, arrowhead on the last segment."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=lw, ls=ls, zorder=2, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], col=col, lw=lw, ls=ls)


fig = plt.figure(figsize=(19, 13.2), dpi=170, facecolor="white")
ax = fig.add_axes([0.01, 0.30, 0.98, 0.64]); ax.set_xlim(0, 166); ax.set_ylim(-5, 62); ax.axis("off")
fig.text(0.012, 0.975, "FL-V2  ·  Field + Layer network", fontsize=19, weight="bold", color=INK, va="top")
fig.text(0.012, 0.947, "Inverts the formation model  I = t⊙J + b + L  →  Ĵ = μ + d̄ + ā ⊙ (I − L̂ − μ).   "
         "Static graph: both heads always run; the degradation lives only in the values of ā, d̄, L̂.   "
         "14.64 M params · width 24 · 1/16 bottleneck", fontsize=10.5, color=MUTED, va="top")

W, H = 15, 7.2
E = [(16, 45.5), (30, 38.5), (44, 31.5), (58, 24.5)]
D = [(100, 24.5), (114, 31.5), (128, 38.5), (142, 45.5)]
MID = (79, 17.5)

# input
box(ax, 16, 57, 13, 4.2, "Input  I   (3 × H × W)", IO, bold_first=True)
arrow(ax, (16, 54.9), (16, E[0][1] + H / 2), label="Conv 3×3 → 24", loff=(4.6, 0))

enc = [("E0 · 2 × BGBlock", "24 ch · H×W", "affine + clip8", AFF, "0.01 M"),
       ("E1 · 2 × BGBlock", "48 ch · H/2", "affine + clip8", AFF, "0.03 M"),
       ("E2 · 4 × BGBlock", "96 ch · H/4", "LayerNorm", LN, "0.24 M"),
       ("E3 · 8 × BGBlock", "192 ch · H/8", "LayerNorm", LN, "1.86 M")]
for (x, y), (t, a, b, c, p) in zip(E, enc):
    box(ax, x, y, W, H, f"{t}\n{a}\n{b}  ·  {p}", c)
for i in range(3):
    arrow(ax, (E[i][0] + 2, E[i][1] - H / 2), (E[i + 1][0] - W / 2, E[i + 1][1] + 0.6), rad=0.25,
          label="Conv 2×2 s2", loff=(-2.6, -1.4))
arrow(ax, (E[3][0] + 2, E[3][1] - H / 2), (MID[0] - 9.5, MID[1] + 0.8), rad=0.25, label="Conv 2×2 s2", loff=(-2.4, -1.6))

box(ax, MID[0], MID[1], 19, 8.2, "Middle · 12 × BGBlock\n384 ch · H/16\nLayerNorm  ·  10.90 M", LN)

dec = [("D3 · 2 × BGBlock", "192 ch · H/8", "LayerNorm", LN, "0.47 M"),
       ("D2 · 2 × BGBlock", "96 ch · H/4", "LayerNorm", LN, "0.12 M"),
       ("D1 · 2 × BGBlock", "48 ch · H/2", "affine + clip8", AFF, "0.03 M"),
       ("D0 · 2 × BGBlock", "24 ch · H×W", "affine + clip8", AFF, "0.01 M")]
for (x, y), (t, a, b, c, p) in zip(D, dec):
    box(ax, x, y, W, H, f"{t}\n{a}\n{b}  ·  {p}", c)
arrow(ax, (MID[0] + 9.5, MID[1] + 0.8), (D[0][0] - 2, D[0][1] - H / 2), rad=0.25,
      label="1×1 + PixelShuffle 2", loff=(3.4, -1.6))
for i in range(3):
    arrow(ax, (D[i][0] + W / 2, D[i][1] + 0.6), (D[i + 1][0] - 2, D[i + 1][1] - H / 2), rad=0.25,
          label="1×1 + PixelShuffle 2", loff=(3.6, -1.4))
# skips (additive)
for (ex, ey), (dx, dy) in zip(E, reversed(D)):
    arrow(ax, (ex + W / 2, ey), (dx - W / 2, dy), col="#8b93a3", lw=1.0, ls=(0, (4, 3)),
          label="skip (+)", lpos=0.5, loff=(0, 0.95), lfs=7)

# layer head output + projection
LO, HP = (142, 56.2), (159, 45.5)
box(ax, LO[0], LO[1], 20, 5.2, "L = 2σ(Conv3×3(·)) − 1\nbounded, |L| ≤ 1, zero-init", LAY)
arrow(ax, (D[3][0], D[3][1] + H / 2), (LO[0], LO[1] - 2.6))
box(ax, HP[0], HP[1], 13.2, 12.5, "High-pass\nprojection\nL̂ = L − U S⁻¹ D L\n\nD: AvgPool16\nS⁻¹: 7-tap sep.\nU: Up×16 bilinear\n(exact projector)", LAY, fs=7.8)
poly(ax, [(LO[0] + 10, LO[1]), (HP[0], LO[1]), (HP[0], HP[1] + 6.25)])

# compose
CP = (156, 16)
box(ax, CP[0], CP[1], 18.5, 13, "Compose\n(pivot form)\n\nĴ = μ + d̄\n  + ā ⊙ (I − L̂ − μ)\n\ninit: ā=1, d̄=0, L̂=0\n→ Ĵ = I", CMP, fs=8.4, tc="white")
arrow(ax, (HP[0], HP[1] - 6.25), (HP[0], CP[1] + 6.5), label="L̂", loff=(1.6, 0))
box(ax, 159, 2.2, 13.5, 3.8, "Output  Ĵ  (3 × H × W)", IO)
arrow(ax, (CP[0] + 7, CP[1] - 6.5), (CP[0] + 7, 4.1))

# field head
TH, FT, BK, TB = (30, 9), (60, 4.5), (86, 4.5), (117, 9.5)
box(ax, TH[0], TH[1], 17, 6.2, "Thumbnail  t = AvgPool16(I)\n3 ch · H/16\npivot  μ = Up×16(t)  (fixed)", FLD, fs=8)
box(ax, FT[0], FT[1], 19, 8.6, "Field trunk (H/16)\nconcat[bottleneck 384, t 3]\n→ 1×1 → 96 ch\n→ 2 × BGBlock (LN) + GAP·1×1", FLD, fs=8)
box(ax, BK[0], BK[1], 23, 8.6, "Bank of K = 4 heads (per RGB)\nz_k = clip(1×1)  →  a_k = (1 + z_k/16)¹⁶\n4 squarings · a_k ∈ [0.25, 4]\nd_k = 2σ(1×1) − 1  ∈ [−1, 1]", FLD, fs=8)
box(ax, TB[0], TB[1], 24, 10.5, "Tent blend at full res\nguide g = clip(1×1(I)) · 3  (init luminance)\nw_k = relu(1 − |g − k|)   Σ w_k = 1\nā = Σ w_k · Up×16(a_k)\nd̄ = Σ w_k · Up×16(d_k)", FLD, fs=8)
poly(ax, [(MID[0] - 4, MID[1] - 4.1), (MID[0] - 4, 11.5), (FT[0] + 3, 11.5), (FT[0] + 3, FT[1] + 4.3)])
ax.text(MID[0] - 3.3, 13.4, "bottleneck", fontsize=7.4, color=MUTED, ha="left")
arrow(ax, (TH[0] + 8.5, TH[1] - 1.5), (FT[0] - 9.5, FT[1] + 1.2), label="t", loff=(0, 1.1))
arrow(ax, (FT[0] + 9.5, FT[1]), (BK[0] - 11.5, BK[1]))
arrow(ax, (BK[0] + 11.5, BK[1]), (TB[0] - 12, TB[1] - 3), label="a_k, d_k", loff=(0, -1.6))
arrow(ax, (TB[0] + 12, TB[1] + 2.5), (CP[0] - 9.25, CP[1] + 1.5), label="ā, d̄", loff=(0, 1.2))
# mu wire under the field row
MUY = -1.2
ax.plot([TH[0] - 5, TH[0] - 5, 148.5], [TH[1] - 3.1, MUY, MUY], color=FLD[1], lw=1.3, zorder=2)
arrow(ax, (148.5, MUY), (148.5, CP[1] - 6.5), col=FLD[1])
ax.text(TH[0] - 4.2, MUY + 0.9, "μ", fontsize=9, color=FLD[1], weight="bold")
ax.text(147, 5.5, "μ", fontsize=9, color=FLD[1], weight="bold")

# input rail
RAIL = -3.6
for a, b in [((16 - 6.5, 57), (3, 57)), ((3, 57), (3, RAIL)), ((3, RAIL), (151.5, RAIL))]:
    ax.plot([a[0], b[0]], [a[1], b[1]], color=IO[1], lw=1.2, zorder=1)
ax.text(4, 30, "I", fontsize=10, color=IO[1], weight="bold")
arrow(ax, (3, TH[1]), (TH[0] - 8.5, TH[1]), col=IO[1], lw=1.2)
arrow(ax, (TB[0] - 4, RAIL), (TB[0] - 4, TB[1] - 5.25), col=IO[1], lw=1.2, label="I → g", loff=(2.6, -0.7))
arrow(ax, (151.5, RAIL), (151.5, CP[1] - 6.5), col=IO[1], lw=1.2)
ax.text(152.1, 5.5, "I", fontsize=9, color=IO[1], weight="bold")

# ----------------------------------------------------------------- BGBlock detail + legend + facts
bx = fig.add_axes([0.01, 0.015, 0.62, 0.27]); bx.set_xlim(0, 100); bx.set_ylim(0, 40); bx.axis("off")
bx.text(0.5, 38.5, "BGBlock  (bounded gated depthwise block — replaces the NAFBlock)", fontsize=12.5, weight="bold",
        color=INK, va="top")
bx.text(0.5, 34.2, "Every multiplicative factor is sigmoid-bounded (activation growth is linear, not polynomial); "
        "β, γ zero-init → identity block at init.", fontsize=9, color=MUTED, va="top")
y1, y2 = 22.5, 8.6
N1 = ("#fafafa", "#8a8a8a")
def sm(x, y, t, col=N1, w=8.6, h=5.2, fs=8.2):
    box(bx, x, y, w, h, t, col, fs=fs, bold_first=False)
# mixer row
sm(5, y1, "x", IO, w=5)
sm(16, y1, "Norm\n(affine+clip8 | LN)", w=11, fs=7.6)
sm(29, y1 + 4.5, "1×1  v", h=4.2); sm(40, y1 + 4.5, "DW 7×7", h=4.2)
sm(29, y1 - 4.5, "1×1  g", h=4.2); sm(40, y1 - 4.5, "σ", h=4.2, w=5)
sm(51, y1, "⊗", w=4.6, h=4.6, fs=11)
sm(61, y1, "1×1  o"); sm(72, y1, "× β\n(zero-init)", w=9)
sm(83, y1, "⊕", w=4.6, h=4.6, fs=11)
for p, q in [((7.5, y1), (10.5, y1)), ((40 + 4.3, y1 + 3), (51 - 1.8, y1 + 1.4)), ((40 + 2.5, y1 - 3.2), (51 - 1.8, y1 - 1.4)),
             ((33.3, y1 + 4.5), (35.7, y1 + 4.5)), ((33.3, y1 - 4.5), (37.5, y1 - 4.5)), ((53.3, y1), (56.7, y1)),
             ((65.3, y1), (67.5, y1)), ((76.5, y1), (80.7, y1))]:
    arrow(bx, p, q, lw=1.1)
arrow(bx, (21.5, y1 + 1.2), (24.7, y1 + 4.3), lw=1.1); arrow(bx, (21.5, y1 - 1.2), (24.7, y1 - 4.3), lw=1.1)
bx.plot([5, 5, 83, 83], [y1 + 2.6, y1 + 8.2, y1 + 8.2, y1 + 2.3], color=MUTED, lw=1.0, ls=(0, (3, 2)))
bx.text(90, y1, "spatial mixer", fontsize=8.5, color=MUTED, va="center")
# ffn row
arrow(bx, (83, y1 - 2.3), (83, y2 + 7.4), lw=1.1)
bx.plot([83, 8], [y2 + 7.4, y2 + 7.4], color=INK, lw=1.1)
arrow(bx, (8, y2 + 7.4), (8, y2 + 2.6), lw=1.1)
sm(8, y2, "Norm", w=7)
sm(22, y2 + 3.2, "1×1  fa", h=3.8); sm(22, y2 - 3.2, "1×1  fg → σ", h=3.8, w=10)
sm(36, y2, "⊗", w=4.6, h=4.6, fs=11)
sm(48, y2, "1×1  fo"); sm(61, y2, "× γ\n(zero-init)", w=9); sm(83, y2, "⊕", w=4.6, h=4.6, fs=11)
for p, q in [((11.5, y2 + 1), (17.7, y2 + 3)), ((11.5, y2 - 1), (17, y2 - 3)), ((26.3, y2 + 3), (34, y2 + 1.2)),
             ((27, y2 - 3), (34, y2 - 1.2)), ((38.3, y2), (43.7, y2)), ((52.3, y2), (56.5, y2)), ((65.5, y2), (80.7, y2))]:
    arrow(bx, p, q, lw=1.1)
bx.plot([4.5, 4.5, 83], [y2 + 7.4, y2 - 5.6, y2 - 5.6], color=MUTED, lw=1.0, ls=(0, (3, 2)))
arrow(bx, (83, y2 - 5.6), (83, y2 - 2.3), col=MUTED, lw=1.0)
bx.text(90, y2, "gated FFN", fontsize=8.5, color=MUTED, va="center")
bx.text(0.5, 0.2, "n = Norm(x);  x ← x + β · o( DW7(v(n)) ⊗ σ(g(n)) );   z = Norm(x);  x ← x + γ · fo( fa(z) ⊗ σ(fg(z)) )",
        fontsize=8.8, color=INK, family="DejaVu Sans Mono")

fx = fig.add_axes([0.645, 0.015, 0.345, 0.27]); fx.set_xlim(0, 100); fx.set_ylim(0, 40); fx.axis("off")
fx.text(0, 38.5, "Legend", fontsize=12.5, weight="bold", color=INK, va="top")
for i, (c, t) in enumerate([(AFF, "BGBlock stage, affine + clip8 (H, H/2)"), (LN, "BGBlock stage, LayerNorm (H/4 … H/16)  — FL-V2 change"),
                            (FLD, "Field head: smooth photometric part (haze, veil, cast)"),
                            (LAY, "Layer head: local structure (rain, noise, texture)")]):
    yy = 33.6 - i * 3.2
    fx.add_patch(FancyBboxPatch((0.5, yy - 1.2), 5, 2.4, boxstyle="round,pad=0.1,rounding_size=0.4", fc=c[0], ec=c[1], lw=1.3))
    fx.text(7.5, yy, t, fontsize=8.8, color=INK, va="center")
facts = ["What changed from FL-V1 → FL-V2",
         "•  LayerNorm in the 1/4–1/16 stages (FL-V1's norm-free blocks grew:",
         "    clamp engagement 8 → 52 %); full-res stages keep affine + clip",
         "•  Capacity matched to S11: enc [2,2,4,8], middle 12, dec [2,2,2,2]",
         "•  Bottleneck feature KD back on (feat_weight 0.01)",
         "Training: GT Charbonnier + AdaIR response KD + wavelet-subband",
         "loss on derain; 90k it, AdamW 1e-3 cosine, patch 128, batch 16×2",
         "NPU ops: Conv, DW-Conv, Mul/Add/Sub, Sigmoid, Clip, AvgPool, GAP,",
         "Resize, DepthToSpace, LN (low res only). No FFT, attention, routing."]
for i, t in enumerate(facts):
    bold = i in (0, 5, 7)
    fx.text(0, 19.6 - i * 2.05 if i < 5 else 19.6 - i * 2.05 - 0.7 * (1 + (i >= 7)), t, fontsize=8.6 if not bold else 9,
            color=INK if bold else MUTED, weight="bold" if i == 0 else None, va="top")

fig.savefig(OUT, dpi=170, facecolor="white")
print("wrote", OUT)
