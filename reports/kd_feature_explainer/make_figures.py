"""Five explainer figures for S11's feature-KD term: forward pass, a toy forward
calculation, backprop through the loss and the adapter's 1x1 conv, backprop through
the upsample and the whole network, and one optimiser step.

Toy numbers are chosen by hand; every S11 figure quoted (shapes, weights, logged
feature-term values) comes from reports/kd_s11_methods.md and the seed-0 history.

    python reports/kd_feature_explainer/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
BLUE_T, ORANGE_T, AQUA_T, GRAY_T, RED_T = "#e6f0fc", "#fde8df", "#dcf4ea", "#f0efec", "#fbe6e6"
MONO = "DejaVu Sans Mono"
BACK = (0, (5, 3))          # dashed = backward pass, so it never relies on red alone


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.45, 8.55, title, fontsize=21, weight="bold", color=INK, va="center")
    ax.text(0.45, 8.12, subtitle, fontsize=12.5, color=INK2, va="center")
    return fig, ax


def box(ax, x, y, w, h, fill="white", edge=INK2, lw=1.6, ls="-", r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fill, ec=edge, lw=lw, ls=ls))


def t(ax, x, y, s, size=12, color=INK, mono=False, weight="normal", ha="center",
      va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, family=MONO if mono else None,
            weight=weight, ha=ha, va=va, **kw)


def arrow(ax, p0, p1, color=INK2, lw=1.8, ls="-", conn="arc3", mut=16):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=mut, color=color,
                                 lw=lw, linestyle=ls, connectionstyle=conn,
                                 shrinkA=0, shrinkB=0))


def back(ax, p0, p1, conn="arc3"):
    arrow(ax, p0, p1, color=RED, lw=2.0, ls=BACK, conn=conn)


def matrix(ax, x, ytop, rows, colw, rowh=0.38, size=14):
    """Numbers right-aligned in columns between drawn square brackets."""
    n, m = len(rows), len(rows[0])
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            t(ax, x + 0.12 + (j + 1) * colw, ytop - i * rowh, v, size, mono=True, ha="right")
    xr = x + 0.3 + m * colw
    top, bot = ytop + rowh * 0.55, ytop - (n - 1) * rowh - rowh * 0.55
    for xs in ([x + 0.1, x, x, x + 0.1], [xr - 0.1, xr, xr, xr - 0.1]):
        ax.plot(xs, [top, top, bot, bot], color=INK, lw=1.6, solid_capstyle="butt")


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- 1
def fig1_forward_overview():
    fig, ax = canvas("1 · Feature KD in S11: the forward pass",
                     "One 128 × 128 training patch. The teacher's bottleneck is the target; "
                     "a small adapter lifts the student's bottleneck into the teacher's space.")
    box(ax, 6.0, 7.05, 4.0, 0.62, fill=GRAY_T)
    t(ax, 8.0, 7.36, "degraded patch x   ·   3 × 128 × 128", 13)

    # Two network columns.
    for x0, fill, edge, head, stages in [
        (0.6, ORANGE_T, ORANGE, "TEACHER · AdaIR   (frozen · fp32 · no_grad)",
         [("Encoder", "48 → 96 → 192 channels"),
          ("latent  (bottleneck)", "z_T = 384 × 16 × 16   (1/8 res)"),
          ("Decoder → T(x)", "restored image = response target")]),
        (10.4, BLUE_T, BLUE, "STUDENT · w24   (trainable · bf16)",
         [("Encoder", "24 → 48 → 96 → 192 channels"),
          ("middle_blks  (bottleneck)", "h_S = 384 × 8 × 8   (1/16 res)"),
          ("Decoder → ŝ", "restored image = student output")])]:
        box(ax, x0, 2.35, 5.0, 4.6, fill=fill, edge=edge, lw=1.8)
        t(ax, x0 + 2.5, 6.63, head, 12.5, weight="bold")
        for i, (name, sub) in enumerate(stages):
            y = 5.45 - i * 1.4
            box(ax, x0 + 0.3, y, 4.4, 0.8, edge=edge)
            t(ax, x0 + 2.5, y + 0.53, name, 12.5, weight="bold")
            t(ax, x0 + 2.5, y + 0.23, sub, 11, color=INK2, mono=True)
            if i < 2:
                arrow(ax, (x0 + 2.5, y), (x0 + 2.5, y - 0.6))
    arrow(ax, (7.2, 7.05), (3.1, 6.95), conn="arc3,rad=0.15")
    arrow(ax, (8.8, 7.05), (12.9, 6.95), conn="arc3,rad=-0.15")

    # Adapter and feature loss.
    box(ax, 6.25, 3.85, 3.5, 1.45, fill=AQUA_T, edge=AQUA, lw=1.8)
    t(ax, 8.0, 5.0, "ADAPTER A  (training only)", 12, weight="bold")
    t(ax, 8.0, 4.58, "1×1 conv 384→384  on 8×8", 11, mono=True)
    t(ax, 8.0, 4.2, "bilinear ×2  → 16×16", 11, mono=True)
    arrow(ax, (10.7, 4.45), (9.75, 4.45))
    t(ax, 10.22, 4.65, "h_S", 12, mono=True)

    box(ax, 6.0, 2.35, 4.0, 0.85, fill=GRAY_T, edge=INK)
    t(ax, 8.0, 2.93, "L_feat = mean | A(h_S) − z_T |", 12.5, mono=True, weight="bold")
    t(ax, 8.0, 2.58, "1,572,864 numbers per batch of 16", 10.5, color=INK2)
    arrow(ax, (8.0, 3.85), (8.0, 3.2))
    t(ax, 8.12, 3.52, "A(h_S)  384 × 16 × 16", 10.5, mono=True, ha="left")
    arrow(ax, (5.3, 4.3), (6.0, 2.95), conn="arc3,rad=0.25")
    t(ax, 5.72, 3.9, "z_T", 12, mono=True)

    # Total objective.
    box(ax, 1.2, 0.5, 13.6, 1.1, fill="white", edge=INK, lw=1.8)
    for x, s, sub in [(2.6, "L =", ""), (4.7, "C(ŝ, y)", "ground truth"),
                      (7.9, "+ 1.0 · C(ŝ, T(x))", "response KD"),
                      (11.7, "+ 0.01 · L_feat", "feature KD")]:
        t(ax, x, 1.17, s, 17, mono=True, weight="bold")
        if sub:
            t(ax, x, 0.72, sub, 11, color=INK2)
    arrow(ax, (3.1, 2.65), (3.1, 1.6))
    arrow(ax, (12.9, 2.65), (12.9, 1.6))
    arrow(ax, (8.0, 2.35), (8.0, 1.6))
    t(ax, 3.2, 2.08, "T(x)", 12, mono=True, ha="left")
    t(ax, 13.0, 2.08, "ŝ", 12, mono=True, ha="left")
    t(ax, 15.55, 0.22, "C = Charbonnier.  Adapter: 147,840 parameters, never exported.",
      10, color=MUTED, ha="right")
    save(fig, "01_forward_overview.png")


# --------------------------------------------------------------------------- 2
def fig2_forward_numbers():
    fig, ax = canvas("2 · Forward calculation, value by value",
                     "Toy sizes so the arithmetic fits: 2 student numbers → 3 teacher numbers, "
                     "at one position.")
    # Left: what one position is.
    box(ax, 0.45, 0.45, 5.0, 7.3, fill=GRAY_T, edge=GRID)
    t(ax, 2.95, 7.4, "What the bar in your sketch is", 13, weight="bold")
    g0x, g0y, c = 0.85, 3.9, 0.3
    for i in range(8):
        for j in range(8):
            hl = (i, j) == (2, 5)
            ax.add_patch(Rectangle((g0x + j * c, g0y + i * c), c, c,
                                   fc=ORANGE if hl else "white", ec=MUTED, lw=0.7))
    t(ax, g0x + 1.2, g0y - 0.3, "z_T: 16 × 16 positions", 10.5, color=INK2)
    t(ax, g0x + 1.2, g0y - 0.6, "(drawn 8 × 8)", 10.5, color=INK2)
    bx, by = 4.05, 2.9
    box(ax, bx, by, 0.95, 4.1, edge=ORANGE, lw=1.8, r=0.05)
    for k, v in enumerate(["1.5", "1.0005", "−1.0", "⋮", "⋮"]):
        t(ax, bx + 0.475, by + 3.75 - k * 0.55, v, 10.5, mono=v != "⋮")
    t(ax, bx + 0.475, by + 0.7, "384", 11, weight="bold")
    t(ax, bx + 0.475, by + 0.38, "numbers", 10)
    arrow(ax, (g0x + 5.5 * c + 0.1, g0y + 2.5 * c), (bx, by + 3.2), color=ORANGE,
          conn="arc3,rad=-0.2")
    t(ax, 2.95, 2.25, "Every position holds one 384-number", 11, color=INK2)
    t(ax, 2.95, 1.95, "vector. The loss compares A(h_S) and z_T", 11, color=INK2)
    t(ax, 2.95, 1.65, "position by position, number by number:", 11, color=INK2)
    t(ax, 2.95, 1.35, "16 × 384 × 16 × 16 = 1,572,864 per batch.", 11, color=INK2)
    t(ax, 2.95, 0.85, "Right: one position, 3 numbers.", 11, weight="bold")

    # Right: the inputs.
    t(ax, 5.95, 7.4, "Inputs", 13, weight="bold", ha="left")
    for x, lab, col, rows, colw in [
        (6.0, "student h", BLUE, [["2.0"], ["−1.0"]], 0.75),
        (8.25, "adapter W  (3 × 2)", AQUA, [["0.5", "0.0"], ["1.0", "1.0"], ["−0.5", "2.0"]], 0.8),
        (11.45, "bias b", AQUA, [["0.1"], ["0.0"], ["−0.2"]], 0.75),
        (13.4, "teacher z", ORANGE, [["1.5"], ["1.0005"], ["−1.0"]], 1.1)]:
        ax.add_patch(Rectangle((x, 6.95), 0.35, 0.1, fc=col, ec="none"))
        t(ax, x + 0.45, 7.0, lab, 11.5, color=INK2, ha="left")
        matrix(ax, x, 6.62, rows, colw, rowh=0.34)

    # Step 1.
    box(ax, 5.9, 3.65, 9.7, 1.85, edge=AQUA)
    t(ax, 6.1, 5.23, "Step 1 · adapter:  A = W·h + b   (a 1×1 conv is this, at every position)",
      12.5, weight="bold", ha="left")
    for k, line in enumerate(["A₁ =  0.5·2.0 + 0.0·(−1.0) + 0.1  =   1.1",
                              "A₂ =  1.0·2.0 + 1.0·(−1.0) + 0.0  =   1.0",
                              "A₃ = −0.5·2.0 + 2.0·(−1.0) − 0.2  =  −3.2"]):
        t(ax, 6.3, 4.82 - k * 0.42, line, 13.5, mono=True, ha="left")

    # Step 2.
    box(ax, 5.9, 1.3, 9.7, 2.15, edge=INK2)
    t(ax, 6.1, 3.18, "Step 2 · compare with the teacher", 12.5, weight="bold", ha="left")
    rows = [("ch", "A", "z", "d = A − z", "|d|"),
            ("1", "1.1", "1.5", "−0.4", "0.4"),
            ("2", "1.0", "1.0005", "−0.0005", "0.0005"),
            ("3", "−3.2", "−1.0", "−2.2", "2.2")]
    xs = [6.5, 7.9, 9.5, 11.6, 13.9]
    for k, row in enumerate(rows):
        for x, cell in zip(xs, row):
            t(ax, x, 2.8 - k * 0.38, cell, 13, mono=True,
              weight="bold" if k == 0 else "normal", color=INK2 if k == 0 else INK)
    ax.plot([6.2, 15.3], [2.61, 2.61], color=GRID, lw=1)

    box(ax, 5.9, 0.35, 9.7, 0.75, fill=GRAY_T, edge=INK, lw=1.8)
    t(ax, 10.75, 0.72, "L_feat = (0.4 + 0.0005 + 2.2) / 3 = 0.86683   →   "
      "0.01 × 0.86683 = 0.0086683 added to L", 12, mono=True, weight="bold")
    save(fig, "02_forward_numbers.png")


# --------------------------------------------------------------------------- 3
def fig3_backward_adapter():
    fig, ax = canvas("3 · Backpropagation through the loss and the adapter",
                     "Chain rule, right to left, numbers from image 2. Each red number is "
                     "∂L/∂(quantity on that arrow) = the red number to its right × the factor "
                     "under it.")
    names = ["h, W, b", "A = W·h + b", "d = A − z", "|d|", "mean  (N = 3)", "× 0.01", "L"]
    edge_vars = ["A", "d", "|d|", "L_feat", "0.01·L_feat"]
    grads = ["−0.003333", "−0.003333", "+0.003333", "0.01", "1"]
    rule = ["× 1", "× sign(d)", "× 1/N", "× 0.01", ""]
    cx = [1.3 + i * 2.23 for i in range(7)]
    for i, n in enumerate(names):
        fill = AQUA_T if i in (0, 1) else GRAY_T
        box(ax, cx[i] - 0.92, 6.95, 1.84, 0.7, fill=fill, edge=INK2)
        t(ax, cx[i], 7.3, n, 12, mono=True)
    for i in range(6):
        a, b = cx[i] + 0.92, cx[i + 1] - 0.92
        arrow(ax, (a, 7.42), (b, 7.42))
        back(ax, (b, 7.08), (a, 7.08))
        if i >= 1:
            k = i - 1
            t(ax, (a + b) / 2, 7.75, edge_vars[k], 11, color=INK2, mono=True)
            t(ax, (a + b) / 2, 6.72, grads[k], 11, color=RED, mono=True, weight="bold")
            if rule[k]:
                t(ax, (a + b) / 2, 6.42, rule[k], 10.5, color=RED, mono=True)
    t(ax, (cx[0] + cx[1]) / 2, 6.72, "see below", 10.5, color=RED)
    t(ax, 15.55, 6.1, "per channel: all three d are negative, so sign(d) = −1 for each; "
      "d|x|/dx = +1 if x > 0, −1 if x < 0", 10.5, color=INK2, ha="right")

    box(ax, 0.45, 4.95, 15.1, 0.72, fill=RED_T, edge=RED)
    t(ax, 8.0, 5.31, "g = ∂L/∂A = 0.01 × sign(d) / N = 0.01 × (−1) / 3   →   "
      "g = [ −0.003333,  −0.003333,  −0.003333 ]", 13, mono=True, weight="bold")

    cols = [
        (0.45, "∂L/∂b   (adapter bias)",
         ["A_i = … + b_i", "so  ∂A_i/∂b_i = 1", "", "∂L/∂b = g"],
         ["[ −0.003333 ]", "[ −0.003333 ]", "[ −0.003333 ]"]),
        (5.55, "∂L/∂W   (adapter weights)",
         ["A_i = Σ_j W_ij·h_j + b_i", "so  ∂A_i/∂W_ij = h_j", "",
          "∂L/∂W_ij = g_i · h_j,   h = [2.0, −1.0]"],
         ["[ −0.006667  +0.003333 ]", "[ −0.006667  +0.003333 ]",
          "[ −0.006667  +0.003333 ]"]),
        (10.65, "∂L/∂h   (sent back into the student)",
         ["∂L/∂h_j = Σ_i W_ij · g_i   ( = Wᵀg )", "",
          "h₁: (0.5 + 1.0 − 0.5) × (−0.003333)", "h₂: (0.0 + 1.0 + 2.0) × (−0.003333)"],
         ["[ −0.003333 ]", "[ −0.010000 ]"]),
    ]
    for x0, head, lines, result in cols:
        box(ax, x0, 1.45, 4.9, 3.3, edge=AQUA if "h " not in head[:6] else BLUE)
        t(ax, x0 + 0.2, 4.45, head, 12.5, weight="bold", ha="left")
        for k, line in enumerate(lines):
            t(ax, x0 + 0.2, 3.95 - k * 0.38, line, 11, mono=True, ha="left")
        for k, line in enumerate(result):
            t(ax, x0 + 2.45, 2.3 - k * 0.33 + (0.17 if len(result) == 2 else 0), line,
              12.5, mono=True, color=RED, weight="bold")

    box(ax, 0.45, 0.3, 15.1, 0.95, fill=GRAY_T, edge=INK2)
    t(ax, 0.7, 0.95, "Check by nudging:  h₂ → h₂ + 0.0001  moves A by [0, +0.0001, +0.0002];  "
      "Σ|d| goes 2.6005 → 2.6002;  0.01·L_feat falls by 0.000001 = 0.01 × 0.0001  ✓",
      11, mono=True, ha="left")
    t(ax, 0.7, 0.57, "In S11, N = 1,572,864 per batch, so each |g_i| = 0.01/N ≈ 6.4 × 10⁻⁹ "
      "(then halved by 2-step gradient accumulation). The arithmetic is the same.",
      11, color=INK2, ha="left")
    save(fig, "03_backward_adapter.png")


# --------------------------------------------------------------------------- 4
def fig4_backward_upsample_and_network():
    fig, ax = canvas("4 · Backpropagation through the upsample, and through the whole network",
                     "Left: the ×2 bilinear step on a 1-D slice. Right: which parts of the "
                     "model receive which gradient.")
    # Left: upsample.
    box(ax, 0.45, 0.35, 7.5, 7.4, fill="white", edge=GRID)
    t(ax, 0.7, 7.4, "Bilinear ×2, forward then backward", 13, weight="bold", ha="left")
    oc = [1.25, 2.95, 4.65, 6.35]
    sc = {"a": 2.1, "b": 5.5}
    for k, (name, v) in enumerate([("a", "1.0"), ("b", "3.0")]):
        box(ax, sc[name] - 0.6, 6.3, 1.2, 0.6, fill=BLUE_T, edge=BLUE)
        t(ax, sc[name], 6.6, f"{name} = {v}", 12.5, mono=True)
    outs = ["1.0", "1.5", "2.5", "3.0"]
    for k, x in enumerate(oc):
        box(ax, x - 0.62, 4.75, 1.24, 0.6, fill=AQUA_T, edge=AQUA)
        t(ax, x, 5.05, outs[k], 12.5, mono=True)
    links = [("a", 0, "1", 0.72), ("a", 1, ".75", 0.72), ("a", 2, ".25", 0.3),
             ("b", 1, ".25", 0.3), ("b", 2, ".75", 0.72), ("b", 3, "1", 0.72)]
    for s, o, w, f in links:
        x0, x1 = sc[s], oc[o]
        ax.plot([x0, x1], [6.3, 5.35], color=MUTED, lw=1.2)
        t(ax, x0 + (x1 - x0) * f, 6.3 - 0.95 * f, w, 10.5, color=INK2,
          bbox=dict(fc="white", ec="none", pad=0.5))
    t(ax, 0.7, 4.42, "out₁ = .75·a + .25·b = 1.5     out₂ = .25·a + .75·b = 2.5",
      10.5, color=INK2, mono=True, ha="left")
    for k, (lab, vals, col) in enumerate([
            ("z", ["1.2", "1.4", "2.9", "3.1"], INK),
            ("d", ["−0.2", "+0.1", "−0.4", "−0.1"], INK),
            ("g", ["−.0025", "+.0025", "−.0025", "−.0025"], RED)]):
        y = 3.95 - k * 0.42
        t(ax, 0.55, y, lab, 12, mono=True, weight="bold", ha="left", color=col)
        for x, v in zip(oc, vals):
            t(ax, x, y, v, 12, mono=True, color=col,
              weight="bold" if col == RED else "normal")
    t(ax, 0.7, 2.6, "g = 0.01 · sign(d) / 4", 10.5, color=RED, mono=True, ha="left")
    box(ax, 0.65, 0.55, 7.1, 1.8, fill=RED_T, edge=RED)
    t(ax, 0.85, 2.05, "Same weights, arrows reversed: each student cell sums", 11, ha="left")
    t(ax, 0.85, 1.75, "the gradient of every output it fed.", 11, ha="left")
    t(ax, 0.85, 1.3, "∂L/∂a = 1(−.0025) + .75(+.0025) + .25(−.0025) = −0.00125",
      10.5, mono=True, ha="left", color=RED, weight="bold")
    t(ax, 0.85, 0.9, "∂L/∂b = .25(+.0025) + .75(−.0025) + 1(−.0025) = −0.00375",
      10.5, mono=True, ha="left", color=RED, weight="bold")
    t(ax, 7.6, 7.4, "in 2-D: a ~4×4 block", 10.5, color=INK2, ha="right")

    # Right: network map.
    box(ax, 8.6, 6.85, 6.9, 0.75, fill=GRAY_T, edge=INK, lw=1.8)
    t(ax, 12.05, 7.22, "L = C(ŝ, y) + 1.0·C(ŝ, T(x)) + 0.01·L_feat", 12.5, mono=True,
      weight="bold")
    nodes = {
        "F1": (8.75, 5.55, 3.2, 0.7, AQUA_T, AQUA, ["upsample ×2, backward", "(left panel)"]),
        "F2": (8.75, 4.15, 3.2, 0.95, AQUA_T, AQUA,
               ["1×1 conv, backward (image 3)", "→ ∂W, ∂b: AdamW", "updates the adapter"]),
        "G1": (12.2, 5.55, 3.2, 0.7, BLUE_T, BLUE, ["∂L/∂ŝ from GT", "and response terms"]),
        "G2": (12.2, 4.15, 3.2, 0.95, BLUE_T, BLUE,
               ["student decoder", "(trained by GT + response", "only, never by L_feat)"]),
        "M": (10.2, 2.95, 3.6, 0.7, "white", INK, ["h_S:  ⊕  the two gradients add"]),
        "S": (9.3, 1.75, 5.4, 0.7, BLUE_T, BLUE,
              ["middle_blks → encoder → intro conv", "get the summed gradient; AdamW updates them"]),
    }
    for key, (x, y, w, h, fill, edge, lines) in nodes.items():
        box(ax, x, y, w, h, fill=fill, edge=edge, lw=1.8 if key == "M" else 1.6)
        n = len(lines)
        for k, line in enumerate(lines):
            t(ax, x + w / 2, y + h / 2 + (n - 1) * 0.14 - k * 0.28, line, 10.5,
              weight="bold" if k == 0 else "normal")
    t(ax, 10.5, 6.55, "feature term", 10.5, color=RED, ha="left")
    t(ax, 13.95, 6.55, "GT + response", 10.5, color=RED, ha="left")
    back(ax, (10.35, 6.85), (10.35, 6.25))
    back(ax, (13.8, 6.85), (13.8, 6.25))
    back(ax, (10.35, 5.55), (10.35, 5.1))
    back(ax, (13.8, 5.55), (13.8, 5.1))
    back(ax, (10.35, 4.15), (11.1, 3.65))
    back(ax, (13.8, 4.15), (12.9, 3.65))
    back(ax, (12.0, 2.95), (12.0, 2.45))
    box(ax, 8.6, 0.35, 6.9, 1.05, fill=GRAY_T, edge=MUTED, ls=(0, (4, 3)))
    t(ax, 12.05, 1.08, "✗  Teacher AdaIR gets no gradient", 11.5, weight="bold")
    t(ax, 12.05, 0.68, "it runs under no_grad, so z_T and T(x) are fixed targets", 10.5,
      color=INK2)
    save(fig, "04_backward_upsample_network.png")


# --------------------------------------------------------------------------- 5
def fig5_update_step():
    fig, ax = canvas("5 · The update step, and why the distance's slope matters",
                     "Using the gradients from image 3. Left: one optimiser step and a second "
                     "forward pass. Right: what backprop multiplies by at each element.")
    box(ax, 0.45, 0.35, 7.9, 7.4, fill="white", edge=GRID)
    y = 7.4
    t(ax, 0.7, y, "a · Plain SGD would barely move", 12.5, weight="bold", ha="left")
    t(ax, 0.8, y - 0.42, "b₁ ← 0.1 − 0.001 × (−0.003333) = 0.1000033", 11.5, mono=True,
      ha="left")
    y = 6.35
    t(ax, 0.7, y, "b · AdamW, first step  (S11: lr 1e-3, betas 0.9 / 0.9)", 12.5,
      weight="bold", ha="left")
    for k, line in enumerate(["m = 0.1·g,  v = 0.1·g²  → bias-corrected m̂ = g, v̂ = g²",
                              "step = lr · m̂ / (√v̂ + 1e-8) ≈ lr · sign(g) = 0.001",
                              "weight decay lr·1e-4·w ≈ 5e-8: negligible here"]):
        t(ax, 0.8, y - 0.42 - k * 0.36, line, 11, mono=True, ha="left",
          color=INK if k < 2 else INK2)
    y = 4.65
    t(ax, 0.7, y, "c · New adapter values  (g < 0 → up, g > 0 → down)", 12.5,
      weight="bold", ha="left")
    for k, line in enumerate(["b: [0.1, 0.0, −0.2]    → [0.101, 0.001, −0.199]",
                              "W: [0.5,  0.0]  → [0.501, −0.001]",
                              "   [1.0,  1.0]  → [1.001,  0.999]",
                              "   [−0.5, 2.0]  → [−0.499, 1.999]"]):
        t(ax, 0.8, y - 0.42 - k * 0.34, line, 11, mono=True, ha="left")
    t(ax, 0.7, 2.85, "The student's weights step the same way, from ∂L/∂h (images 3–4)",
      10.5, color=INK2, ha="left")
    t(ax, 0.7, 2.58, "summed with the GT and response gradients.", 10.5, color=INK2, ha="left")
    box(ax, 0.65, 0.5, 7.5, 1.8, fill=GRAY_T, edge=INK)
    t(ax, 0.85, 2.02, "d · Forward again, same h = [2.0, −1.0]", 12.5, weight="bold", ha="left")
    for k, line in enumerate(["A: [1.1, 1.0, −3.2]      → [1.104, 1.004, −3.196]",
                              "d: [−0.4, −0.0005, −2.2] → [−0.396, +0.0035, −2.196]",
                              "L_feat: 0.866833 → 0.865167   (down 0.001667)  ✓"]):
        t(ax, 0.95, 1.62 - k * 0.36, line, 11, mono=True, ha="left",
          weight="bold" if k == 2 else "normal")

    # Right: slope chart.
    t(ax, 8.75, 7.4, "Slope of the per-element distance, ∂(distance)/∂d", 12.5,
      weight="bold", ha="left")
    t(ax, 8.75, 7.0, "Channel 2 overshot (−0.0005 → +0.0035): L1 pushes at full strength "
      "however close.", 10.5, color=INK2, ha="left")
    cax = fig.add_axes([8.95 / 16, 1.05 / 9, 6.45 / 16, 5.45 / 9], facecolor=SURFACE)
    d = np.linspace(-3, 3, 4001)
    curves = [("L1", np.sign(d), BLUE, "-"),
              ("Charbonnier ε = 1e-3", d / np.sqrt(d ** 2 + 1e-6), ORANGE, (0, (5, 3))),
              ("Charbonnier ε = 1", d / np.sqrt(d ** 2 + 1.0), AQUA, "-")]
    for lab, y_, col, ls in curves:
        cax.plot(d, y_, color=col, lw=2.2, ls=ls, label=lab)
    lab = dict(fc=SURFACE, ec="none", pad=1.5)
    cax.plot([-1.38, -1.38], [-1.35, 1.35], color=MUTED, lw=1, ls=(0, (2, 2)))
    cax.plot([1.38, 1.38], [0.08, 1.35], color=MUTED, lw=1, ls=(0, (2, 2)))
    cax.text(1.33, 1.2, "S11 mean |d| at 90k = 1.38", fontsize=9.5, color=INK2, bbox=lab,
             ha="right", va="center")
    cax.set_xlim(-3, 3)
    cax.set_ylim(-1.35, 1.35)
    cax.set_xlabel("d = A(h_S) − z_T", color=INK2, fontsize=11)
    cax.set_ylabel("slope (multiplies the gradient)", color=INK2, fontsize=11)
    cax.grid(color=GRID, lw=0.8)
    cax.axhline(0, color=MUTED, lw=0.8)
    for s in cax.spines.values():
        s.set_color(GRID)
    cax.tick_params(colors=INK2, labelsize=10)
    leg = cax.legend(loc="upper left", frameon=True, fontsize=10.5, labelcolor=INK)
    leg.get_frame().set(facecolor=SURFACE, edgecolor="none", alpha=1)
    cax.text(-2.95, -1.22, "L1 and ε = 1e-3 overlap everywhere\nexcept within ~0.007 of 0",
             fontsize=9.5, color=INK2, bbox=lab)
    cax.annotate("ε = 1: small errors get\nsmall pushes (like L2)", xy=(-0.35, -0.33),
                 xytext=(-2.9, 0.12), fontsize=9.5, color=INK2, bbox=lab,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))

    ins = cax.inset_axes([0.56, 0.06, 0.41, 0.4], facecolor="white")
    dz = np.linspace(-0.01, 0.01, 2001)
    for lab, fn, col, ls in [("L1", np.sign, BLUE, "-"),
                             ("e3", lambda x: x / np.sqrt(x ** 2 + 1e-6), ORANGE, (0, (5, 3))),
                             ("e1", lambda x: x / np.sqrt(x ** 2 + 1.0), AQUA, "-")]:
        ins.plot(dz, fn(dz), color=col, lw=1.8, ls=ls)
    for yv, col in [(-1.0, BLUE), (-0.4472, ORANGE), (-0.0005, AQUA)]:
        ins.plot([-0.0005], [yv], "o", ms=6, color=col, mec="white", mew=1.2)
    ins.text(-0.0003, -1.0, " −1", fontsize=8.5, color=INK, va="center")
    ins.text(-0.0003, -0.4472, " −0.447", fontsize=8.5, color=INK, va="center")
    ins.text(0.0004, 0.09, "−0.0005", fontsize=8.5, color=INK, va="bottom")
    ins.set_xlim(-0.01, 0.01)
    ins.set_ylim(-1.2, 1.2)
    ins.set_title("zoom: |d| < 0.01, dots = channel 2", fontsize=9, color=INK2)
    ins.tick_params(labelsize=8, colors=INK2)
    ins.set_xticks([-0.01, 0, 0.01])
    ins.grid(color=GRID, lw=0.6)
    for s in ins.spines.values():
        s.set_color(GRID)
    save(fig, "05_update_step.png")


if __name__ == "__main__":
    fig1_forward_overview()
    fig2_forward_numbers()
    fig3_backward_adapter()
    fig4_backward_upsample_and_network()
    fig5_update_step()
    print("wrote", *sorted(p.name for p in OUT.glob("0*.png")))
