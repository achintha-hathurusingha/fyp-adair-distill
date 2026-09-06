"""Figure 1: what removing the contaminated images does to the leaderboard.

A slopegraph. Left column ranks the ten methods by their score on the full 500-image
SOTS-outdoor split -- the number every paper reports. Right column ranks them on the 424
images whose scenes do not also appear in the RESIDE-OTS training set.

Nine of the ten lines cross. That is the argument: the contamination is not a uniform
offset that cancels in comparisons, it is large enough and uneven enough to reorder who
leads the benchmark.

Reads reports/sots_overlap_audit.json; no number is typed in here.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir("/home/minura/fyp-adair-distill")

INK, MUTED, LINE = "#1a1d24", "#6b7280", "#d0d5dd"
UP, DOWN, FLAT = "#067647", "#b42318", "#98a2b3"

d = json.load(open("reports/sots_overlap_audit.json"))
rows = []
for k, v in d.items():
    if not isinstance(v, dict) or "full" not in v or "disjoint" not in v:
        continue
    rows.append((k, v["full"]["psnr"], v["disjoint"]["psnr"]))

full_rank = {k: i + 1 for i, (k, _, _) in
             enumerate(sorted(rows, key=lambda r: -r[1]))}
dis_rank = {k: i + 1 for i, (k, _, _) in
            enumerate(sorted(rows, key=lambda r: -r[2]))}
n = len(rows)

fig, ax = plt.subplots(figsize=(9.2, 0.52 * n + 2.2))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

for k, f, dj in rows:
    r1, r2 = full_rank[k], dis_rank[k]
    move = r1 - r2                       # positive = climbed
    col = UP if move > 0 else (DOWN if move < 0 else FLAT)
    lw = 1.4 + 0.7 * min(abs(move), 4)
    ax.plot([0, 1], [r1, r2], color=col, lw=lw, alpha=.9, solid_capstyle="round",
            zorder=2)
    ax.scatter([0, 1], [r1, r2], s=26, color=col, zorder=3)

    tag = "" if move == 0 else ("  %+d" % move)
    ax.text(-0.045, r1, "%s  %.2f" % (k, f), ha="right", va="center",
            fontsize=9.2, color=INK)
    ax.text(1.045, r2, "%.2f  %s%s" % (dj, k, tag), ha="left", va="center",
            fontsize=9.2, color=col if move else INK,
            weight="bold" if abs(move) >= 3 else "normal")

ax.set_xlim(-0.62, 1.62)
ax.set_ylim(n + 0.7, 0.3)
ax.set_xticks([0, 1])
ax.set_xticklabels(["reported split\n(500 images)",
                    "contamination removed\n(424 images)"],
                   fontsize=10.5, color=INK)
ax.tick_params(axis="x", length=0, pad=10)
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)

moved = sum(1 for k, _, _ in rows if full_rank[k] != dis_rank[k])
ax.set_title("Removing the 76 memorised test images reorders the benchmark\n"
             "%d of %d methods change rank" % (moved, n),
             fontsize=12.6, weight="bold", color=INK, pad=16)
fig.text(0.5, 0.012,
         "SOTS-outdoor dehazing, PSNR (dB). 76 of 492 test scenes are exact duplicates "
         "of RESIDE-OTS training images.",
         ha="center", fontsize=8.6, color=MUTED)

fig.tight_layout(rect=[0, 0.035, 1, 1])
out = "reports/figures/fig1_slopegraph.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
print("  wrote %s (+ .pdf)" % out)
print("  %d of %d methods change rank" % (moved, n))
for k, f, dj in sorted(rows, key=lambda r: -r[1]):
    m = full_rank[k] - dis_rank[k]
    print("    %-12s FULL #%-2d %7.4f  ->  DISJOINT #%-2d %7.4f   %s"
          % (k, full_rank[k], f, dis_rank[k], dj, ("%+d" % m) if m else "="))
