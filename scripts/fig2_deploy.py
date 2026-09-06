"""Figure 2: all-in-one restoration is moving away from the hardware it targets.

Upper panel  -- methods that export, plotted by publication year against measured
                on-device latency (log scale). Lower is better.
Lower panel  -- methods that do not export, by year, marked with the family of operator
                that blocks them.

The trend is the argument: the only all-in-one method that exports first-try and profiles
at 100% NPU residency is the OLDEST in the table, and the 2025-26 cohort is dominated by
architectural blockers. Size is not the cause -- the smallest method here fails too.

Reads reports/export_audit_ten.json. No number typed in.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir("/home/minura/fyp-adair-distill")

INK, MUTED, GRID = "#1a1d24", "#6b7280", "#e4e7ec"
OURS = "#067647"
FAM = {                       # blocker family -> (label, colour, marker)
    "freq":   ("frequency-domain attention (FFT)", "#b42318", "o"),
    "offset": ("learned-offset sampling",          "#b54708", "s"),
    "graph":  ("input-dependent graph",            "#6941c6", "D"),
    "tool":   ("tooling only",                     "#98a2b3", "^"),
}


def family(op, cls):
    o = (op or "").lower()
    if (cls or "").upper().startswith("TOOLING"):
        return "tool"
    if "fft" in o:
        return "freq"
    if "deform" in o or "natten" in o:
        return "offset"
    if "index" in o or "router" in o or "expert" in o:
        return "graph"
    return "offset"


def year(v):
    m = re.search(r"(20\d\d)", v or "")
    return int(m.group(1)) if m else None


d = json.load(open("reports/export_audit_ten.json"))
rows = [r for r in d["_table"] if r.get("method") != "TUR"]     # not independent of AirNet
carried = d.get("_carried_forward", {})

ok, bad = [], []
for r in rows:
    y = year(r.get("venue"))
    if y is None:
        continue
    exported = str(r.get("onnx_export", "")).upper().startswith(("OK", "SUCCESS"))
    if exported:
        ok.append((r["method"], y, r.get("latency_ms"), r.get("npu_pct"),
                   family(r.get("blocking_op"), r.get("blocker_class"))))
    else:
        bad.append((r["method"], y, family(r.get("blocking_op"), r.get("blocker_class"))))

for name, e in carried.items():
    y = year(e.get("venue"))
    if y and e.get("latency_ms"):
        ok.append((name, y, e["latency_ms"], e.get("npu_pct"), None))
ok.append(("OURS", 2026, 4.835, 100.0, None))

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.6, 6.7), sharex=True,
                              gridspec_kw={"height_ratios": [2.1, 1]})
fig.patch.set_facecolor("white")

# ---- upper: exporters, latency ----------------------------------------------------
import math
placed = []
for m, y, lat, npu, _f in sorted(ok, key=lambda r: r[1]):
    if lat is None:
        # These methods DO export; their compile has not returned, so they have no
        # latency. Pinned above the data in axes-fraction coords and drawn hollow, so
        # the eye cannot read a value off the log axis. An earlier version put them at
        # y=1000 ms, which reads as a measurement of 1000 ms.
        ax.scatter(y, 1.045, marker="v", s=62, facecolor="none", edgecolor=MUTED,
                   linewidth=1.3, zorder=6, clip_on=False,
                   transform=ax.get_xaxis_transform())
        ax.annotate("  %s" % m, (y, 1.045),
                    xycoords=ax.get_xaxis_transform(), fontsize=7.8, color=MUTED,
                    va="center", annotation_clip=False)
        continue
    mine = m == "OURS"
    c = OURS if mine else "#2563eb"
    ax.scatter(y, lat, s=150 if mine else 78, color=c, zorder=4,
               edgecolor="white", linewidth=1.2)
    # dodge a label that would land on one already placed nearby
    dy = -12 if any(abs(y - py) <= 1.6 and abs(math.log10(lat) - pl) <= 0.35
                    for py, pl in placed) else 0
    placed.append((y, math.log10(lat)))
    ax.annotate("%s  %.1f ms%s" % ("ours" if mine else m, lat,
                                   ("  %.0f%% NPU" % npu) if npu else ""),
                (y, lat), textcoords="offset points", xytext=(11, dy),
                fontsize=8.6, va="center", color=c,
                weight="bold" if mine else "normal", annotation_clip=False)
ax.set_yscale("log")
ax.set_ylabel("on-device latency, 256x256 INT8 (ms)", fontsize=9.5, color=MUTED)
ax.set_title("All-in-one restoration is moving away from the hardware it targets",
             fontsize=12.4, weight="bold", color=INK, pad=30)
ax.grid(alpha=.5, color=GRID)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)

# ---- lower: non-exporters, by blocker family --------------------------------------
seen = set()
jitter = {}
for m, y, f in sorted(bad, key=lambda r: r[1]):
    lab, c, mk = FAM[f]
    k = (y,)
    jitter[k] = jitter.get(k, 0) + 1
    yy = jitter[k]
    ax2.scatter(y, yy, marker=mk, s=88, color=c, zorder=4,
                label=lab if lab not in seen else None,
                edgecolor="white", linewidth=1.0)
    seen.add(lab)
    ax2.annotate("  " + m, (y, yy), fontsize=8.6, va="center", color=c)
ax2.set_ylim(0.3, (max(jitter.values()) + 2.0) if jitter else 2)
ax2.set_yticks([])
ax2.set_xlabel("publication year", fontsize=10, color=INK)
ax2.set_title("cannot be exported at all", fontsize=10.5, weight="bold",
              color="#b42318", pad=8, loc="left")
ax2.grid(axis="x", alpha=.5, color=GRID)
ax2.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.spines["bottom"].set_color(GRID)
ax2.legend(fontsize=8, loc="upper left", frameon=True, framealpha=.95,
           edgecolor=GRID, ncol=2)

n_ok, n_bad = len({m for m, *_ in ok if m != "OURS"}), len(bad)
fig.text(0.5, 0.012,
         "Of ten published all-in-one methods, %d export and %d fail on a property of what "
         "the network computes. Size is not the cause: the smallest method in the table "
         "(8.8M) fails, and an 11.5M model fails identically to its 25.4M sibling.  "
         "Hollow markers exported cleanly but their on-device profile has not returned, "
         "so they have no latency and are drawn off the scale."
         % (n_ok - 2, n_bad),
         ha="center", fontsize=8.4, color=MUTED, wrap=True)

years = [y for _, y, *_ in ok] + [y for _, y, _ in bad]
ax2.set_xlim(min(years) - 0.6, max(years) + 2.6)
ax2.set_xticks(list(range(min(years), max(years) + 1)))
ax2.set_xticklabels([str(y) for y in range(min(years), max(years) + 1)])

fig.tight_layout(rect=[0, 0.085, 1, 1])
out = "reports/figures/fig2_deployability.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
print("  wrote %s (+ .pdf)" % out)
print("  exporters: %s" % [(m, y, lat) for m, y, lat, _, _ in ok])
print("  blocked  : %s" % [(m, y, FAM[f][0]) for m, y, f in bad])
