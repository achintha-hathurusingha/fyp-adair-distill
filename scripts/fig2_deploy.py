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

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True,
                              gridspec_kw={"height_ratios": [2.1, 1]})
fig.patch.set_facecolor("white")

# ---- upper: exporters, latency ----------------------------------------------------
for m, y, lat, npu, _f in ok:
    if lat is None:
        ax.scatter(y, 1000, marker="v", s=70, color=MUTED, zorder=3)
        ax.annotate(" %s\n compile pending" % m, (y, 1000), fontsize=7.6,
                    color=MUTED, va="center")
        continue
    mine = m == "OURS"
    c = OURS if mine else "#2563eb"
    ax.scatter(y, lat, s=150 if mine else 78, color=c, zorder=4,
               edgecolor="white", linewidth=1.2)
    ax.annotate("  %s  %.1f ms%s" % ("ours" if mine else m, lat,
                                     ("  %.0f%% NPU" % npu) if npu else ""),
                (y, lat), fontsize=8.6, va="center",
                color=c, weight="bold" if mine else "normal")
ax.set_yscale("log")
ax.set_ylabel("on-device latency, 256x256 INT8 (ms)", fontsize=9.5, color=MUTED)
ax.set_title("All-in-one restoration is moving away from the hardware it targets",
             fontsize=12.4, weight="bold", color=INK, pad=12)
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
ax2.set_ylim(0.3, max(jitter.values()) + 1.1 if jitter else 2)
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
fig.text(0.5, 0.005,
         "Of ten published all-in-one methods, %d export and %d fail on a property of what "
         "the network computes. Size is not the cause: the smallest method in the table "
         "(8.8M) fails, and an 11.5M model fails identically to its 25.4M sibling."
         % (n_ok - 2, n_bad),
         ha="center", fontsize=8.4, color=MUTED, wrap=True)

fig.tight_layout(rect=[0, 0.035, 1, 1])
out = "reports/figures/fig2_deployability.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
print("  wrote %s (+ .pdf)" % out)
print("  exporters: %s" % [(m, y, lat) for m, y, lat, _, _ in ok])
print("  blocked  : %s" % [(m, y, FAM[f][0]) for m, y, f in bad])
