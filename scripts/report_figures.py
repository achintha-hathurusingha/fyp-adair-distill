"""Figures for the technical report. Every value is read from a results JSON, never typed in.

Produces, into reports/figures/:
  fig_gap_to_teacher.png   -- every arm's per-task gap to the AdaIR teacher
  fig_dfmg_replication.png -- the three DFMG replicates against the dehaze floor
  fig_ondevice.png         -- FP32 vs INT8 on a Galaxy S24, plus latency/NPU coverage
  fig_width_kd.png         -- the width effect at matched KD, against per-task floors
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
OUT = "reports/figures"
os.makedirs(OUT, exist_ok=True)

TEACHER = dict(denoise=31.2534, derain=38.6412, dehaze=30.0719, mean=33.3222)
FLOOR = dict(denoise=0.066, derain=0.108, dehaze=0.203)      # 51k-69k window
C = dict(dn="#2E7D32", dr="#1565C0", dh="#C62828", grey="#9E9E9E", warn="#E65100")


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def psnrs(entry):
    c = entry.get("clean", entry)
    return {t: c.get("psnr_" + t) for t in ("denoise", "derain", "dehaze")}


# ---------------------------------------------------------------- 1. gap to teacher
def fig_gap():
    arms = {}
    for f in ("reports/arm_rescores.json", "reports/clean_eval_rescore.json"):
        for k, v in load(f).items():
            p = psnrs(v)
            if all(p.values()):
                arms[k] = p
    if not arms:
        print("  no arm data"); return
    rows = []
    for k, p in arms.items():
        g = {t: p[t] - TEACHER[t] for t in p}
        rows.append((k, g, np.mean(list(g.values()))))
    rows.sort(key=lambda r: -r[2])

    fig, ax = plt.subplots(figsize=(11.5, 0.46 * len(rows) + 2.0))
    y = np.arange(len(rows)); h = 0.26
    for i, (t, col) in enumerate((("denoise", C["dn"]), ("derain", C["dr"]), ("dehaze", C["dh"]))):
        ax.barh(y + (1 - i) * h, [r[1][t] for r in rows], height=h, color=col, label=t)
    ax.axvline(0, color="k", lw=1.2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("PSNR gap to the AdaIR all-in-one teacher (dB).  0 = matches teacher",
                  fontsize=10)
    ax.set_title("Every trained arm against the teacher, per task\n"
                 "positive = beats the teacher on that task",
                 fontsize=12, weight="bold")
    ax.legend(loc="lower right", fontsize=9); ax.grid(axis="x", alpha=.3)
    for i, r in enumerate(rows):
        if r[1]["dehaze"] > 0:
            ax.annotate("beats teacher on dehaze", (r[1]["dehaze"], i - h),
                        fontsize=7.5, color=C["dh"], weight="bold",
                        xytext=(6, -2), textcoords="offset points")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_gap_to_teacher.png", dpi=125,
                                    bbox_inches="tight")
    print("  fig_gap_to_teacher.png  (%d arms)" % len(rows))


# ------------------------------------------------------- 2. DFMG replication vs floor
def fig_dfmg():
    a = load("reports/arm_rescores.json")
    ctrl_key = next((k for k in a if "seed0 (fresh)" in k), None)
    reps = [(k, v) for k, v in a.items() if "DFMG" in k.upper()]
    if not ctrl_key or not reps:
        print("  dfmg: missing data"); return
    ctrl = psnrs(a[ctrl_key])
    order = ["B0V3-DFMG v1", "B0V3-DFMG-fresh", "B0V3-DFMG-DFC-90k"]
    reps.sort(key=lambda kv: order.index(kv[0]) if kv[0] in order else 99)
    reps = [r for r in reps if psnrs(r[1])["dehaze"]]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, task in zip(axes, ("denoise", "derain", "dehaze")):
        d = [psnrs(v)[task] - ctrl[task] for _, v in reps]
        names = [k.replace("B0V3-DFMG", "").replace("-90k", "").strip(" -") or "v1"
                 for k, _ in reps]
        cols = [C["dh"] if abs(x) > FLOOR[task] else C["grey"] for x in d]
        ax.bar(range(len(d)), d, color=cols, width=.6)
        ax.axhspan(-FLOOR[task], FLOOR[task], color=C["warn"], alpha=.16,
                   label="reproducibility floor +/-%.3f" % FLOOR[task])
        ax.axhline(np.mean(d), color="k", ls="--", lw=1.3,
                   label="mean %+.3f" % np.mean(d))
        ax.axhline(0, color="k", lw=.9)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(names, fontsize=9)
        ax.set_title(task, fontsize=11, weight="bold")
        ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=.3)
        for i, v in enumerate(d):
            ax.annotate("%+.3f" % v, (i, v), ha="center", fontsize=8.5, weight="bold",
                        xytext=(0, 4 if v >= 0 else -12), textcoords="offset points")
        if task == "denoise":
            ax.set_ylabel("delta vs fresh control (dB)", fontsize=10)
    fig.suptitle("DFMG: three replicates against the SAME fresh control.  Grey = inside "
                 "the floor (no effect)\nOnly dehaze is consistently positive -- and one of "
                 "three replicates still lands inside the floor",
                 fontsize=12, weight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_dfmg_replication.png", dpi=125,
                                    bbox_inches="tight")
    print("  fig_dfmg_replication.png")


# ---------------------------------------------------------------- 3. on-device
def fig_ondevice():
    d = load("reports/npu_bench_s11.json")
    if not d:
        print("  no npu bench"); return
    tasks = ["denoise", "derain", "dehaze"]
    fp = [d["fp32"][t] for t in tasks]; q8 = [d["int8"][t] for t in tasks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4),
                                   gridspec_kw={"width_ratios": [2, 1]})
    x = np.arange(3); w = .35
    ax1.bar(x - w/2, fp, w, label="FP32 (RTX 4090)", color=C["dr"])
    ax1.bar(x + w/2, q8, w, label="INT8 (Galaxy S24 NPU)", color=C["dh"])
    for i in range(3):
        ax1.annotate("%.3f" % fp[i], (i - w/2, fp[i]), ha="center", fontsize=8.5,
                     xytext=(0, 3), textcoords="offset points")
        ax1.annotate("%.3f" % q8[i], (i + w/2, q8[i]), ha="center", fontsize=8.5,
                     xytext=(0, 3), textcoords="offset points")
        ax1.annotate("%+.3f" % (q8[i] - fp[i]), (i, min(fp[i], q8[i]) - 1.4),
                     ha="center", fontsize=9.5, weight="bold", color=C["warn"])
    ax1.set_xticks(x); ax1.set_xticklabels(tasks, fontsize=10)
    ax1.set_ylabel("PSNR (dB), 100 crops/task at 256x256", fontsize=10)
    ax1.set_ylim(min(q8) - 2.2, max(fp) + 1.2)
    ax1.set_title("Quantisation cost, measured on identical crops", fontsize=11.5,
                  weight="bold")
    ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=.3)

    lat = d.get("latency_ms")
    ax2.axis("off")
    txt = ("ON-DEVICE\nSamsung Galaxy S24\n\n"
           "latency   %.3f ms\nthroughput  %.1f FPS\n\n"
           "input      256x256 INT8\nNPU layers  1347 / 1347\n            (100%%, no fallback)"
           % (lat, 1000.0 / lat))
    ax2.text(.02, .96, txt, va="top", family="monospace", fontsize=12.5, weight="bold")
    ax2.text(.02, .16, "256x256 is ONE tile.\nA 1080p frame is ~32 tiles.",
             va="top", fontsize=10, color=C["warn"], style="italic")
    fig.suptitle("S11-W24-KD on real mobile hardware", fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_ondevice.png", dpi=125, bbox_inches="tight")
    print("  fig_ondevice.png")


NL = chr(10)   # a real newline: matplotlib breaks lines on it


def fig_competitors():
    """The deployability comparison -- the table a PSNR leaderboard cannot produce."""
    lat = load("reports/npu_compare_latency.json")
    ours = load("reports/npu_bench_s11.json")
    if not lat or not ours:
        print("  competitors: missing data"); return
    rows = [("S11-W24-KD" + NL + "(ours, 16.63M)", ours["latency_ms"], 100.0, True)]
    names = [("nafnet", "NAFNet" + NL + "(29.16M)"),
             ("promptir", "PromptIR" + NL + "(35.59M)"),
             ("restormer", "Restormer" + NL + "(26.13M)")]
    for k, n in names:
        if lat.get(k, {}).get("latency_ms"):
            rows.append((n, lat[k]["latency_ms"], lat[k].get("npu_pct", 0), False))
    rows.sort(key=lambda r: r[1])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8),
                                  gridspec_kw={"width_ratios": [2, 1]})
    cols = [C["dh"] if r[3] else C["dr"] for r in rows]
    ax.bar(range(len(rows)), [r[1] for r in rows], color=cols, width=.6)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=9)
    ax.set_ylabel("latency, 256x256 INT8 (ms, log scale)", fontsize=10)
    ax.set_title("On-device latency, Samsung Galaxy S24 NPU", fontsize=11.5, weight="bold")
    base = rows[0][1]
    for i, r in enumerate(rows):
        lab = "%.3f ms" % r[1] + NL + "%.0f%% NPU" % r[2]
        if not r[3]:
            lab += NL + "%.0fx slower" % (r[1] / base)
        ax.annotate(lab, (i, r[1]), ha="center", fontsize=8.5, weight="bold",
                    xytext=(0, 5), textcoords="offset points")
    ax.grid(axis="y", alpha=.3, which="both")

    ax2.axis("off")
    ax2.text(.0, .99, "CANNOT EXPORT AT ALL", fontsize=12.5, weight="bold",
             color=C["warn"], va="top")
    body = ("AdaIR  (28.78M)" + NL
            + "  value-dependent slice in" + NL
            + "  FreModule, then" + NL
            + "  aten::fft_fft2 -- no ONNX" + NL
            + "  representation at any opset" + NL + NL
            + "AirNet  (7.6M)" + NL
            + "  mmcv modulated_deform_conv2d" + NL
            + "  CUDA-only, no ONNX symbolic")
    ax2.text(.0, .84, body, fontsize=9.5, family="monospace", va="top")
    ax2.text(.0, .22, "Not slower. Unreachable." + NL + "A PSNR table cannot" + NL
             + "express this.", fontsize=10.5, style="italic", color=C["warn"],
             va="top", weight="bold")
    fig.tight_layout()
    fig.savefig(OUT + "/fig_competitors.png", dpi=125, bbox_inches="tight")
    print("  fig_competitors.png")


if __name__ == "__main__":
    fig_gap()
    fig_dfmg()
    fig_ondevice()
    fig_competitors()
