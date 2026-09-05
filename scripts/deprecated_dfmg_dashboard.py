"""DEPRECATED -- superseded by scripts/dashboard.py.

This wrote the same file (reports/dashboard/index.html) as the current generator and
silently overwrote it with the older DFMG-era page. Kept only for reference; it now
refuses to run.
"""
import sys
sys.exit("deprecated: use scripts/dashboard.py")

"""Live experiment dashboard, organised by QUESTION rather than by arm.

Each chart answers one comparison we are actually running, with the seed-noise floor
drawn as a grey band -- inside the band means "not a result". Also pulls the qbits arm.

Regenerates reports/dashboard/index.html. Self-contained: matplotlib -> inline SVG.
"""
import datetime, glob, io, json, os, statistics, subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir("/home/minura/fyp-adair-distill")
OUT_DIR = "reports/dashboard"
os.makedirs(OUT_DIR, exist_ok=True)

TEACHER = {"psnr_denoise": 31.2534, "psnr_derain": 38.6412,
           "psnr_dehaze": 30.0719, "psnr": 33.3222}
FLOOR = {"psnr_denoise": 0.066, "psnr_derain": 0.108, "psnr_dehaze": 0.203, "psnr": 0.126}

# converged 90k clean re-scores, for reference lines
CONVERGED = {
    "B0V3-KD-FEAT (w16+KD)": 31.899,
    "B0V3-DFMG v1":          31.522,
    "B0V3 seed0 (control)":  31.406,
}

# S11-W24-KD was migrated from qbits to devon on 2026-09-04; read it locally.


def load(run):
    fs = sorted(glob.glob("runs/%s/*/*/history.json" % run), key=os.path.getmtime)
    if not fs:
        return None, None
    try:
        return sorted(json.load(open(fs[-1])), key=lambda e: e["iteration"]), os.path.getmtime(fs[-1])
    except Exception:
        return None, None


# (run, label, host, colour, state)  state: run | done | stop
ARMS = [
    ("s11_w24_kd",      "S11-W24-KD  (16.63M, +KD)",  "devon", "#6A1B9A", "run"),
    ("s11_w24_gt",      "S11-W24  (16.63M, GT-only)", "devon", "#2E7D32", "run"),
    ("b0v3_kd_feat_ln", "w16+KD  LayerNorm ctl",      "devon", "#00838F", "done"),
    ("b0v3_dfmg_fresh", "DFMG fresh",                 "devon", "#C2185B", "stop"),
    ("b0v3_dfmg_dfc",   "DFMG + DFC loss",            "devon", "#EF6C00", "stop"),
]
DATA = {r: load(r) for r, _, _, _, _ in ARMS}
DATA["b0v3_dfmg"] = load("b0v3_dfmg")          # v1, converged
DATA["b0v3_s0_clean"] = load("b0v3_s0_clean")  # fresh control, converged

# each question: (title, verdict-hint, arm A, arm B, colour)
QUESTIONS = [
    ("Q1.  Does WIDTH pay, with KD held constant?",
     "S11-W24-KD (16.63M)  minus  w16+KD (7.45M)", "s11_w24_kd", "b0v3_kd_feat_ln", "#6A1B9A"),
    ("Q2.  Is the DFMG block real?  (fresh vs fresh, ENDED)",
     "DFMG fresh  minus  B0V3 seed0 control", "b0v3_dfmg_fresh", "b0v3_s0_clean", "#C2185B"),
    ("Q3.  Does the DFC supervision help?  (ENDED)",
     "DFMG+DFC  minus  DFMG v1", "b0v3_dfmg_dfc", "b0v3_dfmg", "#EF6C00"),
    ("Q4.  Does KD pay at w24?  (the 2x2 cell)",
     "S11-W24-KD  minus  S11-W24 GT-only", "s11_w24_kd", "s11_w24_gt", "#2E7D32"),
]
TASKS = [("psnr_derain", "derain", "#D32F2F"),
         ("psnr_dehaze", "dehaze", "#1565C0"),
         ("psnr", "mean", "#37474F")]


def svg(fig):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]


def delta(a_run, b_run, key):
    ha, _ = DATA.get(a_run, (None, None))
    hb, _ = DATA.get(b_run, (None, None))
    if not ha or not hb:
        return [], []
    A = {e["iteration"]: e for e in ha}
    B = {e["iteration"]: e for e in hb}
    xs, ys = [], []
    for it in sorted(set(A) & set(B)):
        va, vb = A[it].get(key), B[it].get(key)
        if va is not None and vb is not None:
            xs.append(it); ys.append(va - vb)
    return xs, ys


# ---------- chart 1: the three questions ----------
fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.6))
for ax, (title, sub, ra, rb, col) in zip(axes, QUESTIONS):
    biggest = 0.30
    for key, tname, tcol in TASKS:
        xs, ys = delta(ra, rb, key)
        if xs:
            ax.plot(xs, ys, color=tcol, lw=2.0, marker="o", markersize=3, label=tname)
            biggest = max(biggest, max(abs(min(ys)), abs(max(ys))))
    ax.axhspan(-FLOOR["psnr_derain"], FLOOR["psnr_derain"], color="#9E9E9E", alpha=0.22,
               label="seed-noise floor")
    ax.axhline(0, color="#455A64", lw=1.1)
    ax.set_ylim(-biggest * 1.25, biggest * 1.25)
    # pad the title so the grey sub-caption sits cleanly beneath it, not on top
    ax.set_title(title, fontsize=11, weight="bold", loc="left", pad=22)
    ax.text(0.0, 1.015, sub, transform=ax.transAxes, fontsize=8.5,
            color="#607D8B", va="bottom")
    ax.set_xlabel("iteration"); ax.set_ylabel("Δ PSNR (dB)")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=7.5, loc="best", framealpha=0.9)
fig.suptitle("Above the grey band = a real difference.  Inside it = noise, not a result.",
             fontsize=11.5, y=1.06, color="#37474F")
fig.tight_layout()
chart_q = svg(fig)

# ---------- chart 2: all four PSNR metrics vs iteration ----------
# converged 90k clean re-scores, per task, drawn as reference lines
REF = {
    "B0V3-KD-FEAT (w16+KD, best)": {"psnr_denoise": 30.794, "psnr_derain": 35.159,
                                    "psnr_dehaze": 29.744, "psnr": 31.899},
    "B0V3 seed0 (GT-only ctl)":    {"psnr_denoise": 30.586, "psnr_derain": 35.328,
                                    "psnr_dehaze": 28.304, "psnr": 31.406},
}
PANELS = [("psnr_denoise", "Denoise  (BSD68)"),
          ("psnr_derain",  "Derain  (Rain100L)"),
          ("psnr_dehaze",  "Dehaze  (SOTS-clean)"),
          ("psnr",         "Mean of 3 tasks")]

fig, axes = plt.subplots(2, 2, figsize=(16.5, 8.4))
for ax, (key, title) in zip(axes.ravel(), PANELS):
    lo, hi = 99.0, -99.0
    for r, label, host, col, state in ARMS:
        h, _ = DATA[r]
        if not h:
            continue
        xs = [e["iteration"] for e in h if e.get(key) is not None]
        ys = [e[key] for e in h if e.get(key) is not None]
        if not xs:
            continue
        live = (state == "run")
        ax.plot(xs, ys, color=col, lw=2.3 if live else 1.5,
                ls="-" if state != "stop" else "--",
                marker="o", markersize=2.4, alpha=1.0 if live else 0.75,
                label="%s%s" % (label, "" if live else
                                (" [done]" if state == "done" else " [stopped]")))
        lo, hi = min(lo, min(ys[1:] or ys)), max(hi, max(ys))
    # references
    ax.axhline(TEACHER[key], ls=":", lw=1.8, color="#D32F2F")
    ax.text(0.995, TEACHER[key], " AdaIR teacher %.2f" % TEACHER[key],
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7.5, color="#D32F2F", weight="bold")
    for nm, v in REF.items():
        ax.axhline(v[key], ls="--", lw=1.0, color="#90A4AE")
        ax.text(0.995, v[key], " %s %.2f" % (nm, v[key]),
                transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=6.8, color="#78909C")
    top = max(hi, TEACHER[key]) + 0.35
    ax.set_ylim(max(lo - 0.35, top - 7.0), top)
    ax.set_title(title, fontsize=11, weight="bold", loc="left")
    ax.set_xlabel("iteration"); ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=7.2, loc="lower right", framealpha=0.92)
fig.suptitle("All four PSNR metrics vs iteration  (checkpoint every 3k)  —  "
             "solid = running, dashed = stopped", fontsize=12, weight="bold", y=1.0)
fig.tight_layout()
chart_abs = svg(fig)

# ---------- chart 3: the two w24 arms head-to-head, all four metrics ----------
W24 = [("s11_w24_kd", "S11-W24-KD  (+KD)", "#6A1B9A"),
       ("s11_w24_gt", "S11-W24  (GT-only)", "#2E7D32")]

fig, axes = plt.subplots(2, 2, figsize=(16.5, 8.4))
for ax, (key, title) in zip(axes.ravel(), PANELS):
    lo, hi = 99.0, -99.0
    last = {}
    for r, label, col in W24:
        h, _ = DATA.get(r, (None, None))
        if not h:
            continue
        xs = [e["iteration"] for e in h if e.get(key) is not None]
        ys = [e[key] for e in h if e.get(key) is not None]
        if not xs:
            continue
        ax.plot(xs, ys, color=col, lw=2.4, marker="o", markersize=3, label=label)
        lo, hi = min(lo, min(ys[1:] or ys)), max(hi, max(ys))
        last[r] = (xs[-1], ys[-1])
    ax.axhline(TEACHER[key], ls=":", lw=1.8, color="#D32F2F")
    ax.text(0.995, TEACHER[key], " AdaIR teacher %.2f" % TEACHER[key],
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7.5, color="#D32F2F", weight="bold")
    # annotate the KD effect at the last matched iteration
    ha, _ = DATA.get("s11_w24_kd", (None, None))
    hb, _ = DATA.get("s11_w24_gt", (None, None))
    if ha and hb:
        A = {e["iteration"]: e for e in ha}; B = {e["iteration"]: e for e in hb}
        common = sorted(set(A) & set(B))
        if common:
            it = common[-1]
            d = (A[it].get(key) or 0) - (B[it].get(key) or 0)
            f = FLOOR[key]
            verdict = "outside floor" if abs(d) > f else "inside floor"
            ax.text(0.02, 0.96, "KD effect @%dk:  %+.3f dB  (floor %.3f, %s)"
                    % (it // 1000, d, f, verdict),
                    transform=ax.transAxes, va="top", fontsize=8.5,
                    color="#1B5E20" if abs(d) > f else "#78909C",
                    weight="bold" if abs(d) > f else "normal",
                    bbox=dict(fc="#FFFFFF", ec="#CFD8DC", boxstyle="round,pad=0.35"))
    if hi > -90:
        top = max(hi, TEACHER[key]) + 0.35
        ax.set_ylim(max(lo - 0.35, top - 7.0), top)
    ax.set_title(title, fontsize=11, weight="bold", loc="left")
    ax.set_xlabel("iteration"); ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.22); ax.legend(fontsize=8, loc="lower right", framealpha=0.92)
fig.suptitle("w24 head-to-head: does KD pay at 16.63M?  "
             "Same architecture, same seed, same clean eval — only distillation differs",
             fontsize=12, weight="bold", y=1.0)
fig.tight_layout()
chart_w24 = svg(fig)

# ---------- status table ----------
now = datetime.datetime.now()
rows = []
for r, label, host, col, state in ARMS:
    h, mt = DATA[r]
    if not h:
        rows.append((label, host, col, "queued", 0, "", "", "", ""))
        continue
    e = h[-1]
    pct = 100.0 * e["iteration"] / 90000
    sits = [(b["elapsed_s"] - a["elapsed_s"]) / (b["iteration"] - a["iteration"])
            for a, b in zip(h, h[1:]) if b.get("elapsed_s", 0) > a.get("elapsed_s", 0)]
    eta = ((90000 - e["iteration"]) * statistics.median(sits) / 3600) if sits else 0
    age = (now.timestamp() - mt) / 60 if mt else 0
    if state == "done" or e["iteration"] >= 90000:
        st, eta_s = "DONE", "—"
    elif state == "stop":
        st, eta_s = "STOPPED %.0f%%" % pct, "—"
    else:
        st, eta_s = "%.0f%%" % pct, (("%.1f h" % eta) if eta else "—")
    rows.append((label, host, col, st, pct,
                 "%d" % e["iteration"],
                 "%.3f" % (e.get("psnr") or 0),
                 "%+.3f" % ((e.get("psnr") or 0) - TEACHER["psnr"]),
                 eta_s))

tbl = "\n".join(
    '<tr><td><span class="dot" style="background:%s"></span>%s</td>'
    '<td class="h">%s</td>'
    '<td class="p"><span class="bar"><span style="width:%.0f%%;background:%s"></span></span>'
    '<span class="pct">%s</span></td>'
    '<td class="n">%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td></tr>'
    % (c, l, host, pct, c, st, it, m, g, eta)
    for l, host, c, st, pct, it, m, g, eta in rows)

html = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="60">
<title>FYP live experiments</title>
<style>
 body{font:14px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
      margin:0;padding:26px 30px;background:#F7F8FA;color:#1F2933;}
 h1{font-size:22px;margin:0 0 3px;letter-spacing:-.2px;}
 .sub{color:#627D98;font-size:12.5px;margin-bottom:20px;}
 table{border-collapse:collapse;margin:0 0 24px;background:#fff;width:100%%;max-width:1180px;
       box-shadow:0 1px 3px rgba(16,42,67,.10);border-radius:8px;overflow:hidden;}
 th,td{padding:9px 14px;text-align:left;border-bottom:1px solid #EEF2F6;font-size:13px;}
 th{background:#334E68;color:#fff;font-weight:600;font-size:11.5px;letter-spacing:.3px;
    text-transform:uppercase;}
 tr:last-child td{border-bottom:none;}
 td.n{text-align:right;font-variant-numeric:tabular-nums;}
 td.h{color:#829AB1;font-size:12px;}
 .dot{display:inline-block;width:9px;height:9px;border-radius:50%%;margin-right:8px;}
 .bar{display:inline-block;width:110px;height:7px;background:#E4E7EB;border-radius:4px;
      overflow:hidden;vertical-align:middle;margin-right:9px;}
 .bar span{display:block;height:100%%;border-radius:4px;}
 .pct{font-size:12px;color:#486581;font-variant-numeric:tabular-nums;}
 .card{background:#fff;border-radius:8px;padding:16px 18px;margin-bottom:22px;
       box-shadow:0 1px 3px rgba(16,42,67,.10);}
 .note{background:#FFF9E6;border-left:4px solid #F0B429;padding:11px 15px;
       margin-bottom:22px;font-size:13px;border-radius:0 5px 5px 0;max-width:1180px;}
 svg{max-width:100%%;height:auto;}
</style></head><body>
<h1>FYP — live experiments</h1>
<div class="sub">auto-refresh 60s &middot; generated %s &middot; all arms on the same clean eval
sets (BSD68 / Rain100L / SOTS-clean) &middot; teacher = AdaIR <code>adair3d</code>, mean 33.322</div>

<table><tr><th>arm</th><th>host</th><th>progress</th><th>iteration</th>
<th>mean PSNR</th><th>gap to teacher</th><th>ETA</th></tr>
%s</table>

<div class="note"><b>How to read the charts.</b> Each chart answers one question by
subtracting a control from an arm, so <b>zero means "no difference"</b>. The grey band is
the same-seed noise floor: a curve <b>inside</b> it is not a result, however pretty it
looks. Only the parts <b>outside</b> the band are real.</div>

<div class="card">%s</div>
<div class="card">%s</div>
<div class="card">%s</div>
</body></html>""" % (now.strftime("%%Y-%%m-%%d %%H:%%M:%%S").replace("%%", "%"),
                     tbl, chart_q, chart_w24, chart_abs)

with open(os.path.join(OUT_DIR, "index.html"), "w") as f:
    f.write(html)
print("wrote %s/index.html at %s" % (OUT_DIR, now.strftime("%H:%M:%S")))
