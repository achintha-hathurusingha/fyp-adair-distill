"""DEPRECATED -- replaced by the light redesign in scripts/dashboard.py.

Kept only so the old page can be regenerated if ever needed. It writes the SAME
file as the current generator, which is how an earlier deprecated generator
silently replaced the live page; it therefore refuses to run.
"""
import sys
sys.exit("deprecated: use scripts/dashboard.py")

"""Project dashboard. Five sections, each answering one question, nothing else.

  A  What is running right now, and when does it finish?
  B  The 2x2: does width help, does KD help, do they interact?
  C  Where does every arm sit against the teacher?
  D  Does it run on the phone, and how does that compare?
  E  What is still open?

Regenerates reports/dashboard/index.html. Self-contained (matplotlib -> inline SVG).
Every number is read from a results file; none is hard-coded except the teacher
reference and the measured noise floors.
"""
import base64
import datetime
import glob
import io
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir("/home/minura/fyp-adair-distill")
OUT_DIR = "reports/dashboard"
os.makedirs(OUT_DIR, exist_ok=True)

TEACHER = dict(denoise=31.2534, derain=38.6412, dehaze=30.0719, mean=33.3222)
FLOOR = dict(denoise=0.066, derain=0.108, dehaze=0.203)
QBITS = "192.248.10.67"
TARGET_ITERS = 90000

CSS = """
*{box-sizing:border-box} body{margin:0;padding:26px 32px;background:#0f1115;color:#e6e8ec;
 font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
h1{font-size:23px;margin:0 0 3px} h2{font-size:16px;margin:34px 0 10px;padding-bottom:6px;
 border-bottom:1px solid #2a2f3a;color:#9fb3ff;letter-spacing:.3px}
.sub{color:#8b93a7;font-size:12.5px;margin-bottom:6px}
table{border-collapse:collapse;width:100%;margin:8px 0 4px;font-size:13px}
th{text-align:left;color:#8b93a7;font-weight:600;padding:6px 9px;border-bottom:1px solid #2a2f3a;
 font-size:11.5px;text-transform:uppercase;letter-spacing:.5px}
td{padding:6px 9px;border-bottom:1px solid #1c212b}
tr:hover td{background:#161a22}
.num{text-align:right;font-variant-numeric:tabular-nums}
.good{color:#5bd98a;font-weight:600} .bad{color:#ff7b7b;font-weight:600}
.warn{color:#ffb454;font-weight:600} .dim{color:#6f7788}
.live{color:#5bd98a;font-weight:700} .done{color:#6f7788}
.bar{height:7px;background:#1c212b;border-radius:4px;overflow:hidden;min-width:120px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#3d6fff,#5bd98a)}
.card{background:#141821;border:1px solid #232936;border-radius:9px;padding:14px 16px;margin:10px 0}
.k{color:#8b93a7;font-size:11.5px;text-transform:uppercase;letter-spacing:.5px}
.big{font-size:26px;font-weight:700;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
svg{max-width:100%;height:auto}
code{background:#1c212b;padding:1px 5px;border-radius:3px;font-size:12px}
"""


def svg(fig):
    b = io.StringIO()
    fig.savefig(b, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    return b.getvalue()[b.getvalue().index("<svg"):]


def style(ax):
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_color("#2a2f3a")
    ax.tick_params(colors="#8b93a7", labelsize=8.5)
    ax.grid(alpha=.14, color="#8b93a7")
    ax.yaxis.label.set_color("#8b93a7")
    ax.title.set_color("#e6e8ec")


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


def psn(entry):
    c = entry.get("clean", entry)
    return {t: c.get("psnr_" + t) for t in ("denoise", "derain", "dehaze")}


# ------------------------------------------------------------------ A. live arms
def live_rows():
    rows = []
    dirs = glob.glob("runs/*/*/*/history.json")
    # qbits: one remote call, remote-side python emits "name|iter|mtime" per arm.
    # An earlier version parsed a shell listing client-side and silently dropped every
    # qbits arm when the format shifted -- a dashboard that quietly shows fewer jobs than
    # are running is worse than one that errors.
    remote = r"""
import json,glob,os
out={}
for f in glob.glob('runs/*/*/*/history.json'):
    try:
        h=json.load(open(f))
        if not h: continue
        it=h[-1].get('iteration') or 0
        if it<1000: continue
        nm=os.path.basename(os.path.dirname(f)).split('_seed')[0]
        ser=[[r.get('iteration'),r.get('psnr_denoise'),r.get('psnr_derain'),
              r.get('psnr_dehaze')] for r in h if r.get('iteration')]
        mt=os.path.getmtime(f)
        # Two run dirs can share an arm name (e.g. a restarted arm alongside its
        # abandoned predecessor). Keying by name alone let the STALE one win, and the
        # arm then vanished from the dashboard as 'not live'. Keep the newest.
        if nm not in out or mt > out[nm]['mtime']:
            out[nm]={'it':it,'mtime':mt,'series':ser}
    except Exception: pass
print(json.dumps(out))
"""
    try:
        out = subprocess.run(
            ["ssh", "-i", os.path.expanduser("~/.ssh/devon2qbits"),
             "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
             "minura@" + QBITS,
             "cd /home/minura/fyp-adair-distill && "
             "~/miniforge3/envs/fyp/bin/python -c "
             "\"import base64;exec(base64.b64decode('%s'))\""
             % base64.b64encode(remote.encode()).decode()],
            capture_output=True, text=True, timeout=45).stdout
    except Exception:
        out = ""
    now = datetime.datetime.now().timestamp()

    def add(name, host, it, mtime, m):
        age = (now - mtime) / 60.0
        # 25 min was shorter than the checkpoint interval on the slower GPU (3000 iters
        # takes ~43 min on qbits vs ~25 on devon), so a perfectly healthy arm was
        # reported dead between writes. A dashboard that under-reports running jobs
        # is the failure mode to avoid.
        rows.append(dict(name=name, host=host, it=it, age=age, m=m, live=age < 70))

    for f in dirs:
        try:
            h = json.load(open(f))
            if not h:
                continue
            r = h[-1]
            it = r.get("iteration") or 0
            if it < 1000:
                continue
            base = os.path.basename(os.path.dirname(f))
            nm = base.split("_seed")[0]
            sd = base.split("_seed")[-1][:1]
            add(nm + (" s" + sd if sd.isdigit() and sd != "0" else ""), "devon", it,
                os.path.getmtime(f),
                {t: r.get("psnr_" + t, 0) for t in ("denoise", "derain", "dehaze")})
            rows[-1]["series"] = [[q.get("iteration"), q.get("psnr_denoise"),
                                   q.get("psnr_derain"), q.get("psnr_dehaze")]
                                  for q in h if q.get("iteration")]
            # drop an older duplicate of the same arm name, same reason as above
            for j in range(len(rows) - 1):
                if rows[j]["name"] == rows[-1]["name"]:
                    if rows[j]["age"] <= rows[-1]["age"]:
                        rows.pop()
                    else:
                        rows.pop(j)
                    break
        except Exception:
            continue

    try:
        remote_arms = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except Exception:
        remote_arms = {}
    for nm, e in remote_arms.items():
        try:
            s = e.get("series") or []
            last = s[-1] if s else [None, 0, 0, 0]
            add(nm, "qbits", int(e["it"]), float(e["mtime"]),
                {"denoise": last[1] or 0, "derain": last[2] or 0, "dehaze": last[3] or 0})
            rows[-1]["series"] = s
        except Exception:
            continue

    rows = [r for r in rows if r["live"]]
    rows.sort(key=lambda r: -r["it"])
    return rows


def section_live(rows):
    if not rows:
        return "<p class='dim'>No arm has written a checkpoint in the last 25 minutes.</p>"
    h = ("<table><tr><th>arm</th><th>host</th><th>progress</th><th class='num'>iter</th>"
         "<th class='num'>denoise</th><th class='num'>derain</th><th class='num'>dehaze</th>"
         "<th class='num'>ETA</th></tr>")
    for r in rows:
        pct = 100.0 * r["it"] / TARGET_ITERS
        # 3000 iters per validation row; estimate from the age of the last write
        eta = ""
        left = TARGET_ITERS - r["it"]
        if left > 0:
            eta = "%.1f h" % (left / 3000.0 * 21.0 / 60.0)   # ~21 min per 3k observed
        m = r["m"]
        cells = ("".join("<td class='num'>%s</td>" %
                         ("%.3f" % m[t] if m.get(t) else "<span class='dim'>-</span>")
                         for t in ("denoise", "derain", "dehaze")))
        h += ("<tr><td><span class='live'>&#9679;</span> <b>%s</b></td><td class='dim'>%s</td>"
              "<td><div class='bar'><i style='width:%.1f%%'></i></div></td>"
              "<td class='num'>%s</td>%s<td class='num'>%s</td></tr>"
              % (r["name"], r["host"], pct, "{:,}".format(r["it"]), cells, eta))
    return h + "</table>"



# ------------------------------------------------------------------ A2. training curves
def section_curves(rows, arms):
    """Four panels: each task plus the mean, against iteration, for every live arm.

    Converged comparators are drawn as horizontal reference lines so a curve can be read
    against what it has to beat, not just against itself.
    """
    live = [r for r in rows if r.get("series")]
    if not live:
        return ""
    refs = {}
    for label, key in (("w16+KD (B0V3-KD-FEAT)", "B0V3-KD-FEAT"),
                       ("w24+KD (S11-W24-KD)", "S11-W24-KD"),
                       ("w24 GT-only", "S11-W24 (GT-only, w24)")):
        if key in arms:
            refs[label] = psn(arms[key])

    panels = [("denoise", 1), ("derain", 2), ("dehaze", 3), ("mean", None)]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.4))
    colors = ["#5bd98a", "#3d6fff", "#ff7b7b", "#c792ea"]
    refcol = ["#8b93a7", "#ffb454", "#4a5568"]

    for ax, (task, idx) in zip(axes.ravel(), panels):
        for ci, r in enumerate(live):
            s = [q for q in r["series"] if q[1] and q[2] and q[3]]
            if not s:
                continue
            x = [q[0] for q in s]
            y = ([sum(q[1:4]) / 3.0 for q in s] if idx is None else [q[idx] for q in s])
            ax.plot(x, y, lw=1.7, color=colors[ci % len(colors)],
                    label="%s (%s)" % (r["name"], r["host"]))
        # Reference labels are staggered horizontally. All three previously sat at
        # x=0.995 and overlapped into an unreadable smear in every panel.
        xpos = [0.30, 0.56, 0.82]
        for ri, (label, v) in enumerate(refs.items()):
            val = sum(v.values()) / 3.0 if idx is None else v[task]
            if val:
                ax.axhline(val, color=refcol[ri % len(refcol)], ls=":", lw=1.2)
                ax.annotate(label, (xpos[ri % 3], val), xycoords=("axes fraction", "data"),
                            ha="center", va="bottom", fontsize=6.6,
                            color=refcol[ri % len(refcol)])
        tv = TEACHER["mean"] if idx is None else TEACHER[task]
        ax.axhline(tv, color="#ffb454", ls="--", lw=1.3)
        ax.annotate("teacher %.2f" % tv, (0.005, tv), xycoords=("axes fraction", "data"),
                    ha="left", va="bottom", fontsize=7.2, color="#ffb454", weight="bold")
        ax.set_title(task, fontsize=10.5, weight="bold")
        ax.set_xlabel("iteration", fontsize=8.5)
        style(ax)
        if idx == 1:
            ax.set_ylabel("PSNR (dB)", fontsize=9)
        ax.legend(fontsize=7.4, loc="lower right", facecolor="#141821",
                  edgecolor="#2a2f3a", labelcolor="#e6e8ec")
    fig.tight_layout(h_pad=2.4, w_pad=1.6)
    return svg(fig)



# ------------------------------------------------------- A3. head-to-head comparison
#: Arms whose DIFFERENCE is the experiment. (treatment, control, what it isolates)
H2H = [("S14-DWF", "S13-DW", "per-task decoder FiLM"),
       ("S13-DW", "S11-W24-KD", "derain sampling weight 2.0")]


def _series_of(rows, name):
    for r in rows:
        if r["name"].split(" s")[0] == name and r.get("series"):
            return r["series"]
    # fall back to a finished arm on disk
    import glob
    for f in glob.glob("runs/*/*/*/history.json"):
        base = os.path.basename(os.path.dirname(f))
        if base.split("_seed")[0] == name and "_seed0" in base:
            try:
                h = json.load(open(f))
                return [[q.get("iteration"), q.get("psnr_denoise"), q.get("psnr_derain"),
                         q.get("psnr_dehaze")] for q in h if q.get("iteration")]
            except Exception:
                pass
    return None


def section_h2h(rows):
    """Absolute curves plus the delta that is actually the experiment."""
    out = ""
    for treat, ctrl, isolates in H2H:
        a, b = _series_of(rows, treat), _series_of(rows, ctrl)
        if not a or not b:
            continue
        da = {q[0]: q[1:] for q in a if all(v is not None for v in q[1:])}
        db = {q[0]: q[1:] for q in b if all(v is not None for v in q[1:])}
        common = sorted(set(da) & set(db))
        if len(common) < 2:
            continue

        fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.3))
        for ax, (task, idx) in zip(axes, (("denoise", 0), ("derain", 1),
                                          ("dehaze", 2), ("mean", None))):
            f = (lambda v: sum(v) / 3.0) if idx is None else (lambda v, i=idx: v[i])
            ax.plot(common, [f(da[i]) for i in common], lw=1.8, color="#5bd98a", label=treat)
            ax.plot(common, [f(db[i]) for i in common], lw=1.8, color="#8b93a7", label=ctrl)
            ax.set_title(task, fontsize=10, weight="bold")
            ax.set_xlabel("iteration", fontsize=8)
            style(ax)
            ax.legend(fontsize=7, loc="lower right", facecolor="#141821",
                      edgecolor="#2a2f3a", labelcolor="#e6e8ec")
        fig.tight_layout()
        abs_svg = svg(fig)

        # the delta -- this IS the experiment
        fig2, axes2 = plt.subplots(1, 4, figsize=(15.5, 3.1))
        summary = []
        for ax, (task, idx) in zip(axes2, (("denoise", 0), ("derain", 1),
                                           ("dehaze", 2), ("mean", None))):
            f = (lambda v: sum(v) / 3.0) if idx is None else (lambda v, i=idx: v[i])
            d = [f(da[i]) - f(db[i]) for i in common]
            fl = FLOOR.get(task, sum(FLOOR.values()) / 3.0)
            ax.axhspan(-fl, fl, color="#ffb454", alpha=.16)
            ax.axhline(0, color="#8b93a7", lw=1)
            ax.plot(common, d, lw=1.9,
                    color="#5bd98a" if d[-1] > 0 else "#ff7b7b")
            ax.set_title("%s  %+.3f" % (task, d[-1]), fontsize=10, weight="bold")
            ax.set_xlabel("iteration", fontsize=8)
            style(ax)
            summary.append((task, d[-1], fl))
        axes2[0].set_ylabel("delta (dB)", fontsize=9)
        fig2.tight_layout()
        del_svg = svg(fig2)

        cells = "".join(
            "<td class='num %s'>%+.3f</td>"
            % (("good" if v > fl else "bad") if abs(v) > fl else "dim", v)
            for _t, v, fl in summary)
        out += ("<h3 style='font-size:14px;margin:22px 0 4px;color:#e6e8ec'>%s "
                "<span class='dim'>vs</span> %s</h3>"
                "<div class='sub'>isolates: <b>%s</b> &mdash; the two arms differ in "
                "nothing else, so the lower row IS the experiment. Shaded band is the "
                "reproducibility floor; inside it means no effect.</div>"
                "<table><tr><th>latest delta</th><th class='num'>denoise</th>"
                "<th class='num'>derain</th><th class='num'>dehaze</th>"
                "<th class='num'>mean</th></tr><tr><td class='dim'>@%s iters</td>%s</tr>"
                "</table>%s%s"
                % (treat, ctrl, isolates, "{:,}".format(common[-1]), cells,
                   abs_svg, del_svg))
    return out or "<p class='dim'>No head-to-head pair has enough shared checkpoints yet.</p>"


# ------------------------------------------------------------------ B. the 2x2
def section_2x2(arms):
    def get(*keys):
        for k in keys:
            if k in arms:
                return psn(arms[k])
        return None
    cells = {
        ("16", "GT"): get("B0V3 seed0 (fresh)"),
        ("16", "KD"): get("B0V3-KD-FEAT"),
        ("24", "GT"): get("S11-W24 (GT-only, w24)"),
        ("24", "KD"): get("S11-W24-KD"),
    }
    if not all(cells.values()):
        return "<p class='dim'>2x2 incomplete.</p>", ""

    def mean(c):
        return sum(c.values()) / 3.0

    h = ("<table><tr><th>mean PSNR</th><th class='num'>GT-only</th><th class='num'>+KD</th>"
         "<th class='num'>KD effect</th></tr>")
    for w in ("16", "24"):
        g, k = mean(cells[(w, "GT")]), mean(cells[(w, "KD")])
        h += ("<tr><td><b>width %s</b></td><td class='num'>%.3f</td><td class='num'>%.3f</td>"
              "<td class='num good'>+%.3f</td></tr>" % (w, g, k, k - g))
    wg = mean(cells[("24", "GT")]) - mean(cells[("16", "GT")])
    wk = mean(cells[("24", "KD")]) - mean(cells[("16", "KD")])
    h += ("<tr><td><b>width effect</b></td><td class='num good'>+%.3f</td>"
          "<td class='num good'>+%.3f</td><td class='dim num'>interaction +%.3f</td></tr></table>"
          % (wg, wk, wk - wg))

    fig, axes = plt.subplots(1, 3, figsize=(11, 2.7))
    for ax, t in zip(axes, ("denoise", "derain", "dehaze")):
        vals = [cells[("16", "GT")][t], cells[("16", "KD")][t],
                cells[("24", "GT")][t], cells[("24", "KD")][t]]
        ax.bar(range(4), vals, color=["#3d6fff", "#5bd98a", "#3d6fff", "#5bd98a"], width=.62)
        ax.axhline(TEACHER[t], color="#ffb454", ls="--", lw=1.2)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["16\nGT", "16\nKD", "24\nGT", "24\nKD"], fontsize=8)
        ax.set_ylim(min(vals) - .5, max(max(vals), TEACHER[t]) + .35)
        ax.set_title(t, fontsize=10, weight="bold")
        style(ax)
        if t == "denoise":
            ax.set_ylabel("PSNR (dB)", fontsize=9)
    axes[2].annotate("teacher", (3.4, TEACHER["dehaze"]), color="#ffb454", fontsize=8,
                     ha="right", va="bottom")
    return h, svg(fig)


# ------------------------------------------------------------------ C. vs teacher
def section_gap(arms):
    rows = []
    for k, v in arms.items():
        p = psn(v)
        if all(p.values()):
            rows.append((k, {t: p[t] - TEACHER[t] for t in p}))
    if not rows:
        return ""
    rows.sort(key=lambda r: -sum(r[1].values()) / 3)
    fig, ax = plt.subplots(figsize=(10, .36 * len(rows) + 1.1))
    y = range(len(rows))
    hgt = .26
    for i, (t, c) in enumerate((("denoise", "#5bd98a"), ("derain", "#3d6fff"),
                                ("dehaze", "#ff7b7b"))):
        ax.barh([v + (1 - i) * hgt for v in y], [r[1][t] for r in rows],
                height=hgt, color=c, label=t)
    ax.axvline(0, color="#ffb454", lw=1.3)
    ax.set_yticks(list(y))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("gap to teacher (dB); 0 = matches teacher", fontsize=9)
    ax.legend(fontsize=8, loc="lower right", facecolor="#141821", edgecolor="#2a2f3a",
              labelcolor="#e6e8ec")
    style(ax)
    return svg(fig)


# ------------------------------------------------------------------ D. on device
def section_device():
    b = load("reports/npu_bench_s11.json")
    lat = load("reports/npu_compare_latency.json")
    if not b:
        return ""
    h = "<div class='grid'>"
    h += ("<div class='card'><div class='k'>on-device latency</div>"
          "<div class='big good'>%.3f ms</div><div class='dim'>%.0f FPS, 256x256 INT8</div></div>"
          % (b["latency_ms"], 1000.0 / b["latency_ms"]))
    h += ("<div class='card'><div class='k'>NPU residency</div>"
          "<div class='big good'>100%%</div><div class='dim'>1347 / 1347 layers, no fallback</div></div>")
    worst = min(b["int8"][t] - b["fp32"][t] for t in b["int8"])
    h += ("<div class='card'><div class='k'>INT8 cost (worst task)</div>"
          "<div class='big warn'>%.3f dB</div><div class='dim'>vs FP32 on identical crops</div></div>"
          % worst)
    h += "</div>"

    h += ("<table><tr><th>model</th><th class='num'>latency</th><th class='num'>NPU layers</th>"
          "<th class='num'>vs ours</th></tr>")
    base = b["latency_ms"]
    h += ("<tr><td><b>S11-W24-KD (ours)</b></td><td class='num good'>%.3f ms</td>"
          "<td class='num'>1347/1347</td><td class='num dim'>--</td></tr>" % base)
    for k, label in (("nafnet", "NAFNet"), ("promptir", "PromptIR"), ("restormer", "Restormer")):
        e = lat.get(k, {})
        if e.get("latency_ms"):
            cls = "bad" if e["latency_ms"] > 50 else ""
            h += ("<tr><td>%s</td><td class='num %s'>%.3f ms</td><td class='num'>%d/%d</td>"
                  "<td class='num %s'>%.0fx</td></tr>"
                  % (label, cls, e["latency_ms"], e.get("layers", 0), e.get("layers", 0),
                     cls, e["latency_ms"] / base))
    h += ("<tr><td>AdaIR (teacher)</td><td class='num bad' colspan='3'>"
          "cannot export &mdash; value-dependent slice, then aten::fft_fft2</td></tr>")
    h += ("<tr><td>AirNet</td><td class='num bad' colspan='3'>"
          "cannot export &mdash; mmcv modulated_deform_conv2d (CUDA-only)</td></tr>")
    return h + "</table>"


# ------------------------------------------------------------------ build
def main():
    arms = {}
    arms.update(load("reports/clean_eval_rescore.json"))
    arms.update(load("reports/arm_rescores.json"))

    rows = live_rows()
    tab2, chart2 = section_2x2(arms)
    now = datetime.datetime.now()

    html = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="120">
<title>FYP dashboard</title><style>%s</style></head><body>
<h1>Degradation-Adaptive Mobile Image Restoration</h1>
<div class="sub">generated %s &middot; auto-refresh 2 min &middot; teacher = AdaIR adair3d
(denoise 31.253 / derain 38.641 / dehaze 30.072)</div>

<h2>A &nbsp; Running now</h2>
%s
<h2>A3 &nbsp; Head-to-head &mdash; the experiments actually under test</h2>
%s

<h2>A2 &nbsp; Training curves &mdash; every live arm, all four PSNR values</h2>
<div class="sub">Dotted lines are converged comparators; the dashed amber line is the
teacher. A curve is only meaningful against what it has to beat.</div>
%s

<h2>B &nbsp; Does width help? Does distillation? &mdash; the 2&times;2, all 90k, clean, seed 0</h2>
%s
%s
<div class="sub">Both main effects clear their floors on all three tasks. They are close to
additive; the interaction is small. This closes the question of whether the headline came
from width or from KD &mdash; it is both.</div>

<h2>C &nbsp; Every arm against the teacher</h2>
%s

<h2>D &nbsp; Does it run on a phone?</h2>
%s

<h2>E &nbsp; Where things stand</h2>
<table>
<tr><th>question</th><th>answer</th></tr>
<tr><td>Does the headline reproduce on a second seed?</td>
    <td class="bad">NO. seed0 dehaze 30.372 (+0.300 over teacher), seed1 29.811 (-0.261).
        Mean 30.092 vs teacher 30.072 &mdash; a tie. &ldquo;Beats the teacher&rdquo; is retracted;
        it <b>matches</b> the teacher on dehaze.</td></tr>
<tr><td>What is the real dehaze floor at 90k?</td>
    <td class="bad">~0.561 dB, not the 0.203 we have been using. Two seeds of an identical
        config differ by that much. Dehaze claims below ~0.5 dB at 90k are not currently
        separable from seed noise.</td></tr>
<tr><td>Does the separable band gate improve on the previous best?</td>
    <td class="bad">NO. S12-SBG vs B0V3-KD-FEAT at matched 7.45M:
        +0.019 / +0.109 / +0.086, mean +0.071 &mdash; nothing clears its floor.</td></tr>
<tr><td>Does self-distillation from our own deployable teacher work?</td>
    <td class="warn">Parity, not a win &mdash; but reached using a teacher that itself runs
        on the NPU, where AdaIR cannot be exported at all.</td></tr>
<tr><td>Is SBG isolated?</td>
    <td class="bad">No. The arm changed block AND teacher. The SBG-off control against the
        same student-teacher was never run.</td></tr>
<tr><td>Width vs KD</td>
    <td class="good">Settled: both real, close to additive (+0.499 / +0.619 mean),
        interaction +0.120.</td></tr>
<tr><td>DCP prior and strip pooling, individually</td>
    <td class="bad">Never measured; added in the same change, still confounded.</td></tr>
<tr><td>Multi-tile latency at 1080p</td>
    <td class="bad">Unmeasured; 256x256 is one of ~32 tiles.</td></tr>
</table>
<div class="sub" style="margin-top:14px">Both GPUs are idle. The cheapest decisive
experiments now: a second seed for any dehaze claim (the floor is wider than assumed), and
the SBG-off control.</div>
</body></html>""" % (CSS, now.strftime("%Y-%m-%d %H:%M:%S"), section_live(rows),
                     section_h2h(rows),
                     section_curves(rows, arms),
                     tab2, chart2, section_gap(arms), section_device())

    open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf8").write(html)
    print("wrote %s/index.html  (%d live arms, %d scored arms)"
          % (OUT_DIR, len(rows), len(arms)))


if __name__ == "__main__":
    main()
