"""FYP dashboard. Light theme, and every running arm plotted against its control.

The organising principle: a training curve on its own says almost nothing here. What
matters is the DIFFERENCE between an arm and the control it was designed to be compared
against, read against how much two runs of that control disagree with each other.

We have two seeds of S11-W24-KD, so the noise band on every delta plot is that control's
OWN seed-to-seed disagreement at the same iteration -- not a floor borrowed from a
different training window. That is the bar an effect has to clear, and it is the bar that
forced the retraction of this project's headline result.

Regenerates reports/dashboard/index.html; self-contained (matplotlib -> inline SVG).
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
QBITS = "192.248.10.67"
TARGET = 90000

#: arm -> (control run-dir glob, what the difference isolates)
CONTROL = "runs/s11_w24_kd/*/*/history.json"
CONTROL_SEED1 = "runs/s11_w24_kd_s1/*/*/history.json"
ISOLATES = {
    "S13-DW":      "derain sampling weight 2.0 (25/50/25 instead of 33/33/33)",
    "S15-NOSTRIP": "strip-pooling gate REMOVED (-161,280 params)",
    "S16-NODCP":   "dark-channel prior REMOVED (-216 params)",
    "S14-DWF":     "per-task decoder FiLM (stopped early)",
}

# ---- light palette -------------------------------------------------------------------
INK, MUTED, LINE = "#1a1d24", "#6b7280", "#e4e7ec"
GOOD, BAD, WARN = "#067647", "#b42318", "#b54708"
TREAT, CTRL, BAND = "#2563eb", "#98a2b3", "#fdb022"

CSS = """
*{box-sizing:border-box}
body{margin:0;padding:28px 34px;background:#f7f8fa;color:#1a1d24;
 font:14px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
h1{font-size:24px;margin:0 0 4px;font-weight:650;letter-spacing:-.2px}
h2{font-size:15px;margin:36px 0 6px;color:#344054;font-weight:650;
 text-transform:uppercase;letter-spacing:.7px}
h3{font-size:16px;margin:26px 0 2px;font-weight:650}
.sub{color:#6b7280;font-size:12.5px;margin-bottom:10px}
.card{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:16px 18px;
 margin:12px 0;box-shadow:0 1px 2px rgba(16,24,40,.04)}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px;background:#fff}
th{text-align:left;color:#6b7280;font-weight:600;padding:7px 10px;
 border-bottom:1px solid #e4e7ec;font-size:11px;text-transform:uppercase;letter-spacing:.6px}
td{padding:7px 10px;border-bottom:1px solid #f2f4f7}
tr:last-child td{border-bottom:none}
tr:hover td{background:#fafbfc}
.num{text-align:right;font-variant-numeric:tabular-nums}
.good{color:#067647;font-weight:650}.bad{color:#b42318;font-weight:650}
.warn{color:#b54708;font-weight:650}.dim{color:#98a2b3}
.pill{display:inline-block;padding:2px 9px;border-radius:11px;font-size:11px;font-weight:650}
.run{background:#ecfdf3;color:#067647}.stop{background:#f2f4f7;color:#667085}
.bar{height:6px;background:#eef0f3;border-radius:3px;overflow:hidden;min-width:130px}
.bar>i{display:block;height:100%;background:#2563eb;border-radius:3px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.k{color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.6px}
.big{font-size:25px;font-weight:680;font-variant-numeric:tabular-nums}
svg{max-width:100%;height:auto}
code{background:#f2f4f7;padding:1px 5px;border-radius:3px;font-size:12px}
"""


def svg(fig):
    b = io.StringIO()
    fig.savefig(b, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    s = b.getvalue()
    return s[s.index("<svg"):]


def style(ax):
    ax.set_facecolor("white")
    for k, s in ax.spines.items():
        s.set_color(LINE if k in ("bottom", "left") else "none")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(alpha=.55, color=LINE, lw=.8)
    ax.set_axisbelow(True)


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


def hist(pat):
    """iteration -> (denoise, derain, dehaze) from the newest matching run dir."""
    fs = glob.glob(pat)
    if not fs:
        return {}
    h = json.load(open(sorted(fs, key=os.path.getmtime)[-1]))
    return {r["iteration"]: (r.get("psnr_denoise"), r.get("psnr_derain"), r.get("psnr_dehaze"))
            for r in h if r.get("iteration") and r.get("psnr_derain")}


def remote_hists():
    """Every arm on qbits: name -> {it, mtime, series}. Payload is base64'd so no
    shell quoting is involved -- an earlier version passed it through repr() and the
    literal escapes reached python as text, silently hiding every qbits arm."""
    payload = """
import json,glob,os
out={}
for f in glob.glob('runs/*/*/*/history.json'):
    try:
        h=json.load(open(f))
        if not h: continue
        it=h[-1].get('iteration') or 0
        if it<1000: continue
        nm=os.path.basename(os.path.dirname(f)).split('_seed')[0]
        mt=os.path.getmtime(f)
        if nm in out and mt<=out[nm]['mtime']: continue
        out[nm]={'it':it,'mtime':mt,'series':[[r.get('iteration'),r.get('psnr_denoise'),
                 r.get('psnr_derain'),r.get('psnr_dehaze')] for r in h if r.get('iteration')]}
    except Exception: pass
print(json.dumps(out))
"""
    try:
        cmd = ("cd /home/minura/fyp-adair-distill && ~/miniforge3/envs/fyp/bin/python -c "
               '"import base64;exec(base64.b64decode(\'%s\'))"'
               % base64.b64encode(payload.encode()).decode())
        out = subprocess.run(["ssh", "-i", os.path.expanduser("~/.ssh/devon2qbits"),
                              "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
                              "minura@" + QBITS, cmd],
                             capture_output=True, text=True, timeout=50).stdout
        return json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except Exception:
        return {}


def gather():
    """All arms with a history, local and remote, newest run dir per arm name."""
    now = datetime.datetime.now().timestamp()
    arms = {}
    for f in glob.glob("runs/*/*/*/history.json"):
        try:
            h = json.load(open(f))
            if not h:
                continue
            it = h[-1].get("iteration") or 0
            if it < 1000:
                continue
            nm = os.path.basename(os.path.dirname(f)).split("_seed")[0]
            mt = os.path.getmtime(f)
            if nm in arms and mt <= arms[nm]["mtime"]:
                continue
            arms[nm] = dict(name=nm, host="devon", it=it, mtime=mt,
                            series=[[r.get("iteration"), r.get("psnr_denoise"),
                                     r.get("psnr_derain"), r.get("psnr_dehaze")]
                                    for r in h if r.get("iteration")])
        except Exception:
            continue
    for nm, e in remote_hists().items():
        if nm not in arms or e["mtime"] > arms[nm]["mtime"]:
            arms[nm] = dict(name=nm, host="qbits", it=e["it"], mtime=e["mtime"],
                            series=e["series"])
    for a in arms.values():
        a["age"] = (now - a["mtime"]) / 60.0
        a["live"] = a["age"] < 70
    return arms


# ------------------------------------------------------------------ control noise band
def control_noise():
    """|seed0 - seed1| of the control at each shared iteration, per task.

    This is the honest bar: how much two runs of the SAME configuration disagree at this
    point in training. Anything smaller than it is not an effect.
    """
    a, b = hist(CONTROL), hist(CONTROL_SEED1)
    common = sorted(set(a) & set(b))
    return {it: tuple(abs(a[it][i] - b[it][i]) for i in range(3)) for it in common}


def band_at(noise, it, idx):
    """Noise band for task idx at iteration it -- nearest available control pair."""
    if not noise:
        return None
    k = min(noise, key=lambda x: abs(x - it))
    return noise[k][idx] if idx is not None else sum(noise[k]) / 3.0


# ------------------------------------------------------------------ sections
def section_running(arms):
    rows = sorted([a for a in arms.values() if a["live"]], key=lambda r: -r["it"])
    if not rows:
        return "<p class='dim'>Nothing is training.</p>"
    h = ("<table><tr><th>arm</th><th>host</th><th>progress</th><th class='num'>iter</th>"
         "<th class='num'>denoise</th><th class='num'>derain</th><th class='num'>dehaze</th>"
         "<th>isolates</th></tr>")
    for r in rows:
        s = [q for q in r["series"] if q[1]][-1] if r["series"] else [0, 0, 0, 0]
        h += ("<tr><td><span class='pill run'>running</span> <b>%s</b></td>"
              "<td class='dim'>%s</td>"
              "<td><div class='bar'><i style='width:%.1f%%'></i></div></td>"
              "<td class='num'>%s</td><td class='num'>%.3f</td><td class='num'>%.3f</td>"
              "<td class='num'>%.3f</td><td class='dim' style='font-size:12px'>%s</td></tr>"
              % (r["name"], r["host"], 100.0 * r["it"] / TARGET, "{:,}".format(r["it"]),
                 s[1] or 0, s[2] or 0, s[3] or 0,
                 ISOLATES.get(r["name"], "&mdash;")))
    return h + "</table>"


def section_vs_control(arms, noise):
    """THE section: every arm against its control, absolute and delta."""
    ctl = hist(CONTROL)
    if not ctl:
        return "<p class='dim'>Control history unavailable.</p>"
    out = ""
    for name in ("S13-DW", "S15-NOSTRIP", "S16-NODCP"):
        a = arms.get(name)
        if not a or not a["series"]:
            continue
        da = {q[0]: q[1:] for q in a["series"] if all(v is not None for v in q[1:])}
        common = sorted(set(da) & set(ctl))
        if len(common) < 2:
            out += ("<h3>%s <span class='dim'>vs S11-W24-KD</span></h3>"
                    "<div class='sub'>isolates: <b>%s</b> &mdash; only %d shared checkpoint(s) "
                    "so far; nothing to read yet.</div>"
                    % (name, ISOLATES.get(name, ""), len(common)))
            continue

        tasks = (("denoise", 0), ("derain", 1), ("dehaze", 2), ("mean", None))
        fig, axes = plt.subplots(2, 4, figsize=(15.6, 6.2))
        summary = []
        for col, (task, idx) in enumerate(tasks):
            f = (lambda v: sum(v) / 3.0) if idx is None else (lambda v, i=idx: v[i])
            ax = axes[0][col]
            ax.plot(common, [f(da[i]) for i in common], lw=2.0, color=TREAT, label=name)
            ax.plot(common, [f(ctl[i]) for i in common], lw=2.0, color=CTRL,
                    label="S11-W24-KD")
            ax.set_title(task, fontsize=11, weight="bold", color=INK)
            style(ax)
            if col == 0:
                ax.set_ylabel("PSNR (dB)", fontsize=9, color=MUTED)
            ax.legend(fontsize=7.5, loc="lower right", framealpha=.95, edgecolor=LINE)

            ax2 = axes[1][col]
            d = [f(da[i]) - f(ctl[i]) for i in common]
            bnd = [band_at(noise, i, idx) for i in common]
            if all(b is not None for b in bnd):
                ax2.fill_between(common, [-b for b in bnd], bnd, color=BAND, alpha=.22,
                                 label="control seed disagreement")
            ax2.axhline(0, color=MUTED, lw=1)
            ax2.plot(common, d, lw=2.1, color=GOOD if d[-1] > 0 else BAD)
            last_b = bnd[-1] if bnd and bnd[-1] is not None else None
            verdict = ("&mdash;" if last_b is None else
                       ("outside" if abs(d[-1]) > last_b else "inside"))
            ax2.set_title("%s  %+.3f" % (task, d[-1]), fontsize=10.5, weight="bold",
                          color=(GOOD if d[-1] > 0 else BAD))
            ax2.set_xlabel("iteration", fontsize=8.5, color=MUTED)
            style(ax2)
            if col == 0:
                ax2.set_ylabel("delta vs control (dB)", fontsize=9, color=MUTED)
                ax2.legend(fontsize=7, loc="lower left", framealpha=.95, edgecolor=LINE)
            summary.append((task, d[-1], last_b, verdict))

        fig.tight_layout(h_pad=2.0)
        cells = "".join(
            "<td class='num %s'>%+.3f</td>"
            % (("good" if v > 0 else "bad") if (b is not None and abs(v) > b) else "dim", v)
            for _t, v, b, _vd in summary)
        bands = "".join("<td class='num dim'>%s</td>"
                        % ("&plusmn;%.3f" % b if b is not None else "&mdash;")
                        for _t, _v, b, _vd in summary)
        out += ("<h3>%s <span class='dim'>vs S11-W24-KD</span></h3>"
                "<div class='sub'>isolates: <b>%s</b>. Top row is absolute PSNR, bottom row "
                "is the difference &mdash; the difference is the experiment. Shaded band is "
                "how much the control's own two seeds disagree at the same iteration; inside "
                "it means no effect.</div>"
                "<table><tr><th>@%s iters</th><th class='num'>denoise</th>"
                "<th class='num'>derain</th><th class='num'>dehaze</th>"
                "<th class='num'>mean</th></tr>"
                "<tr><td>delta</td>%s</tr><tr><td class='dim'>seed noise</td>%s</tr></table>%s"
                % (name, ISOLATES.get(name, ""), "{:,}".format(common[-1]),
                   cells, bands, svg(fig)))
    return out


def section_finished(arms):
    a = {}
    a.update(load("reports/clean_eval_rescore.json"))
    a.update(load("reports/arm_rescores.json"))
    rows = []
    for k, v in a.items():
        c = v.get("clean", v)
        p = {t: c.get("psnr_" + t) for t in ("denoise", "derain", "dehaze")}
        if all(p.values()):
            rows.append((k, p, sum(p.values()) / 3.0 - TEACHER["mean"]))
    if not rows:
        return ""
    rows.sort(key=lambda r: -r[2])
    h = ("<table><tr><th>completed arm (clean re-score)</th><th class='num'>denoise</th>"
         "<th class='num'>derain</th><th class='num'>dehaze</th>"
         "<th class='num'>mean gap</th></tr>")
    for k, p, g in rows:
        h += ("<tr><td>%s</td><td class='num'>%.3f</td><td class='num'>%.3f</td>"
              "<td class='num %s'>%.3f</td><td class='num %s'>%+.3f</td></tr>"
              % (k, p["denoise"], p["derain"],
                 "good" if p["dehaze"] > TEACHER["dehaze"] else "", p["dehaze"],
                 "good" if g > -0.9 else "", g))
    return h + "</table>"


def section_device():
    b = load("reports/npu_bench_s11.json")
    lat = load("reports/npu_compare_latency.json")
    if not b:
        return ""
    h = "<div class='grid'>"
    h += ("<div class='card'><div class='k'>on-device latency</div><div class='big good'>"
          "%.3f ms</div><div class='dim'>%.0f FPS, 256&times;256 INT8</div></div>"
          % (b["latency_ms"], 1000.0 / b["latency_ms"]))
    h += ("<div class='card'><div class='k'>NPU residency</div><div class='big good'>100%</div>"
          "<div class='dim'>1347 / 1347 layers, no fallback</div></div>")
    worst = min(b["int8"][t] - b["fp32"][t] for t in b["int8"])
    h += ("<div class='card'><div class='k'>INT8 cost (worst task)</div>"
          "<div class='big warn'>%.3f dB</div><div class='dim'>vs FP32, identical crops</div>"
          "</div></div>" % worst)
    h += ("<table><tr><th>model</th><th class='num'>latency</th><th class='num'>NPU layers</th>"
          "<th class='num'>vs ours</th></tr>"
          "<tr><td><b>S11-W24-KD (ours)</b></td><td class='num good'>%.3f ms</td>"
          "<td class='num'>1347/1347</td><td class='dim num'>&mdash;</td></tr>" % b["latency_ms"])
    for k, label in (("nafnet", "NAFNet"), ("promptir", "PromptIR"), ("restormer", "Restormer")):
        e = lat.get(k, {})
        if e.get("latency_ms"):
            cls = "bad" if e["latency_ms"] > 50 else ""
            h += ("<tr><td>%s</td><td class='num %s'>%.3f ms</td><td class='num'>%d/%d</td>"
                  "<td class='num %s'>%.0f&times;</td></tr>"
                  % (label, cls, e["latency_ms"], e.get("layers", 0), e.get("layers", 0),
                     cls, e["latency_ms"] / b["latency_ms"]))
    h += ("<tr><td>AdaIR (teacher)</td><td colspan='3' class='bad'>cannot export &mdash; "
          "value-dependent slice, then aten::fft_fft2</td></tr>"
          "<tr><td>AirNet</td><td colspan='3' class='bad'>cannot export &mdash; "
          "mmcv modulated_deform_conv2d (CUDA-only)</td></tr></table>")
    return h


def main():
    arms = gather()
    noise = control_noise()
    now = datetime.datetime.now()
    nb = ""
    if noise:
        k = max(noise)
        nb = ("Control seed disagreement at %s iters: denoise %.3f, derain %.3f, "
              "dehaze %.3f dB." % ("{:,}".format(k), *noise[k]))

    html = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="120"><title>FYP dashboard</title>
<style>%s</style></head><body>
<h1>Degradation-Adaptive Mobile Image Restoration</h1>
<div class="sub">generated %s &middot; auto-refresh 2 min &middot;
teacher AdaIR <code>adair3d</code> = 31.253 / 38.641 / 30.072 &middot; %s</div>

<h2>Running now</h2>
%s

<h2>Every arm against its control</h2>
<div class="sub">All three live arms share one control, <b>S11-W24-KD</b>, which is the only
arm here with two seeds. The shaded band on each difference plot is that control's own
seed-to-seed disagreement &mdash; the honest bar, not a floor borrowed from another
training window.</div>
%s

<h2>Completed arms, clean re-score</h2>
%s

<h2>On device</h2>
%s
</body></html>""" % (CSS, now.strftime("%Y-%m-%d %H:%M:%S"), nb,
                     section_running(arms), section_vs_control(arms, noise),
                     section_finished(arms), section_device())

    open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf8").write(html)
    live = sum(1 for a in arms.values() if a["live"])
    print("wrote %s/index.html  (%d live, %d arms, %d control seed-pairs)"
          % (OUT_DIR, live, len(arms), len(noise)))


if __name__ == "__main__":
    main()
