"""FYP live dashboard v2 -- the gap to the teacher, tracked on a fixed 0-90k axis.

WHAT CHANGED FROM v1 AND WHY
  * The x domain is PINNED to 0..90,000 on every chart. v1 plotted only the shared
    checkpoints, so an arm 3k into a 90k run filled the panel and looked finished. Progress
    now reads in context.
  * Only the live experiment is shown. The retired arms (S13-DW, S15-NOSTRIP, S16-NODCP)
    were still occupying the page.
  * Charts are hand-built inline SVG rather than matplotlib, which is what makes fixed
    domains, gradient fills and hover tooltips possible at all.
  * The TEACHER line is drawn on every absolute panel. Closing that gap is the objective,
    so it belongs on screen rather than in a caption.

COLOUR is the validated categorical palette, checked with the dataviz validator on the
all-pairs list in light mode: lightness band PASS, chroma floor PASS, CVD separation PASS
(worst dE 9.2 deutan), normal-vision floor PASS (worst dE 24.0). The control is deliberately
NOT given a categorical hue -- it is the baseline, drawn recessive in slate so the two
treatments own the two identities.

READING THE DELTA PANELS. The shaded band is the control's OWN seed-to-seed disagreement at
the same iteration, measured from two seeds of S11-W24-KD. A delta inside that band is not
an effect. This project has already had one headline result reverse sign on reseed; the band
is what would have caught it.
"""
import base64
import datetime
import glob
import html
import json
import os
import subprocess
import re
import time

os.chdir("/home/minura/fyp-adair-distill")
OUT_DIR = "reports/dashboard"
os.makedirs(OUT_DIR, exist_ok=True)

QBITS = "192.248.10.67"
#: (label, ssh target, key, repo dir on that host, python on that host)
REMOTES = [("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/home/minura/fyp-adair-distill", "~/miniforge3/envs/fyp/bin/python"),
           # fresh code copy used for S47 seed 1 (qbits' own checkout is left untouched)
           ("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/var/tmp/minura/fyp-s47", "~/miniforge3/envs/fyp/bin/python"),
           ("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/var/tmp/minura/fyp-fl", "~/miniforge3/envs/fyp/bin/python"),
           ("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/var/tmp/minura/fyp-flb", "~/miniforge3/envs/fyp/bin/python"),
           ("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/var/tmp/minura/fyp-s43", "~/miniforge3/envs/fyp/bin/python"),
           ("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/var/tmp/minura/fyp-fold", "~/miniforge3/envs/fyp/bin/python"),
           ("qbits", "minura@192.248.10.67", "~/.ssh/devon2qbits",
            "/var/tmp/minura/fyp-s48", "~/miniforge3/envs/fyp/bin/python")]
# elgin removed 2026-09-28: training stopped there, its GPU 1 is faulty (see memory).
LIVE_MIN = 150          # elgin checkpoints every ~90 min; 70 flagged healthy runs idle
TARGET = 90000          # module-level default; set_target() overrides per arm


def set_target(v):
    """Pin the x-axis to ONE arm's full planned run. S11-W24-KD-LONG is 180k
    and the rest are 90k, so a single global can no longer serve both."""
    global TARGET
    TARGET = int(v)
TEACHER = dict(denoise=31.2534, derain=38.6412, dehaze=30.0719)
TEACHER["mean"] = sum(TEACHER.values()) / 3.0

CONTROL = "runs/s11_w24_kd/*/*/history.json"
CONTROL_SEED1 = "runs/s11_w24_kd_s1/*/*/history.json"

#: the live experiment only. Retired arms are deliberately absent.
#: (name, colour, short, description, target_iters, control_arm)
ARMS = [
    ("S48-ENCKD", "#b5179e",
     "E1: encoder/skip feature KD on top of S47 -- RESUMED on devon from 39k (2026-10-02 18:51; qbits offline)",
     "Devon to 39k; resumed on qbits 09-30 (qbits went offline 10-02, that copy unreachable); restarted on devon 10-02 from the same 39k checkpoint, same code, env and bf16, seed 0. S47-WAVSUB plus ONE training-only term: student enc0/enc1 outputs "
     "(the full- and half-res skips) matched through 1x1 adapters to the teacher's "
     "encoder_level1/2, weight 0.5. Why: the encoder's gradient is 84-92 % dehaze even under "
     "S47 (derain 5.7 % at enc0), the student's enc0 is task-blind, and the teacher routes at "
     "encoder level 1 (reports/encoder_blocks/STATE_2026-09-28.md). Deployed graph = S11's. "
     "PRE-REGISTERED vs S47 seed 0: derain >= 37.44 OR rain-region gap <= 0.70; denoise >= "
     "30.94; veil-removed dehaze >= S47 - 0.10; enc0/enc1 derain gradient share >= 15 %. "
     "WATCH: full-res pre-clamp max rising (71 at 18k, 159 at 21k vs ~12 in S47).",
     90000, "S47-WAVSUB"),
    ("FOLD-NAF", "#7048e8",
     "FOLD-Net (FL-V3) + S11 NAFBlock -- STOPPED at 39k (failed: dehaze -1.15 vs S11-FL; kill rule hit at 18k)",
     "qbits, bf16, seed 0, 90k schedule, launched 2026-09-29 16:31 next to S11-FL. S11-FL's recipe exactly, with the "
     "FOLD-Net macro (reports/field_layer/v3/ARCH_DESIGN.md): global + local field, field trunk with its own capacity, "
     "dark channel and strip pooling, packed compose, band-limited gain gradient; plus per-path targets (0.5 -> 0 by "
     "20k). Pre-registered @30k: dn >= 30.85, dr >= 35.63, dh >= 29.18 and dh >= S11-FL + 0.5; kill @18k if dh < 28.10.",
     90000, "S11-FL"),
    ("FL-V2", "#d6336c",
     "OUR ARCHITECTURE, refined -- STOPPED at 6k by user (behind S11; redesign in reports/field_layer/v3/)",
     "devon, bf16, seed 0, launched 2026-09-29 09:30, stopped ~15:20 at 6k (shared 4090: ~2.2 s/it). "
     "FL-V1 refined from its failure diagnosis: LayerNorm in the 1/4..1/16 BGBlock stages (affine+clip at full/half "
     "res), S11-matched capacity (enc [2,2,4,8], 12 middle; 14.64M params), bottleneck feature KD + wavelet loss. "
     "Target: close the gap to arm B (S11-FL).", 90000, "S11-W24-KD"),
    ("S11-FL", "#0ca678",
     "FL ablation arm B: S11 body + field/layer head -- STOPPED at 69k by user (dehaze behind S11)",
     "qbits, bf16, seed 0, 90k, launched 2026-09-29 05:12 alongside FL-V1. S11-W24-KD exactly (body, GT + response "
     "KD + feature KD) with the direct output head replaced by the FL-V1 field + layer head. Isolates the decomposition "
     "head from the BGBlocks: FL-V1 was ~3 dB behind S11 at 9k with field/layer cross-talk (fl_v1_progress.md).",
     90000, "S11-W24-KD"),
    ("FL-V1", "#e8590c",
     "Field + Layer v1 -- STOPPED at 18k (body too weak; see fl_v1_progress.md)",
     "qbits, bf16, seed 0, 90k (overnight 2026-09-29). J = mu + d + a*(I - L_hat - mu): a 1/16 field head "
     "(K=4 tent bank, log-gain a=(1+z/16)^16 in [0.25,4], mean-pivot offset) + a high-pass-projected layer head "
     "(exact projector), BGBlocks, no NAFBlock, no LayerNorm, static graph. 10.5M params; v0 INT8 S24 3.52 ms "
     "at 256^2. Losses as S47 minus bottleneck feature KD. Per-path teacher targets (THEORY.md Alg. 1) = v2.",
     90000, "S11-W24-KD"),
    ("S47-WAVSUB-s1", "#e07bc4",
     "S47 seed 1 -- STOPPED at 30k by user decision (qbits given to FL-V1)",
     "qbits (RTX 4080 SUPER, torch 2.13, bf16), fresh code copy in /var/tmp/minura/fyp-s47. "
     "Seed 0 passed derain (+1.10 clean) but failed dehaze (29.513; veil-removed -0.245 vs "
     "S11-s0). Control: devon's S11-W24-KD seed 1.", 90000, "S11-W24-KD-s1"),
    ("S43-CONT-BASE", "#2e90fa",
     "30k continuation of S11-W24-KD s0 -- moved devon -> qbits at 24k (2026-09-29 11:43)",
     "Devon, running alongside S48. Starts from S11-W24-KD seed 0's 90k EMA weights with a "
     "fresh short cosine; the control for S44-S46 (MSE on GT, KD decay). No same-axis "
     "control curve: compare its end point with S11 s0 (30.959 / 36.222 / 30.372).",
     30000, "none"),
    ("S47-WAVSUB", "#7a5af8",
     "wavelet-subband loss (finished) -- S48's control",
     "Devon, seed 0, 90k. CLEAN 30.954 / 37.241 / 29.513: derain +1.10 over the S11 3-seed "
     "mean (PASS), denoise PASS, dehaze guard FAIL (veil-removed -0.245 vs S11-s0); rain-region "
     "gap 1.955 -> 0.900 dB.", 90000, "S11-W24-KD"),
    ("S42-MDTA-DEC1", "#eb6834",
     "MDTA channel attention at dec1 (finished)",
     "Devon, seed 0, 90k. Not NPU-legal (MatMul/Softmax); tests whether teacher-style channel "
     "attention at dec1 helps.", 90000, "S11-W24-KD"),
]


INK, SUB, MUT = "#101828", "#475467", "#98a2b3"
LINE, SURF = "#e4e7ec", "#ffffff"
CTRL_C, BAND_C = "#94a3b8", "#f59e0b"
GOOD, BAD = "#067647", "#b42318"
TASKS = [("denoise", 0), ("derain", 1), ("dehaze", 2), ("mean", None)]


# ----------------------------------------------------------------- data
def load_hist(pat):
    fs = sorted(glob.glob(pat), key=os.path.getmtime)
    if not fs:
        return {}
    h = json.load(open(fs[-1]))
    return {r["iteration"]: (r.get("psnr_denoise"), r.get("psnr_derain"),
                             r.get("psnr_dehaze"))
            for r in h if r.get("iteration") and r.get("psnr_dehaze") is not None}


def remote_hists(target, key, repo, py):
    """Arms living on qbits. base64'd so no shell quoting is involved -- an earlier
    version passed the payload through repr() and the escapes reached python as text,
    silently hiding every qbits arm."""
    payload = """
import json,glob,os
out={}
run=set()
for c in glob.glob('/proc/[0-9]*/cmdline'):
    try:
        a=open(c,'rb').read().split(b'\\0')
        if b'src.train.train' in a and b'--arm' in a:
            sd=a[a.index(b'--seed')+1].decode() if b'--seed' in a else '0'
            ar=a[a.index(b'--arm')+1].decode(); run.add(ar if sd=='0' else ar+'-s'+sd)
    except Exception: pass
for f in glob.glob('runs/*/*/*/history.json'):
    try:
        h=json.load(open(f))
        if not h: continue
        it=h[-1].get('iteration') or 0
        _b=os.path.basename(os.path.dirname(f)); nm=_b.split('_seed')[0]
        _sd=_b.split('_seed')[1].split('_')[0] if '_seed' in _b else '0'
        nm=nm if _sd=='0' else nm+'-s'+_sd
        mt=os.path.getmtime(f)
        if nm in out and mt<=out[nm]['mtime']: continue
        mf=os.path.join(os.path.dirname(f),'metrics.json')
        m=json.load(open(mf)) if os.path.exists(mf) else {}
        tf=os.path.join(os.path.dirname(f),'trace.csv')
        out[nm]={'it':it,'mtime':mt,'div':m.get('iterations') if m.get('diverged') else None,
                 'beat':max(mt,os.path.getmtime(tf)) if os.path.exists(tf) else mt,
                 'proc':nm in run,
                 'series':[[r.get('iteration'),r.get('psnr_denoise'),
                 r.get('psnr_derain'),r.get('psnr_dehaze')] for r in h
                 if r.get('iteration') and r.get('psnr_dehaze') is not None]}
    except Exception: pass
print(json.dumps(out))
"""
    try:
        cmd = ("cd %s && %s -c " % (repo, py)
               + '"import base64;exec(base64.b64decode(\'%s\'))"'
               % base64.b64encode(payload.encode()).decode())
        out = subprocess.run(["ssh", "-i", os.path.expanduser(key), "-o", "BatchMode=yes",
                              "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
                              target, cmd],
                             capture_output=True, text=True, timeout=50).stdout
        return json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except Exception:
        return {}


def arm_name(run_dir_name):
    """'S47-WAVSUB_seed1_2026...' -> 'S47-WAVSUB-s1'; seed 0 keeps the bare arm name, so a
    second seed no longer overwrites the first on the dashboard."""
    base, _, rest = run_dir_name.partition("_seed")
    seed = rest.split("_")[0] if rest else "0"
    return base if seed in ("", "0") else f"{base}-s{seed}"


def running_arms():
    """Arms with a live `src.train.train --arm X` process on THIS host. A fresh checkpoint
    file says nothing about whether the process is still there (a run stopped by hand looked
    'training' for LIVE_MIN minutes)."""
    run = set()
    for c in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            a = open(c, "rb").read().split(b"\0")
            if b"src.train.train" in a and b"--arm" in a:
                arm = a[a.index(b"--arm") + 1].decode()
                seed = a[a.index(b"--seed") + 1].decode() if b"--seed" in a else "0"
                run.add(arm if seed == "0" else f"{arm}-s{seed}")
        except Exception:
            continue
    return run


def gather():
    now = datetime.datetime.now().timestamp()
    arms = {}
    local_run = running_arms()
    for f in glob.glob("runs/*/*/*/history.json"):
        try:
            h = json.load(open(f))
            if not h:
                continue
            nm = arm_name(os.path.basename(os.path.dirname(f)))
            mt = os.path.getmtime(f)
            if nm in arms and mt <= arms[nm]["mtime"]:
                continue
            s = {r["iteration"]: (r.get("psnr_denoise"), r.get("psnr_derain"),
                                  r.get("psnr_dehaze"))
                 for r in h if r.get("iteration") and r.get("psnr_dehaze") is not None}
            mf = os.path.join(os.path.dirname(f), "metrics.json")
            m = json.load(open(mf)) if os.path.exists(mf) else {}
            # trace.csv (train.trace_every) is a heartbeat between checkpoints: a run
            # resumed from an old checkpoint is live long before its next history row.
            tf = os.path.join(os.path.dirname(f), "trace.csv")
            if s:
                arms[nm] = dict(host="devon", mtime=mt, series=s, it=max(s),
                                div=m.get("iterations") if m.get("diverged") else None,
                                beat=max(mt, os.path.getmtime(tf)) if os.path.exists(tf) else mt,
                                proc=nm in local_run)
        except Exception:
            continue
    for label, target, key, repo, py in REMOTES:
        for nm, e in remote_hists(target, key, repo, py).items():
            s = {q[0]: (q[1], q[2], q[3]) for q in e["series"]}
            if s and (nm not in arms or e["mtime"] > arms[nm]["mtime"]):
                arms[nm] = dict(host=label, mtime=e["mtime"], series=s, it=max(s),
                                div=e.get("div"), beat=e.get("beat", e["mtime"]),
                                proc=e.get("proc"))
    for a in arms.values():
        a["age"] = (now - a["beat"]) / 60.0
        # the process table decides when the host reported it; file age is the fallback
        a["live"] = a["proc"] if a.get("proc") is not None else a["age"] < LIVE_MIN
    return arms


def val(triple, idx):
    return sum(triple) / 3.0 if idx is None else triple[idx]


# ----------------------------------------------------------------- svg helpers
W, H = 620, 300
PAD_L, PAD_R, PAD_T, PAD_B = 68, 22, 24, 42


def sx(it):
    return PAD_L + (W - PAD_L - PAD_R) * min(max(it, 0), TARGET) / float(TARGET)


def sy(v, lo, hi):
    if hi <= lo:
        hi = lo + 1e-6
    return PAD_T + (H - PAD_T - PAD_B) * (1.0 - (v - lo) / (hi - lo))


def path(pts):
    return " ".join(("M" if i == 0 else "L") + "%.1f %.1f" % p for i, p in enumerate(pts))


def esc(s):
    return html.escape(str(s))


def axis(lo, hi, unit=""):
    """X ticks across the FULL 0-TARGET domain (6-ish ticks), plus 5 y ticks."""
    o = []
    step = max(15000, int(round(TARGET / 6.0 / 15000.0)) * 15000)
    for t in range(0, TARGET + 1, step):
        x = sx(t)
        o.append("<line x1='%.1f' y1='%d' x2='%.1f' y2='%d' stroke='%s' stroke-width='1'/>"
                 % (x, PAD_T, x, H - PAD_B, LINE))
        o.append("<text x='%.1f' y='%d' class='tk' text-anchor='middle'>%s</text>"
                 % (x, H - PAD_B + 20, "0" if t == 0 else "%dk" % (t // 1000)))
    for i in range(5):
        v = lo + (hi - lo) * i / 4.0
        y = sy(v, lo, hi)
        o.append("<line x1='%d' y1='%.1f' x2='%d' y2='%.1f' stroke='%s' stroke-width='1'/>"
                 % (PAD_L, y, W - PAD_R, y, LINE))
        o.append("<text x='%d' y='%.1f' class='tk' text-anchor='end'>%.2f%s</text>"
                 % (PAD_L - 9, y + 4, v, unit))
    return "".join(o)


def chart_abs(name, colour, arm, ctl, idx, task, gid):
    """Absolute PSNR: arm, control and teacher on the arm's own fixed 0-TARGET axis."""
    its = sorted(arm)
    cits = sorted(ctl)
    if not its:
        return ""
    tv = TEACHER[task]
    vals = [val(arm[i], idx) for i in its] + [val(ctl[i], idx) for i in cits] + [tv]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.14 + 0.05
    lo, hi = lo - pad, hi + pad
    o = ["<defs><linearGradient id='g%s' x1='0' y1='0' x2='0' y2='1'>" % gid,
         "<stop offset='0%%' stop-color='%s' stop-opacity='.26'/>" % colour,
         "<stop offset='100%%' stop-color='%s' stop-opacity='0'/>" % colour,
         "</linearGradient></defs>", axis(lo, hi)]
    # teacher target
    ty = sy(tv, lo, hi)
    o.append("<line x1='%d' y1='%.1f' x2='%d' y2='%.1f' stroke='%s' stroke-width='1.5' "
             "stroke-dasharray='5 4' opacity='.85'/>" % (PAD_L, ty, W - PAD_R, ty, GOOD))
    o.append("<text x='%d' y='%.1f' class='tl' fill='%s' text-anchor='end'>teacher</text>"
             % (W - PAD_R - 8, ty - 7, GOOD))
    # control
    if cits:
        cp = [(sx(i), sy(val(ctl[i], idx), lo, hi)) for i in cits]
        o.append("<path d='%s' fill='none' stroke='%s' stroke-width='2' opacity='.85'/>"
                 % (path(cp), CTRL_C))
    # arm, with gradient area
    ap = [(sx(i), sy(val(arm[i], idx), lo, hi)) for i in its]
    o.append("<path d='%s L%.1f %d L%.1f %d Z' fill='url(#g%s)'/>"
             % (path(ap), ap[-1][0], H - PAD_B, ap[0][0], H - PAD_B, gid))
    o.append("<path d='%s' fill='none' stroke='%s' stroke-width='3' "
             "stroke-linejoin='round' stroke-linecap='round'/>" % (path(ap), colour))
    for (x, y), i in zip(ap, its):
        o.append("<circle cx='%.1f' cy='%.1f' r='5' fill='%s' stroke='%s' "
                 "stroke-width='2'><title>%s @ %s iters\n%s %.4f dB\nteacher %.4f "
                 "(gap %+.3f)</title></circle>"
                 % (x, y, colour, SURF, esc(name), "{:,}".format(i), task,
                    val(arm[i], idx), tv, val(arm[i], idx) - tv))
    last = val(arm[its[-1]], idx)
    o.append("<text x='%.1f' y='%.1f' class='tl' fill='%s'>%.3f</text>"
             % (min(ap[-1][0] + 9, W - PAD_R - 42), ap[-1][1] - 9, colour, last))
    return "<svg viewBox='0 0 %d %d' role='img'>%s</svg>" % (W, H, "".join(o))


def chart_delta(name, colour, arm, ctl, noise, idx, task):
    """arm minus control, against the control's own seed-to-seed band."""
    common = sorted(set(arm) & set(ctl))
    if not common:
        return "", None, None
    d = [val(arm[i], idx) - val(ctl[i], idx) for i in common]
    bnd = [band_at(noise, i, idx) for i in common]
    bb = [b for b in bnd if b is not None] or [0.0]
    m = max(max(abs(x) for x in d), max(bb)) * 1.35 + 1e-3
    lo, hi = -m, m
    o = [axis(lo, hi)]
    if any(b is not None for b in bnd):
        up = [(sx(i), sy(b or 0, lo, hi)) for i, b in zip(common, bnd)]
        dn = [(sx(i), sy(-(b or 0), lo, hi)) for i, b in zip(common, bnd)][::-1]
        o.append("<path d='%s L%s Z' fill='%s' opacity='.16'/>"
                 % (path(up), path(dn)[1:], BAND_C))
    zy = sy(0, lo, hi)
    o.append("<line x1='%d' y1='%.1f' x2='%d' y2='%.1f' stroke='%s' stroke-width='1.4'/>"
             % (PAD_L, zy, W - PAD_R, zy, SUB))
    dp = [(sx(i), sy(v, lo, hi)) for i, v in zip(common, d)]
    col = GOOD if d[-1] > 0 else BAD
    o.append("<path d='%s' fill='none' stroke='%s' stroke-width='3.2' "
             "stroke-linejoin='round' stroke-linecap='round'/>" % (path(dp), col))
    for (x, y), i, v, b in zip(dp, common, d, bnd):
        verdict = "no band yet" if b is None else \
            ("OUTSIDE the noise band" if abs(v) > b else "inside the noise band")
        o.append("<circle cx='%.1f' cy='%.1f' r='5' fill='%s' stroke='%s' "
                 "stroke-width='2'><title>%s @ %s\n%s delta %+.4f dB\n%s</title></circle>"
                 % (x, y, col, SURF, esc(name), "{:,}".format(i), task, v, verdict))
    return ("<svg viewBox='0 0 %d %d' role='img'>%s</svg>" % (W, H, "".join(o)),
            d[-1], bnd[-1])


def band_at(noise, it, idx):
    if not noise:
        return None
    k = min(noise, key=lambda x: abs(x - it))
    t = noise[k]
    return sum(t) / 3.0 if idx is None else t[idx]


def control_noise():
    a, b = load_hist(CONTROL), load_hist(CONTROL_SEED1)
    return {i: tuple(abs(a[i][k] - b[i][k]) for k in range(3))
            for i in sorted(set(a) & set(b))}


# ----------------------------------------------------------------- page
CSS = """
*{box-sizing:border-box}
body{margin:0;padding:0;background:#f6f8fb;color:#101828;
 font:14px/1.6 ui-sans-serif,-apple-system,'Segoe UI',Roboto,sans-serif}
.wrap{max-width:1500px;margin:0 auto;padding:0 26px 56px}
.hero{background:linear-gradient(135deg,#0b1728 0%,#16304d 45%,#1b4a6b 100%);
 color:#fff;padding:30px 26px 26px;margin-bottom:22px;
 border-bottom:1px solid rgba(255,255,255,.08)}
.hero .in{max-width:1500px;margin:0 auto}
.hero h1{margin:0 0 6px;font-size:25px;font-weight:660;letter-spacing:-.4px}
.hero p{margin:0;color:#a9c4dc;font-size:13px}
.hero .tg{display:inline-block;margin-top:12px;padding:5px 13px;border-radius:999px;
 background:rgba(255,255,255,.11);font-size:12px;color:#d6e6f5;
 border:1px solid rgba(255,255,255,.14)}
h2{font-size:12px;margin:30px 0 10px;color:#475467;font-weight:680;
 text-transform:uppercase;letter-spacing:.9px}
.card{background:#fff;border:1px solid #e4e7ec;border-radius:14px;padding:18px 20px;
 margin:12px 0;box-shadow:0 1px 3px rgba(16,24,40,.05)}
.armhd{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:2px}
.armhd h3{margin:0;font-size:18px;font-weight:680;letter-spacing:-.2px}
.chip{padding:3px 10px;border-radius:999px;font-size:11px;font-weight:650}
.run{background:linear-gradient(135deg,#d1fae5,#a7f3d0);color:#065f46}
.idle{background:#f2f4f7;color:#667085}
.dead{background:#fee4e2;color:#b42318}
.done{background:#e0eaff;color:#3538cd}
.note{color:#475467;font-size:12.5px;margin:4px 0 0;max-width:96ch}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
 gap:10px;margin:14px 0 6px}
.tile{border:1px solid #e4e7ec;border-radius:11px;padding:11px 13px;
 background:linear-gradient(180deg,#fff,#fbfcfe)}
.tile .k{font-size:10.5px;color:#667085;text-transform:uppercase;letter-spacing:.7px}
.tile .v{font-size:21px;font-weight:690;font-variant-numeric:tabular-nums;margin-top:3px}
.tile .s{font-size:11px;color:#98a2b3;font-variant-numeric:tabular-nums}
.good{color:#067647}.bad{color:#b42318}.dim{color:#98a2b3}
.grid4{display:grid;grid-template-columns:repeat(2,1fr);gap:18px;margin-top:10px}
@media (max-width:900px){.grid4{grid-template-columns:1fr}}
.pan{border:1px solid #eef1f5;border-radius:13px;padding:12px 12px 8px;background:#fff}
.pan .t{font-size:14px;font-weight:670;color:#344054;text-align:center;margin-bottom:4px}
svg{width:100%;height:auto;display:block}
.tk{font-size:12px;fill:#98a2b3;font-family:ui-monospace,monospace}
.tl{font-size:14px;font-weight:670;font-family:ui-monospace,monospace}
.lg{display:flex;gap:16px;flex-wrap:wrap;font-size:11.5px;color:#475467;margin-top:10px}
.lg i{display:inline-block;width:15px;height:3px;border-radius:2px;vertical-align:middle;
 margin-right:5px}
.bar{height:7px;background:#eef1f5;border-radius:4px;overflow:hidden;margin-top:7px}
.bar>i{display:block;height:100%;border-radius:4px;
 background:linear-gradient(90deg,#2a78d6,#38bdf8)}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:6px}
th{text-align:left;color:#667085;font-weight:640;padding:7px 10px;font-size:10.5px;
 text-transform:uppercase;letter-spacing:.6px;border-bottom:1px solid #e4e7ec}
td{padding:6px 10px;border-bottom:1px solid #f2f4f7;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:none}
code{background:#f2f4f7;padding:1px 6px;border-radius:4px;font-size:11.5px}
"""


#: the shared FYP workspace (one folder per teammate) on devon
_TEAM_ROOT = os.environ.get("FYP_WORKSPACE", os.path.join(os.path.expanduser("~"), "FYP", "Workspace"))
#: teammates' jobs sharing our GPUs, shown read-only (their workspaces are never written to).
#: (owner, host, match in the process command line, log file, run dir, description)
TEAM_JOBS = [
    ("Himeth", "devon", "train_scratch.py --out AdaIR/runs/scratch/S0_control",
     os.path.join(_TEAM_ROOT, "Himeth/logs/scratch_S0_control.log"),
     os.path.join(_TEAM_ROOT, "Himeth/AdaIR/runs/scratch/S0_control"),
     "AdaIR trained FROM SCRATCH with the authors' recipe -- the from-scratch control every later "
     "from-scratch variant is compared against. 28.8M params, fp32, L1 + AdamW 2e-4, batch 32 as "
     "micro 2 x accum 16 at 128x128, 20 epochs (the paper's ablation length, schedule scaled 150 -> 20). "
     "Shares devon's RTX 4090 with our jobs; while it runs ours train ~3-4x slower."),
]
_STEP_RE = re.compile(r"step\s+(\d+)/(\d+)\s+ep\s+(\d+)\s+loss\s+([\d.]+)\s+lr\s+([\d.e+-]+)\s+"
                      r"([\d.]+)s/step\s+eta\s+([\d.]+)h\s+peak\s+([\d.]+)GB")


def team_jobs():
    """Last progress line of each teammate job (read-only), plus liveness and epoch-checkpoint times."""
    try:
        procs = subprocess.run(["ps", "-eo", "pid,etimes,args"], capture_output=True, text=True).stdout
    except Exception:
        procs = ""
    out = []
    for owner, host, match, log, rundir, desc in TEAM_JOBS:
        j = {"owner": owner, "host": host, "desc": desc, "log": log}
        line = next((l for l in procs.splitlines() if match in l and "grep" not in l), None)
        j["live"] = line is not None
        if line:
            j["up_h"] = int(line.split()[1]) / 3600
        try:
            with open(log, "rb") as f:
                f.seek(0, 2); f.seek(max(0, f.tell() - 20000))
                tail = f.read().decode("utf8", "replace").splitlines()
            m = next((_STEP_RE.search(l) for l in reversed(tail) if _STEP_RE.search(l)), None)
            if m:
                j.update(step=int(m[1]), total=int(m[2]), epoch=int(m[3]), loss=float(m[4]),
                         lr=float(m[5]), sps=float(m[6]), eta_h=float(m[7]), peak=float(m[8]))
            j["log_age_min"] = (time.time() - os.path.getmtime(log)) / 60
        except OSError:
            pass
        j["epochs"] = sorted((os.path.basename(p), os.path.getmtime(p))
                             for p in glob.glob(os.path.join(rundir, "epoch_*.pt")))
        _cfg = os.path.join(rundir, "config.json")          # written once at launch
        if os.path.exists(_cfg):
            j["epochs"].insert(0, ("start (config.json)", os.path.getmtime(_cfg)))
        out.append(j)
    return out


def team_section():
    body = "<h2>Team jobs on our GPUs</h2>"
    for j in team_jobs():
        if j.get("step") is None:
            st = "<span class='chip idle'>no progress line</span>"
        elif j["live"]:
            st = "<span class='chip run'>training</span>"
        elif j["step"] >= j["total"]:
            st = "<span class='chip done'>finished</span>"
        else:
            st = "<span class='chip dead'>not running</span>"
        body += ("<div class='card'><div class='armhd'><h3>%s &middot; %s</h3>%s</div>"
                 "<p class='note'>%s</p>" % (esc(j["owner"]), esc(j["host"]), st, esc(j["desc"])))
        if j.get("step") is not None:
            fin = datetime.datetime.now() + datetime.timedelta(hours=j["eta_h"])
            ep_rows = ""
            prev = None
            for name, mt in j["epochs"]:
                d = "" if prev is None else "%.1f h" % ((mt - prev) / 3600)
                ep_rows += "<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                    esc(name), datetime.datetime.fromtimestamp(mt).strftime("%m-%d %H:%M"), d)
                prev = mt
            body += ("<div class='tiles'>"
                     "<div class='tile'><div class='k'>step</div><div class='v'>{:,}</div>"
                     "<div class='s'>of {:,} &middot; epoch {} of 20</div>"
                     "<div class='bar'><i style='width:{:.1f}%'></i></div></div>"
                     "<div class='tile'><div class='k'>speed</div><div class='v'>{:.2f} s</div>"
                     "<div class='s'>per step</div></div>"
                     "<div class='tile'><div class='k'>eta</div><div class='v'>{:.0f} h</div>"
                     "<div class='s'>~ {}</div></div>"
                     "<div class='tile'><div class='k'>loss (L1)</div><div class='v'>{:.4f}</div>"
                     "<div class='s'>lr {:.2e}</div></div>"
                     "<div class='tile'><div class='k'>peak vram</div><div class='v'>{:.1f} GB</div>"
                     "<div class='s'>log updated {:.0f} min ago</div></div>"
                     "</div>").format(j["step"], j["total"], j["epoch"], 100.0 * j["step"] / j["total"],
                                      j["sps"], j["eta_h"], fin.strftime("%a %m-%d %H:%M"), j["loss"],
                                      j["lr"], j["peak"], j.get("log_age_min", 0))
            if ep_rows:
                body += ("<table><tr><th>epoch checkpoint</th><th>written</th><th>epoch time</th></tr>"
                         "%s</table>" % ep_rows)
        body += "<p class='note dim' style='margin-top:8px'>read-only from <code>%s</code></p></div>" % esc(j["log"])
    return body


def main():
    arms = gather()
    s11 = load_hist(CONTROL)            # devon S11-W24-KD seed 0 (bf16)
    noise = control_noise()
    now = datetime.datetime.now()

    live = [r for r in ARMS if r[0] in arms]
    body = ""

    # ---- status tiles
    body += "<h2>Live</h2><div class='tiles'>"
    for name, colour, short, _d, tgt, _c in ARMS:
        set_target(tgt)
        a = arms.get(name)
        it = a["it"] if a else 0
        # A run with no fresh checkpoint is not "waiting": it diverged, finished or stopped.
        if not a:
            st = "<span class='chip idle'>queued &middot; first checkpoint at 3,000</span>"
        elif a.get("div"):
            st = "<span class='chip dead'>diverged at {:,}</span>".format(a["div"])
        elif it >= tgt:
            st = "<span class='chip done'>finished</span>"
        elif a["live"]:
            st = "<span class='chip run'>training</span>"
        else:
            st = ("<span class='chip idle'>stopped &middot; last checkpoint {:,}, %.0f h ago</span>"
                  % (a["age"] / 60)).format(it)
        body += ("<div class='tile'><div class='k'>%s &middot; %s</div>"
                 "<div class='v' style='color:%s'>%s</div>"
                 "<div class='s'>of %s &middot; %s</div>"
                 "<div class='bar'><i style='width:%.1f%%'></i></div>"
                 "<div class='s' style='margin-top:7px'>%s</div></div>"
                 % (esc(name), esc(a["host"]) if a else "queued", colour,
                    "{:,}".format(it), "{:,}".format(tgt), esc(short),
                    100.0 * it / TARGET, st))
    body += "</div>"

    # ---- teammates' jobs sharing our GPUs (read-only)
    body += team_section()

    # ---- per-arm charts
    for name, colour, short, desc, tgt, cname in ARMS:
        set_target(tgt)
        a = arms.get(name)
        ctl = s11 if cname == "S11-W24-KD" else arms.get(cname, {}).get("series", {})
        body += ("<div class='card'><div class='armhd'><h3>%s</h3>"
                 "<span class='chip' style='background:%s22;color:%s'>vs %s</span>"
                 "</div><p class='note'>%s</p>" % (esc(name), colour, colour, esc(cname), esc(desc)))
        if not a:
            body += ("<p class='note dim' style='margin-top:12px'>No checkpoint yet &mdash; "
                     "the first one lands at iteration 3,000.</p></div>")
            continue
        rows = []
        body += "<h2 style='margin-top:16px'>PSNR against the teacher target</h2><div class='grid4'>"
        for gi, (task, idx) in enumerate(TASKS):
            body += ("<div class='pan'><div class='t'>%s</div>%s</div>"
                     % (task, chart_abs(name, colour, a["series"], ctl, idx, task,
                                        "%s%d" % (name.replace("-", ""), gi))))
        body += "</div>"
        body += ("<div class='lg'><span><i style='background:%s'></i>%s</span>"
                 "<span><i style='background:%s'></i>%s (control)</span>"
                 "<span><i style='background:%s'></i>teacher target</span></div>"
                 % (colour, esc(name), CTRL_C, esc(cname), GOOD))

        body += ("<h2 style='margin-top:22px'>Difference from the control</h2>"
                 "<div class='grid4'>")
        for task, idx in TASKS:
            svg, last, bnd = chart_delta(name, colour, a["series"], ctl, noise, idx, task)
            body += ("<div class='pan'><div class='t'>%s%s</div>%s</div>"
                     % (task,
                        "" if last is None else
                        " <span class='%s'>%+.3f</span>"
                        % (("good" if last > 0 else "bad")
                           if (bnd is not None and abs(last) > bnd) else "dim", last),
                        svg or "<p class='note dim'>no shared checkpoint yet</p>"))
            rows.append((task, last, bnd))
        body += "</div>"
        body += ("<div class='lg'><span><i style='background:%s'></i>delta</span>"
                 "<span><i style='background:%s;opacity:.35'></i>control's own seed-to-seed "
                 "disagreement &mdash; inside it means no effect</span></div>" % (GOOD, BAND_C))

        # table view (satisfies the contrast-relief rule and gives copyable numbers)
        last_it = max(a["series"])
        body += ("<table><tr><th>@ %s iters</th><th>PSNR</th><th>vs control</th>"
                 "<th>noise band</th><th>verdict</th><th>gap to teacher</th></tr>"
                 % "{:,}".format(last_it))
        for (task, idx), (_t, dv, bd) in zip(TASKS, rows):
            v = val(a["series"][last_it], idx)
            vd = ("&mdash;" if dv is None or bd is None else
                  ("<b class='%s'>outside</b>" % ("good" if dv > 0 else "bad")
                   if abs(dv) > bd else "<span class='dim'>inside</span>"))
            body += ("<tr><td>%s</td><td>%.4f</td><td class='%s'>%s</td><td class='dim'>%s"
                     "</td><td>%s</td><td class='%s'>%+.4f</td></tr>"
                     % (task, v,
                        "dim" if dv is None or bd is None or abs(dv) <= bd
                        else ("good" if dv > 0 else "bad"),
                        "&mdash;" if dv is None else "%+.4f" % dv,
                        "&mdash;" if bd is None else "&plusmn;%.4f" % bd, vd,
                        "good" if v - TEACHER[task] >= 0 else "bad", v - TEACHER[task]))
        body += "</table></div>"

    nb = ""
    if noise:
        k = max(noise)
        nb = ("control seed-to-seed disagreement @ %s: %.3f / %.3f / %.3f dB"
              % ("{:,}".format(k), *noise[k]))

    page = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<meta http-equiv='refresh' content='90'>"
            "<title>FYP live &middot; closing the teacher gap</title>"
            "<style>%s</style></head><body>"
            "<div class='hero'><div class='in'><h1>Closing the gap to AdaIR</h1>"
            "<p>Live training &middot; generated %s &middot; auto-refresh 90s</p>"
            "<div class='tg'>teacher <code style='background:rgba(255,255,255,.12);"
            "color:#eaf3fb'>adair3d</code> &nbsp;31.253 / 38.641 / 30.072 dB"
            "&nbsp; &middot; &nbsp;%s</div></div></div>"
            "<div class='wrap'>%s</div></body></html>"
            % (CSS, now.strftime("%Y-%m-%d %H:%M:%S"), esc(nb), body))

    open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf8").write(page)
    print("wrote %s/index.html  (%d/%d arms have data, %d control seed-pairs)"
          % (OUT_DIR, len(live), len(ARMS), len(noise)))


if __name__ == "__main__":
    main()
