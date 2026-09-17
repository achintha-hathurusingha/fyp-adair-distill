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

os.chdir("/home/minura/fyp-adair-distill")
OUT_DIR = "reports/dashboard"
os.makedirs(OUT_DIR, exist_ok=True)

QBITS = "192.248.10.67"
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
ARMS = [
    ("S31-PAFB", "#0d9488",
     "the collaborator's pyramid block, as designed",
     "LIVE on qbits. Minura/Spatial-Lowpass-Filter's Pyramid Adaptive Frequency Block, "
     "ported BIT-IDENTICALLY (max abs output difference 0.0 against the original) and "
     "wired at the three decoder sites AdaIR-style. It replaces AdaIR's FFT-based FMiM "
     "with a pyramid low-pass built only from a fixed depthwise Gaussian, AvgPool2d and "
     "static bilinear interpolation. Independent characterisation confirms the primitive: "
     "level-to-sigma holds to 1.1% (measured 1.945/3.947/7.918/15.835 vs a claimed "
     "2/4/8/16), DC gain is exactly 1.0 to 1.19e-7 (the INT8-overflow guarantee), and "
     "under deployment padding it is 5.7x MORE shift-invariant than an exact Gaussian. "
     "Legalised from FAIL to CONDITIONAL: new ONNX op types 7 -> 2, with Softmax, "
     "ReduceMax, Equal, Expand and Where all eliminated -- two of the three substitutions "
     "BITWISE EXACT. +0.897% params. HONEST EXPECTATION, recorded first: five frequency "
     "blocks here have all returned null, and AdaIR's own FMiM -- the module this "
     "reimplements -- measures +0.056 dB against its paper's claimed +1.58. This is a fair "
     "test of a careful implementation, not a prediction. BAR: derain >= 36.44.", 90000),
    ("S32-PAFB-SP", "#b5179e",
     "same block, per-pixel cutoff map",
     "LIVE on qbits. Byte-identical to S31 except one line: the cutoff head's global "
     "average pool is removed, so the cutoff becomes a per-pixel H x W map instead of one "
     "scalar per image. Same convolutions, same parameter count (16,781,583 both), same "
     "normalisation, same branch bank. The one-variable property is independently "
     "verified, not asserted: flipping the flag reproduces the other mode BITWISE, and a "
     "spatially-CONSTANT cutoff map makes the modes agree BITWISE. THIS IS OUR DEVIATION "
     "-- the source design rules per-pixel cutoffs out explicitly on scope grounds, so "
     "credit and blame differ from S31. Why test it anyway: our oracle puts per-patch "
     "SPATIAL adaptation at 2.24 of 3.48 dB on derain against a band-gate ceiling of 0.87, "
     "and a per-pixel cutoff is the closest thing in this block to that operator. RISK, "
     "recorded before the run: the two arms start 2.6e-4 apart in relative RMS, so any "
     "difference must be LEARNED, and against a single-draw SE of 0.284 dB they may return "
     "a sub-floor difference. Its control is S31-PAFB, not the baseline.", 90000),
    ("S30-MAX", "#b5179e",
     "beat the teacher -- NPU legality set aside",
     "LIVE on qbits. The composition arm. Every path to closing our 2.418 dB derain deficit "
     "is blocked by 1.509 dB of task INTERFERENCE, and the teacher's own interference on "
     "derain is 0.26 dB -- we are 5.8x worse. The one evidence-backed explanation is that "
     "the teacher has MDTA, a full C x C content-dependent channel mixing, while our student "
     "has SCA, a diagonal gate that can only SCALE channels: replacing the teacher's MDTA "
     "with the BEST POSSIBLE diagonal gate costs it 15.153 dB on derain, and the diagonal "
     "direction has median cosine 0.065 with what MDTA actually emits. Bolting routing onto "
     "a trained-without-it student did nothing (S27-TGR); training WITH it from scratch has "
     "never been tested, because Softmax and MatMul are outside the NPU allowlist. That "
     "constraint is deliberately set aside here. PLACEMENT IS MEASURED: the teacher's "
     "stage-wise ablation puts routing at full-res encoder (-13.620 denoise) and half-res "
     "decoder (-13.493 derain, a 42x ratio) and FREE at the bottleneck (-0.002 / -0.166), so "
     "MDTA sits at enc0/enc1/dec1/dec2/dec3 and skips the 512-channel middle -- the cheap "
     "choice and the well-supported one coincide, costing +0.60% params. With w32 (+0.230 "
     "derain) and 180k (+0.522, our largest lever), at 29,634,795 params it is +3.0% vs the "
     "teacher: comparable scale, not winning by size. Task reweighting EXCLUDED -- it buys "
     "+0.474 derain but costs -0.771 dehaze, making the mean worse. PRIMARY BAR: derain >= "
     "37.50. HONEST EXPECTATION, recorded before the run: the arithmetic puts this near "
     "parity, not clearly past 38.6412 -- that likely also needs rain augmentation, the one "
     "lever never touched.", 180000),
    ("S22-DR1T-W24", "#0d9488",
     "the control that has never existed",
     "LIVE. Single-task DERAIN at width 24 -- derain_only_kd.yaml with ONE line changed, "
     "width 16 -> 24. Every single-task derain arm in this project is w16, so the 1.967 dB "
     "interference figure that motivates S21-DLW, and the framing of the whole problem, "
     "rest on transferring a w16 number to a w24 model. This measures it. NOT a treatment, "
     "so no PSNR bar -- the READ is pre-registered instead: land near 37.1 and interference "
     "at w24 is ~0.9 dB with a ~1.5 dB specialist gap, both real and worth chasing; land "
     "near 36.2 and there is NO interference at w24, meaning every interference-based "
     "intervention we have run or planned was aimed at nothing and the target becomes data "
     "and schedule. Report BOTH the 27,000 peak -- where both w16 seeds peaked, to the "
     "iteration, before declining -- and the 90k final. Expect overfitting: 200 unique "
     "images, 16/16 batch slots, ~14,400 passes by 90k.", 90000),
    ("S21-DLW", "#7a5af8",
     "derain gets a real vote, without touching the data",
     "LIVE. Per-task GT loss weight, derain 4.0. NOT the sampler weight S13-DW used: batch "
     "composition is byte-identical to the control at 5.33 slots per task, only the "
     "reduction changes. From a measurement on our own checkpoint: per-task gradients are "
     "near-ORTHOGONAL (all 24 pairwise cosines within ~2 SE of zero), so gradient surgery "
     "has nothing to repair -- but derain writes just 3.5% of the shared encoder against "
     "dehaze's 89.5%, and 1.8% of the stem against 94.9%. Derain is not losing a "
     "tug-of-war; it has almost no vote. Weight 4.0 takes its share of the reduction from "
     "31.2% to 64.5% while the loss SCALE moves 0.1%, so the effective LR is unchanged. "
     "Chosen over the sampler because derain has only 200 unique images: a sampler weight "
     "buys its share by re-showing those same 200 AND cutting dehaze from 13.3 passes to "
     "10.0. BAR: derain >= 36.44 dB. GUARD: mean3 >= 32.3176.", 90000),
    ("S11-W24-KD-LONG", "#eb6834",
     "the only arm that varies what all twenty share",
     "LIVE on qbits. 90k -> 180k, nothing else changed. Every capacity and KD conclusion we "
     "have is measured at 90k, under half the field standard (Restormer 300k, NAFNet 200k, "
     "AdaIR 150 epochs). Undertraining independently produces BOTH symptoms we have been "
     "reading as capacity effects: a flat GT-only width curve, and an inflated KD benefit "
     "at larger widths, since KD is a documented convergence accelerator. After 0-for-8 on "
     "architecture, this is the arm that can break the pattern rather than add a 21st point "
     "to it. A fresh 180k cosine, not a resume -- compare FINAL vs FINAL. BAR: mean gap > "
     "0.402 dB.", 180000),
    ("S27-TGR", "#94a3b8",
     "channel routing -- STOPPED at 48k, negative",
     "STOPPED at 48,000 of 90,000. Derain NEGATIVE on 10 consecutive checkpoints since 18k, "
     "mean -0.028 over all 15, against a bar of +0.30; denoise +0.019, i.e. nothing. The "
     "causal ablation behind it STANDS -- the best possible diagonal gate costs the TEACHER "
     "15.153 dB on derain, 30x its bar, and this was the only block ever to pass the export "
     "gate. What fell is the inference: a student trained WITHOUT routing does not recover "
     "that by being given routing. The teacher's 15 dB was measured by REMOVING a capability "
     "it trained around for 150 epochs; our student trained around its ABSENCE just as "
     "thoroughly and lands within 2.4 dB anyway. Second failed transplant of the day, after "
     "S26-GML. Measuring a mechanism does not license installing it. 0 for 8.", 90000),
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


def remote_hists():
    """Arms living on qbits. base64'd so no shell quoting is involved -- an earlier
    version passed the payload through repr() and the escapes reached python as text,
    silently hiding every qbits arm."""
    payload = """
import json,glob,os
out={}
for f in glob.glob('runs/*/*/*/history.json'):
    try:
        h=json.load(open(f))
        if not h: continue
        it=h[-1].get('iteration') or 0
        nm=os.path.basename(os.path.dirname(f)).split('_seed')[0]
        mt=os.path.getmtime(f)
        if nm in out and mt<=out[nm]['mtime']: continue
        out[nm]={'it':it,'mtime':mt,'series':[[r.get('iteration'),r.get('psnr_denoise'),
                 r.get('psnr_derain'),r.get('psnr_dehaze')] for r in h
                 if r.get('iteration') and r.get('psnr_dehaze') is not None]}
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
    now = datetime.datetime.now().timestamp()
    arms = {}
    for f in glob.glob("runs/*/*/*/history.json"):
        try:
            h = json.load(open(f))
            if not h:
                continue
            nm = os.path.basename(os.path.dirname(f)).split("_seed")[0]
            mt = os.path.getmtime(f)
            if nm in arms and mt <= arms[nm]["mtime"]:
                continue
            s = {r["iteration"]: (r.get("psnr_denoise"), r.get("psnr_derain"),
                                  r.get("psnr_dehaze"))
                 for r in h if r.get("iteration") and r.get("psnr_dehaze") is not None}
            if s:
                arms[nm] = dict(host="devon", mtime=mt, series=s, it=max(s))
        except Exception:
            continue
    for nm, e in remote_hists().items():
        s = {q[0]: (q[1], q[2], q[3]) for q in e["series"]}
        if s and (nm not in arms or e["mtime"] > arms[nm]["mtime"]):
            arms[nm] = dict(host="qbits", mtime=e["mtime"], series=s, it=max(s))
    for a in arms.values():
        a["age"] = (now - a["mtime"]) / 60.0
        a["live"] = a["age"] < 70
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


def main():
    arms = gather()
    ctl = load_hist(CONTROL)
    noise = control_noise()
    now = datetime.datetime.now()

    live = [r for r in ARMS if r[0] in arms]
    body = ""

    # ---- status tiles
    body += "<h2>Live</h2><div class='tiles'>"
    for name, colour, short, _d, tgt in ARMS:
        set_target(tgt)
        a = arms.get(name)
        it = a["it"] if a else 0
        st = ("<span class='chip run'>training</span>" if a and a["live"]
              else "<span class='chip idle'>waiting for first checkpoint</span>")
        body += ("<div class='tile'><div class='k'>%s &middot; %s</div>"
                 "<div class='v' style='color:%s'>%s</div>"
                 "<div class='s'>of %s &middot; %s</div>"
                 "<div class='bar'><i style='width:%.1f%%'></i></div>"
                 "<div class='s' style='margin-top:7px'>%s</div></div>"
                 % (esc(name), esc(a["host"]) if a else "queued", colour,
                    "{:,}".format(it), "{:,}".format(tgt), esc(short),
                    100.0 * it / TARGET, st))
    body += "</div>"

    # ---- per-arm charts
    for name, colour, short, desc, tgt in ARMS:
        set_target(tgt)
        a = arms.get(name)
        body += ("<div class='card'><div class='armhd'><h3>%s</h3>"
                 "<span class='chip' style='background:%s22;color:%s'>vs S11-W24-KD</span>"
                 "</div><p class='note'>%s</p>" % (esc(name), colour, colour, esc(desc)))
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
                 "<span><i style='background:%s'></i>S11-W24-KD (control)</span>"
                 "<span><i style='background:%s'></i>teacher target</span></div>"
                 % (colour, esc(name), CTRL_C, GOOD))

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
