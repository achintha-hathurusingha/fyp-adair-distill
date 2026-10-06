"""Every model we have, best-available number, against the AdaIR all-in-one teacher.

Discipline: ONLY clean-eval numbers. Each row carries its protocol and status so
leaked/clean and finished/in-progress are never silently mixed.
"""
import json, glob, os
os.chdir("/home/minura/fyp-adair-distill")

T = {"dn": 31.2534, "dr": 38.6412, "dh": 30.0719, "mean": 33.3222}   # adair3d all-in-one, clean sets

rows = []   # (name, params, protocol, status, dn, dr, dh, mean)

def add(name, params, proto, status, dn=None, dr=None, dh=None, mean=None):
    rows.append([name, params, proto, status, dn, dr, dh, mean])

# --- 1. converged all-in-one arms, proper clean re-score -------------------
try:
    d = json.load(open("reports/clean_eval_rescore.json"))
    for arm, v in d.items():
        if not isinstance(v, dict) or "clean" not in v:
            continue
        c = v["clean"]
        _nm = arm
        if arm == "B0V3":
            # runs/b0v3/.../B0V3_seed1_20260830_180851 -- dehaze 29.167, +0.86 dB
            # above seeds 0 and 2. Withdrawn as a comparator by commit 91bfe35
            # (2026-09-05). Kept visible so the row is not silently re-adopted.
            _nm = arm + "  [seed1 - WITHDRAWN outlier, not a control]"
        add(_nm, "7.45M", "clean re-score", "final @%s" % v.get("iteration", "90k"),
            c.get("psnr_denoise"), c.get("psnr_derain"), c.get("psnr_dehaze"), c.get("psnr"))
except Exception as e:
    print("  (clean_eval_rescore unavailable:", e, ")")

# --- 2. capacity sweep on the held-out TEST sets ---------------------------
try:
    d = json.load(open("reports/s11_test_eval.json"))
    for arm, v in d.items():
        if not isinstance(v, dict):
            continue
        dn, dr, dh = v.get("denoise"), v.get("derain"), v.get("dehaze")
        m = None
        if None not in (dn, dr, dh):
            m = (dn + dr + dh) / 3.0
        params = arm.split()[-1] if arm.split()[-1].endswith("M") else "?"
        add("S11 " + arm + " GT-only", params, "test-set eval",
            "final @%s" % v.get("iteration", "?"),
            dn, dr, dh, m)
except Exception as e:
    print("  (s11_test_eval unavailable:", e, ")")

# --- 2b. clean re-scores from arm_rescores.json ----------------------------
# This is the file commit 91bfe35 wrote its withdrawal evidence into. Without
# it the table cannot see the completed 90k S11-W24 GT-only arm or the fresh
# B0V3 seed0/seed2 re-scores, i.e. exactly the rows that retract the capacity
# claim the table prints.
_PARAM_CACHE = {}


def _params_for(name):
    """Parameter count of the arm's model, built from its registered config. The old name-based guess (below)
    returned 7.45M for every arm without 'w24' in its name, e.g. S47-WAVSUB and S31-PAFB (16.6M+)."""
    arm = name.split(" ")[0]
    if arm not in _PARAM_CACHE:
        try:
            from src.train.train import ARMS, build_config, build_model
            if arm in ARMS:
                m = build_model(build_config(arm, 10, 2, 1e-3))
                _PARAM_CACHE[arm] = "%.2fM" % (sum(p.numel() for p in m.parameters()) / 1e6)
        except Exception:
            pass
    if arm in _PARAM_CACHE:
        return _PARAM_CACHE[arm]
    n = name.lower()
    if "w32" in n:
        return "29.46M"
    if "w24" in n:
        return "16.63M"
    if "w16-deep" in n or "w16_deep" in n:
        return "14.47M"
    if "dfmg" in n or "sbg" in n:
        return "7.47M"
    return "7.45M"

try:
    d = json.load(open("reports/arm_rescores.json"))
    for arm, v in d.items():
        if not isinstance(v, dict) or "clean" not in v:
            continue
        c = v["clean"]
        dn = c.get("psnr_denoise", c.get("psnr_denoise_s25"))
        dr = c.get("psnr_derain")
        dh = c.get("psnr_dehaze")
        m = None
        if None not in (dn, dr, dh):
            m = (dn + dr + dh) / 3.0
        add(arm, _params_for(arm), "clean re-score",
            "final @%s" % v.get("iteration", "?"), dn, dr, dh, m)
except Exception as e:
    print("  (arm_rescores unavailable:", e, ")")

# --- 3. single-task derain arms (derain only) ------------------------------
def peak_from_history(pat, key="psnr_derain"):
    fs = sorted(glob.glob(pat), key=os.path.getmtime)
    if not fs:
        return None, None, None
    h = sorted(json.load(open(fs[-1])), key=lambda e: e["iteration"])
    best = max(h, key=lambda e: e.get(key, 0) or 0)
    return best.get(key), best["iteration"], h[-1]["iteration"]

for run, label in (("derain_only", "DERAIN-ONLY (GT-only, single-task)"),
                   ("derain_only_kd", "DERAIN-ONLY-KD (+KD, single-task)"),
                   ("derain_only_s1", "DERAIN-ONLY seed1"),
                   ("derain_w50", "DERAIN-W50 (50% derain share)")):
    v, it, last = peak_from_history("runs/%s/*/*/history.json" % run)
    if v is not None:
        add(label, "7.45M", "in-training (clean)", "final @%s (peak @%s)" % (f"{last//1000}k", f"{it//1000}k"),
            None, v, None, None)

# --- 4. the live arms ------------------------------------------------------
for run, label in (("b0v3_dfmg", "B0V3-DFMG  (freq block)"),
                   ("b0v3_s2", "B0V3 seed2 (control)"),
                   ("b0v3_s0_clean", "B0V3 seed0 (paired control)")):
    fs = sorted(glob.glob("runs/%s/*/*/history.json" % run), key=os.path.getmtime)
    if not fs:
        continue
    h = sorted(json.load(open(fs[-1])), key=lambda e: e["iteration"])
    e = h[-1]
    par = "7.47M" if "dfmg" in run else "7.45M"
    add(label, par, "in-training (clean)", "RUNNING @%dk/90k" % (e["iteration"] // 1000),
        e.get("psnr_denoise"), e.get("psnr_derain"), e.get("psnr_dehaze"), e.get("psnr"))

# --- 5. S11-W24-KD, the flagship arm: all three seeds, finished at 90k -----
import statistics as _st
_kd = []
for _run, _seed in (("s11_w24_kd", 0), ("s11_w24_kd_s1", 1), ("s11_w24_kd_s2", 2)):
    _fs = sorted(glob.glob("runs/%s/*/*/history.json" % _run), key=os.path.getmtime)
    if not _fs:
        continue
    _h = [e for e in json.load(open(_fs[-1])) if e.get("psnr_dehaze") is not None]
    if not _h:
        continue
    _e = sorted(_h, key=lambda x: x["iteration"])[-1]
    _kd.append((_e.get("psnr_denoise"), _e.get("psnr_derain"), _e.get("psnr_dehaze")))
    add("S11-W24-KD seed%d" % _seed, "16.63M", "in-training (clean)",
        "final @%dk" % (_e["iteration"] // 1000),
        _e.get("psnr_denoise"), _e.get("psnr_derain"), _e.get("psnr_dehaze"),
        sum(_e[k] for k in ("psnr_denoise", "psnr_derain", "psnr_dehaze")) / 3.0)
if len(_kd) >= 2:
    _m = [_st.mean([r[i] for r in _kd]) for i in range(3)]
    add("S11-W24-KD MEAN of %d seeds" % len(_kd), "16.63M", "in-training (clean)",
        "final @90k", _m[0], _m[1], _m[2], sum(_m) / 3.0)

# --- 6. every other run, discovered automatically (added 2026-09-29) ----------
# Local (devon) runs, Nuwan's S36 checkout, and the qbits run directories: one row per
# arm/seed not already listed above, from its LAST in-training evaluation. When an arm
# exists on both hosts (S43 moved devon -> qbits) the most recently written copy wins.
# Runs started before 2026-08-31 validated on the LEAKED demo derain/dehaze sets
# (reports/two_paper_plan.md "eval-leak signature") -> listed separately, never ranked.
import re as _re, subprocess as _sp
_have = {r[0] for r in rows}
_have_base = {n.split(" ")[0].split("(")[0] for n in _have}
CLEAN_FROM = "20260831"
def _arm_name(d):
    b = os.path.basename(d); base, _, rest = b.partition("_seed")
    sd = rest.split("_")[0] if rest else "0"
    return base if sd in ("", "0") else f"{base} seed{sd}"
def _listed(n):
    return n in _have if " seed" in n else n in _have_base
_cand = {}   # name -> (mtime, host, run_dir_basename, history, alive)
def _offer(n, mt, host, d, h, alive):
    if "smoke" in d or _listed(n):
        return
    if n not in _cand or _cand[n][0] < mt:
        _cand[n] = (mt, host, os.path.basename(d), h, alive)
_local_alive = _sp.run("ps -eo cmd", shell=True, capture_output=True, text=True).stdout
for _f in glob.glob("runs/*/*/*/history.json") + glob.glob("/home/minura/FYP/Workspace/Nuwan/s36-energy/runs/*/*/*/history.json"):
    _d = os.path.dirname(_f); _n = _arm_name(_d)
    try:
        _offer(_n, os.path.getmtime(_f), "devon", _d, json.load(open(_f)), f"--arm {_n.split(' ')[0]}" in _local_alive)
    except Exception:
        pass
_remote = """
import json,glob,os,subprocess
alive=subprocess.run('ps -eo cmd',shell=True,capture_output=True,text=True).stdout
out=[]
for f in glob.glob('/var/tmp/minura/*/runs/*/*/*/history.json')+glob.glob('/home/minura/fyp-adair-distill/runs/*/*/*/history.json'):
    d=os.path.dirname(f); base=os.path.basename(d).partition('_seed')[0]
    try: out.append([d,os.path.getmtime(f),json.load(open(f)),('--arm '+base) in alive])
    except Exception: pass
print(json.dumps(out))
"""
try:
    import base64 as _b64
    _cmd = 'python3 -c "import base64;exec(base64.b64decode(\'%s\'))"' % _b64.b64encode(_remote.encode()).decode()
    _o = _sp.run(["ssh", "-i", os.path.expanduser("~/.ssh/devon2qbits"), "-o", "ConnectTimeout=10",
                  "minura@192.248.10.67", _cmd], capture_output=True, text=True, timeout=90, stdin=_sp.DEVNULL).stdout
    for _d, _mt, _h, _al in json.loads(_o.strip().splitlines()[-1]):
        _offer(_arm_name(_d), _mt, "qbits", _d, _h, _al)
except Exception as _e:
    print("(qbits runs unavailable:", _e, ")")
leaked = []
for _n, (_mt, _host, _rd, _h, _alive) in _cand.items():
    _h = sorted([e for e in _h if e.get("psnr_dehaze") is not None], key=lambda e: e["iteration"])
    if not _h:
        continue
    e = _h[-1]; it = e["iteration"]
    st = ("final @%dk" % (it // 1000)) if it >= 89000 or ("CONT" in _n and it >= 29000) \
        else ("RUNNING @%dk" % (it // 1000) if _alive else "stopped @%dk" % (it // 1000))
    vals = (e.get("psnr_denoise"), e.get("psnr_derain"), e.get("psnr_dehaze"))
    _dt = _re.search(r"_(\d{8})_\d{6}$", _rd)
    if _dt and _dt.group(1) < CLEAN_FROM:
        leaked.append((_n, _host, st, vals)); continue
    add(_n, "  --  ", "in-training (clean) [%s]" % _host, st, *vals, sum(vals) / 3.0)

# --- print -----------------------------------------------------------------
def f(x):
    return "  --  " if x is None else "%6.3f" % x
def g(x, t):
    return "      " if x is None else "%+6.3f" % (x - t)

W = 42
print("\n" + "=" * 118)
print("ALL MODELS vs AdaIR all-in-one teacher (adair3d)  --  CLEAN eval sets only")
print("=" * 118)
print(f"{'model':<{W}}{'params':>7}  {'denoise':>7}{'derain':>8}{'dehaze':>8}{'mean':>8}   {'protocol / status'}")
print("-" * 118)
print(f"{'>> AdaIR TEACHER (adair3d, 28.78M)':<{W}}{'28.78M':>7}  "
      f"{T['dn']:>7.3f}{T['dr']:>8.3f}{T['dh']:>8.3f}{T['mean']:>8.3f}   reference")
print("-" * 118)
rows.sort(key=lambda r: (r[7] is None, -(r[7] or 0)))
for name, par, proto, status, dn, dr, dh, m in rows:
    print(f"{name:<{W}}{par:>7}  {f(dn):>7}{f(dr):>8}{f(dh):>8}{f(m):>8}   {proto} | {status}")

print("\n" + "=" * 118)
print("GAP TO TEACHER (model - teacher; negative = below teacher)")
print("=" * 118)
print(f"{'model':<{W}}{'denoise':>9}{'derain':>9}{'dehaze':>9}{'mean':>9}")
print("-" * 118)
for name, par, proto, status, dn, dr, dh, m in rows:
    print(f"{name:<{W}}{g(dn,T['dn']):>9}{g(dr,T['dr']):>9}{g(dh,T['dh']):>9}{g(m,T['mean']):>9}")


# ---------------------------------------------------------------------------
# Dehaze under SSIM as well as PSNR.
#
# reports/dehaze_instability.md establishes that dehaze PSNR mostly measures a
# global brightness constant: one scalar per image is worth +2.290 dB on dehaze
# against +0.052 on derain and +0.002 on denoise, and 78.3% of the dehaze
# residual's energy is in 64px block means. Cross-seed, that veil carries 82%
# of the dehaze variance and 0% of derain's. SSIM is blind to it and is 1.3x
# more discriminative (effect/SD 4.41 vs 3.36).
#
# READ THE TWO TOGETHER: a dehaze gain that shows in PSNR but NOT in SSIM is a
# brightness-calibration gain, not a dehazing gain.
# ---------------------------------------------------------------------------
_ssim = {}
for _f in ("reports/arm_rescores.json", "reports/clean_eval_rescore.json"):
    try:
        for _k, _v in json.load(open(_f)).items():
            if not isinstance(_v, dict):
                continue
            _c = _v.get("clean", _v)
            if not isinstance(_c, dict):
                continue
            _sd, _sr = _c.get("ssim_dehaze"), _c.get("ssim_derain")
            _pd = _c.get("psnr_dehaze")
            if _sd is not None and _k not in _ssim:
                _ssim[_k] = (_pd, _sd, _c.get("psnr_derain"), _sr)
    except Exception:
        pass

if _ssim:
    print("\n" + "=" * 118)
    print("DEHAZE READ TWO WAYS  --  PSNR is ~78% a smooth veil; SSIM is blind to it")
    print("=" * 118)
    print(f"{'model':<{W}}{'dehaze PSNR':>13}{'dehaze SSIM':>13}"
          f"{'derain PSNR':>13}{'derain SSIM':>13}")
    print("-" * 118)
    print(f"{'>> AdaIR TEACHER (adair3d)':<{W}}{T['dh']:>13.3f}"
          f"{'0.9785':>13}{T['dr']:>13.3f}{'--':>13}")
    print("-" * 118)
    for _k in sorted(_ssim, key=lambda k: -(_ssim[k][1] or 0)):
        _pd, _sd, _pr, _sr = _ssim[_k]
        print(f"{_k:<{W}}"
              f"{('  --  ' if _pd is None else '%13.3f' % _pd):>13}"
              f"{('  --  ' if _sd is None else '%13.4f' % _sd):>13}"
              f"{('  --  ' if _pr is None else '%13.3f' % _pr):>13}"
              f"{('  --  ' if _sr is None else '%13.4f' % _sr):>13}")
    print("-" * 118)
    print("Seeds needed to resolve an effect at 80% power, a=0.05 two-sided,")
    print("from the pooled cross-seed SDs of our only two 3-seed arms")
    print("(dehaze 0.4163, derain 0.1896, denoise 0.0263 dB):")
    print("      effect     dehaze   derain   denoise")
    print("      0.30 dB        30        7         1")
    print("      0.50 dB        11        3         1")
    print("      1.00 dB         3        1         1")
    print("A single-seed dehaze delta below ~1 dB is NOT a result. Say so.")


if leaked:
    print()
    print("=" * 118)
    print("NOT RANKED -- runs started before 2026-08-31 validated on the LEAKED demo derain/dehaze sets")
    print("=" * 118)
    for n, host, st, (dn, dr, dh) in sorted(leaked):
        f = lambda v: "     -- " if v is None else f"{v:8.3f}"
        print(f"{n:42s} {f(dn)} {f(dr)} {f(dh)}   [{host}] {st}")
