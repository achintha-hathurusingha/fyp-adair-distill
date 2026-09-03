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
        add(arm, "7.45M", "clean re-score", "final @%s" % v.get("iteration", "90k"),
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
        add("S1.1 " + arm, params, "test-set eval", "final @%s" % v.get("iteration", "?"),
            dn, dr, dh, m)
except Exception as e:
    print("  (s11_test_eval unavailable:", e, ")")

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
