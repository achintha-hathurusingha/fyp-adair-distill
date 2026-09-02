import json, glob, os
import numpy as np

def load(r):
    f = sorted(glob.glob(f"runs/{r}/*/*/history.json"), key=os.path.getmtime)[-1]
    return sorted(json.load(open(f)), key=lambda e: e["iteration"])

print("=" * 76)
print("DERAIN-W50  (3-task, derain 50%, GT-only)  -- read per PREREG")
print("=" * 76)
w = load("derain_w50")
pk = max(w, key=lambda e: e["psnr_derain"])
print(f"  final  it {w[-1]['iteration']:,}  derain {w[-1]['psnr_derain']:.3f}"
      f"  denoise {w[-1]['psnr_denoise']:.3f}  dehaze {w[-1]['psnr_dehaze']:.3f}")
print(f"  peak   it {pk['iteration']:,}  derain {pk['psnr_derain']:.3f}")
print()
print("  PRIMARY (amendment 1): FIXED-ITERATION vs b0v3 GT-only, epoch-matched")
b = {"69k": (35.547, 46000), "90k": (35.547, 60000)}
d = {e["iteration"]: e for e in w}
for lab, (ref, it) in (("b0v3 @69k clean 35.238", (35.238, 46000)),
                       ("b0v3 @90k clean 35.547", (35.547, 60000))):
    if it in d:
        v = d[it]["psnr_derain"]
        print(f"    arm @{it:,} derain {v:.3f}  vs {lab}  ->  {v-ref:+.3f} dB")
print()
print("  TWO-SIDED SUCCESS CONDITION")
print("    (a) derain gain >= +0.40    (b) denoise+dehaze mean degradation <= 0.15")
for it, ref_d in ((46000, 35.238), (60000, 35.547)):
    if it not in d: continue
    gain = d[it]["psnr_derain"] - ref_d
    # b0v3 clean denoise/dehaze at 90k
    deg = ((30.649 - d[it]["psnr_denoise"]) + (29.167 - d[it]["psnr_dehaze"])) / 2
    ok = "PASS" if (gain >= 0.40 and deg <= 0.15) else "FAIL"
    print(f"    @{it:,}  derain {gain:+.3f}   denoise+dehaze mean degradation "
          f"{deg:+.3f}   -> {ok}")

print()
print("=" * 76)
print("DERAIN-ONLY-W16 SEED PAIR  -- the reproducibility/seed floor")
print("=" * 76)
s0 = {e["iteration"]: e for e in load("derain_only")}
s1 = {e["iteration"]: e for e in load("derain_only_s1")}
common = sorted(set(s0) & set(s1))
print(f"  matched iterations: {len(common)}  ({common[0]:,} to {common[-1]:,})")
diffs = [abs(s0[i]["psnr_derain"] - s1[i]["psnr_derain"]) for i in common]
print(f"  {'it':>7}{'seed0':>10}{'seed1':>10}{'abs diff':>11}")
for i in common:
    print(f"  {i:>7}{s0[i]['psnr_derain']:>10.3f}{s1[i]['psnr_derain']:>10.3f}"
          f"{abs(s0[i]['psnr_derain']-s1[i]['psnr_derain']):>11.3f}")
E = float(np.mean(diffs))
print(f"\n  E|d| = {E:.4f}  -> one-run 95% band +/-{1.96*np.sqrt(2)*E/1.1284:.4f}")
print(f"  3-task derain floors for comparison: 3k-18k 0.192 | 21k-33k 0.160 | 51k-69k 0.108")
p0 = max(s0.values(), key=lambda e: e["psnr_derain"])
p1 = max(s1.values(), key=lambda e: e["psnr_derain"])
print(f"\n  PEAK-ITERATION TEST (pre-registered: >3000 means peak-reading is seed-dependent)")
print(f"    seed0 peak {p0['psnr_derain']:.3f} at it {p0['iteration']:,}")
print(f"    seed1 peak {p1['psnr_derain']:.3f} at it {p1['iteration']:,}")
gap = abs(p0["iteration"] - p1["iteration"])
print(f"    |difference| = {gap:,}  ->  "
      f"{'PEAK READING IS SEED-DEPENDENT' if gap > 3000 else 'peak reading stable'}")
