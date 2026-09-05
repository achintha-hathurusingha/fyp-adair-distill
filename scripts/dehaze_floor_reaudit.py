"""Re-audit every dehaze claim against a properly estimated late-training floor.

WHY. Every claim in this project was judged against a dehaze floor of 0.203, measured in
the 51k-69k window. Two seeds of an identical configuration then differed by 0.561 dB at
90k -- 2.8x that. If the floor was wrong for late training, verdicts derived from it are
wrong too, and a reviewer will find that before we do.

METHOD. The control S11-W24-KD has two seeds with a long shared history, so instead of the
single 90k difference we have been quoting, estimate the noise from every shared checkpoint
in the late window. For two independent draws from N(0, sigma^2), |X1 - X2| is half-normal
with E|d| = 2 sigma / sqrt(pi) = 1.1284 sigma, so sigma_hat = mean|d| / 1.1284, and the
standard deviation of a DIFFERENCE between two single runs is sigma * sqrt(2).

CAVEAT, stated because it matters: checkpoints within one run pair are correlated, so these
are not n independent samples. The estimate is better than a single draw and still not a
proper multi-seed study.
"""
import glob
import json
import math
import os

os.chdir("/home/minura/fyp-adair-distill")

LATE = 60000          # "late training" window start
TASKS = ("denoise", "derain", "dehaze")


def hist(pat):
    fs = glob.glob(pat)
    if not fs:
        return {}
    h = json.load(open(sorted(fs, key=os.path.getmtime)[-1]))
    return {r["iteration"]: {t: r.get("psnr_" + t) for t in TASKS}
            for r in h if r.get("iteration") and r.get("psnr_dehaze")}


a = hist("runs/s11_w24_kd/*/*/history.json")
b = hist("runs/s11_w24_kd_s1/*/*/history.json")
shared = sorted(i for i in (set(a) & set(b)) if i >= LATE)

print("  ESTIMATING THE LATE-TRAINING FLOOR")
print("  control: S11-W24-KD seed0 vs seed1, %d shared checkpoints at >= %s iters"
      % (len(shared), "{:,}".format(LATE)))
print()
print("  %-9s %10s %10s %10s %12s" % ("task", "mean|d|", "sigma_hat", "SD of diff", "95% band"))
floors = {}
for t in TASKS:
    ds = [abs(a[i][t] - b[i][t]) for i in shared]
    mean_d = sum(ds) / len(ds)
    sigma = mean_d / 1.1284
    sd_diff = sigma * math.sqrt(2)
    band = 1.96 * sd_diff
    floors[t] = dict(mean_abs_d=mean_d, sigma=sigma, sd_diff=sd_diff, band95=band,
                     n=len(ds), single_draw_90k=abs(a[max(shared)][t] - b[max(shared)][t]))
    print("  %-9s %10.3f %10.3f %10.3f %12.3f" % (t, mean_d, sigma, sd_diff, band))

print()
print("  for reference, the single 90k draw we had been quoting: %s"
      % {t: round(floors[t]["single_draw_90k"], 3) for t in TASKS})
print()

# ---- every dehaze claim, re-judged ----------------------------------------------------
CLAIMS = [
    ("KD at width 16 (B0V3-KD-FEAT - B0V3 seed0)",            1.440),
    ("KD at width 24 (S11-W24-KD - S11-W24 GT)",              1.325),
    ("width GT-only (S11-W24 GT - B0V3 seed0)",               0.743),
    ("width at matched KD (S11-W24-KD - B0V3-KD-FEAT)",       0.628),
    ("architecture at fixed KD (B0V3 - B0V2, KD-FEAT)",       0.573),
    ("norm swap: affine_clamp over LayerNorm",                0.466),
    ("DFMG, mean of 3 replicates",                            0.333),
    ("S11-W24-KD vs teacher, seed 0",                         0.300),
    ("S11-W24-KD vs teacher, mean of 2 seeds",                0.020),
]
old = 0.203
new_band = floors["dehaze"]["band95"]
sd = floors["dehaze"]["sd_diff"]

print("  RE-AUDIT OF EVERY DEHAZE CLAIM")
print("  %-46s %8s %10s %11s %s" % ("claim", "delta", "vs 0.203", "vs SD %.3f" % sd, "verdict"))
print("  " + "-" * 104)
for name, d in CLAIMS:
    survives_old = abs(d) > old
    n_sd = abs(d) / sd
    if abs(d) > new_band:
        verdict = "SURVIVES (outside 95% band)"
    elif n_sd > 1.0:
        verdict = "WEAKENED (1-2 SD, suggestive only)"
    else:
        verdict = "DOES NOT SURVIVE"
    print("  %-46s %8.3f %10s %10.1fx  %s"
          % (name, d, "outside" if survives_old else "inside", n_sd, verdict))

print()
print("  95%% band on a two-run difference: +/-%.3f dB" % new_band)
print("  Claims needing a delta above that to be called significant at 95%%.")
json.dump(dict(floors=floors, late_window_start=LATE, band95_dehaze=new_band,
               claims={n: d for n, d in CLAIMS}),
          open("reports/dehaze_floor_reaudit.json", "w"), indent=2)
print("  wrote reports/dehaze_floor_reaudit.json")
