"""Paired same-seed re-analysis of the frequency block.

Same-seed training is bitwise reproducible (verified: two B0V3 seed-0 runs agree to
0.000000 dB at 23 iterations). So treatment-vs-control at the SAME seed is a paired
comparison: run-to-run noise is exactly zero, and the only residual is the wobble of the
eval metric across nearby checkpoints. The +/-1.301 dB dehaze band is a CROSS-seed
quantity and is the wrong yardstick for a paired design -- using it discards real effects.

Caveat kept explicit: consecutive checkpoints are autocorrelated, so the naive SE below is
optimistic. A block-of-4 estimate is reported alongside as a conservative bound.
"""
import glob, json, os, re, statistics as st
os.chdir("/home/minura/fyp-adair-distill")

KEYS = {"denoise": "psnr_denoise", "derain": "psnr_derain", "dehaze": "psnr_dehaze"}
CLEAN = {"denoise": "bsd68", "derain": "rain100L", "dehaze": "sots_clean"}


def load(pat):
    for h in glob.glob(pat):
        d = os.path.dirname(h)
        cfg = open(os.path.join(d, "config.yaml")).read()
        vt = cfg.split("val_tasks:")[-1].split("test_sets")[0]
        roots = dict(re.findall(r"^\s+(\w+):\s*(\S+)", vt, re.M))
        ser = {}
        for e in json.load(open(h)):
            if e.get("iteration"):
                ser[e["iteration"]] = {t: e.get(k) for t, k in KEYS.items()}
        yield d, roots, ser


ctrl = [r for r in load("runs/b0v3_s0_clean/*/*/history.json")][0]
print("control  : %s" % ctrl[0].split("/", 1)[1])
for tdir, troots, tser in load("runs/b0v3_dfmg/*/*/history.json"):
    print("treatment: %s\n" % tdir.split("/", 1)[1])
    for t in KEYS:
        if CLEAN[t] not in troots.get(t, "") or CLEAN[t] not in ctrl[1].get(t, ""):
            print("  %-8s not clean on both sides -- skipped" % t); continue
        sh = sorted(set(tser) & set(ctrl[2]))
        late = [i for i in sh if i >= max(sh) * 0.6]
        d = [tser[i][t] - ctrl[2][i][t] for i in late
             if tser[i].get(t) is not None and ctrl[2][i].get(t) is not None]
        if len(d) < 4:
            continue
        m = st.mean(d)
        sd = st.stdev(d)
        se = sd / len(d) ** .5
        blocks = [st.mean(d[i:i + 4]) for i in range(0, len(d) - 3, 4)]
        se_b = st.stdev(blocks) / len(blocks) ** .5 if len(blocks) > 2 else float("nan")
        print("  %-8s paired delta %+.4f dB over %d matched evals (it %d..%d)"
              % (t, m, len(d), late[0], late[-1]))
        print("           per-eval SD %.4f | naive SE %.4f (t=%.1f) | block-of-4 SE %.4f (t=%.1f)"
              % (sd, se, m / se if se else 0, se_b, (m / se_b) if se_b == se_b and se_b else 0))
        print("           sign consistency: %d/%d evals same sign as the mean"
              % (sum(1 for x in d if x * m > 0), len(d)))
        print("           cross-seed band that was previously applied: +/-%s"
              % {"denoise": "0.041", "derain": "0.378", "dehaze": "1.301"}[t])
