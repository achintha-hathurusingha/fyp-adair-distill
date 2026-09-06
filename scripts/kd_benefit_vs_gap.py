"""Does KD's benefit depend on how far ahead the teacher is?

Cho & Hariharan: distillation helps when the teacher-student gap is small and HURTS when
it is large. If that holds on our own arms, standard frozen-teacher KD is structurally
unable to close our derain gap, and an online/mutual scheme -- where the teacher moves
toward the student -- is the targeted fix rather than a general upgrade.

Every comparison is PAIRED at the same seed, which is valid because same-seed training here
is bitwise reproducible.
"""
import glob, json, os, re, statistics as st
os.chdir("/home/minura/fyp-adair-distill")
TEACHER = {"denoise": 31.2534, "derain": 38.6412, "dehaze": 30.0719}
KEYS = {"denoise": "psnr_denoise", "derain": "psnr_derain", "dehaze": "psnr_dehaze"}
CLEAN = {"denoise": "bsd68", "derain": "rain100L", "dehaze": "sots_clean"}


def get(run):
    for h in glob.glob("runs/%s/*/*/history.json" % run):
        d = os.path.dirname(h)
        cfg = open(os.path.join(d, "config.yaml")).read()
        vt = cfg.split("val_tasks:")[-1].split("test_sets")[0]
        roots = dict(re.findall(r"^\s+(\w+):\s*(\S+)", vt, re.M))
        ser = {e["iteration"]: e for e in json.load(open(h)) if e.get("iteration")}
        return roots, ser
    return None, None


PAIRS = [("B0V3 7.45M", "b0v3_s0_clean", "b0v3_kd_feat"),
         ("S11-W24 16.63M", "s11_w24_gt", "s11_w24_kd")]
print("  %-16s %-8s %10s %10s %10s" % ("pair", "task", "teach gap", "KD benefit", "n evals"))
rows = []
for label, gt_run, kd_run in PAIRS:
    gr, gs = get(gt_run)
    kr, ks = get(kd_run)
    if not gs or not ks:
        print("  %-16s missing (%s / %s)" % (label, gt_run, kd_run)); continue
    for t in ("denoise", "derain", "dehaze"):
        if CLEAN[t] not in gr.get(t, "") or CLEAN[t] not in kr.get(t, ""):
            print("  %-16s %-8s eval roots not clean on both sides" % (label, t)); continue
        sh = sorted(set(gs) & set(ks))
        late = [i for i in sh if i >= max(sh) * 0.7]
        d = [ks[i][KEYS[t]] - gs[i][KEYS[t]] for i in late
             if ks[i].get(KEYS[t]) is not None and gs[i].get(KEYS[t]) is not None]
        if len(d) < 3:
            continue
        gtv = [gs[i][KEYS[t]] for i in late if gs[i].get(KEYS[t]) is not None]
        gap = TEACHER[t] - st.mean(gtv)          # how far ahead the teacher is
        ben = st.mean(d)                          # what KD bought
        rows.append((gap, ben, label, t))
        print("  %-16s %-8s %+10.3f %+10.3f %10d" % (label, t, -gap, ben, len(d)))

if len(rows) >= 3:
    rows.sort()
    print()
    print("  ordered by teacher gap (small -> large):")
    for gap, ben, label, t in rows:
        print("    gap %5.3f dB -> KD %+6.3f dB   (%s, %s)" % (gap, ben, label, t))
    xs = [r[0] for r in rows]; ys = [r[1] for r in rows]
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** .5
    print("\n  correlation(teacher gap, KD benefit) = %+.3f over %d points"
          % (num / den if den else 0, len(rows)))
