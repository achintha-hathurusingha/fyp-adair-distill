"""Do same-seed runs actually diverge?

CLAUDE.md's trap #2 says they do, and the +/-1.301 dB dehaze band follows from that. Two
B0V3 runs at seed 0 exist on disk, both evaluating denoise on clean bsd68, so the claim is
directly checkable rather than assumed.
"""
import glob, json, os, re
os.chdir("/home/minura/fyp-adair-distill")

runs = {}
for h in glob.glob("runs/*/*/*/history.json"):
    d = os.path.dirname(h)
    try:
        cfg = open(os.path.join(d, "config.yaml")).read()
    except Exception:
        continue
    if not re.search(r"^arm:\s*B0V3\s*$", cfg, re.M):
        continue
    seed = re.search(r"_seed(\d+)", d)
    ser = {}
    for e in json.load(open(h)):
        if e.get("iteration") and e.get("psnr_denoise") is not None:
            ser[e["iteration"]] = e["psnr_denoise"]
    runs[d] = (seed.group(1) if seed else "?", ser)

by_seed = {}
for d, (s, ser) in runs.items():
    by_seed.setdefault(s, []).append((d, ser))

for s, lst in sorted(by_seed.items()):
    print("seed %s: %d run(s)" % (s, len(lst)))
    for d, _ in lst:
        print("    %s" % d.split("/", 1)[1])
    if len(lst) < 2:
        continue
    (d1, a), (d2, b) = lst[0], lst[1]
    sh = sorted(set(a) & set(b))
    if not sh:
        print("    no shared iterations"); continue
    diffs = [abs(a[i] - b[i]) for i in sh]
    print("    %d shared iters, max|diff| = %.6f dB, mean = %.6f"
          % (len(sh), max(diffs), sum(diffs) / len(diffs)))
    print("    -> %s" % ("IDENTICAL: same seed is reproducible"
                         if max(diffs) < 1e-6 else
                         "DIVERGES: same seed, different result"))
    for i in sh[:4] + sh[-3:]:
        print("       it %-7d %.4f vs %.4f   d=%+.4f" % (i, a[i], b[i], a[i] - b[i]))

# cross-seed spread for contrast
print()
finals = {s: max(ser.items())[1] for s, lst in by_seed.items() for _, ser in [lst[0]] if ser}
print("final denoise by seed: %s" % ", ".join("s%s=%.4f" % kv for kv in sorted(finals.items())))
if len(finals) > 1:
    v = list(finals.values())
    print("cross-seed spread: %.4f dB" % (max(v) - min(v)))
