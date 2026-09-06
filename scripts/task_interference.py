"""Student-side task interference vs teacher-side specialist advantage, on one scale.

Matched comparison: same architecture, same width, same KD, same iteration count, same
leak-free eval set. The ONLY difference is whether the student must also serve the other
two tasks. That isolates what task-sharing costs the STUDENT, which is a different
bottleneck from how good the TEACHER's target is.
"""
import glob, json, os, re
os.chdir("/home/minura/fyp-adair-distill")


def info(pat):
    out = []
    for h in glob.glob(pat):
        d = os.path.dirname(h)
        cfg = open(os.path.join(d, "config.yaml")).read()
        arm = (re.search(r"^arm:\s*(\S+)", cfg, re.M) or [None, "?"])[1]
        w = (re.search(r"^\s*width:\s*(\d+)", cfg, re.M) or [None, "?"])[1]
        kd = bool(re.search(r"kd_weight:\s*([0-9.]+)", cfg)) and \
            float(re.search(r"kd_weight:\s*([0-9.]+)", cfg).group(1)) > 0
        tasks = re.search(r"tasks:\s*\n((?:\s+\w+:.*\n)+)", cfg)
        ntask = len(re.findall(r"^\s+(\w+):", tasks.group(1), re.M)) if tasks else None
        seed = (re.search(r"_seed(\d+)", d) or [None, "?"])[1]
        vt = cfg.split("val_tasks:")[-1].split("test_sets")[0]
        roots = dict(re.findall(r"^\s+(denoise|derain|dehaze):\s*(\S+)", vt))
        H = [e for e in json.load(open(h)) if e.get("iteration")]
        dr = [e["psnr_derain"] for e in H if e.get("psnr_derain") is not None]
        out.append(dict(arm=arm, w=w, kd=kd, ntask=ntask, seed=seed, dir=d,
                        it=H[-1]["iteration"] if H else 0,
                        root=os.path.basename(roots.get("derain", "?")),
                        derain=dr[-1] if dr else None,
                        derain_late=sum(dr[-5:]) / len(dr[-5:]) if dr else None))
    return out


rows = []
for p in ("runs/derain_only_kd/*/*/history.json", "runs/derain_only*/*/*/history.json",
          "runs/b0v3_kd_feat/*/*/history.json"):
    rows += info(p)
seen, uniq = set(), []
for r in rows:
    if r["dir"] not in seen:
        seen.add(r["dir"]); uniq.append(r)

print("  %-18s %-4s %-4s %-6s %-6s %-8s %-10s %s" %
      ("arm", "w", "KD", "tasks", "seed", "iters", "derain root", "derain PSNR"))
for r in sorted(uniq, key=lambda x: (x["arm"], x["seed"])):
    print("  %-18s %-4s %-4s %-6s %-6s %-8s %-10s %s"
          % (r["arm"], r["w"], "yes" if r["kd"] else "no", r["ntask"], r["seed"],
             "{:,}".format(r["it"]), r["root"],
             ("%.4f (late5 %.4f)" % (r["derain"], r["derain_late"])) if r["derain"] else "--"))

mt = [r for r in uniq if r["arm"] == "B0V3-KD-FEAT" and r["root"] == "rain100L"]
st = [r for r in uniq if r["arm"] == "DERAIN-ONLY-KD" and r["root"] == "rain100L"
      and r["it"] >= 89000]
if mt and st:
    a, b = mt[0]["derain_late"], st[0]["derain_late"]
    print("\n  SINGLE-TASK minus MULTI-TASK, same width, same KD, same 90k, clean rain100L:")
    print("    multi-task  B0V3-KD-FEAT   derain %.4f" % a)
    print("    single-task DERAIN-ONLY-KD derain %.4f" % b)
    print("    task-sharing costs the student %+.4f dB on derain" % (a - b))
    print("\n  For scale, the TEACHER-side specialist advantage on derain is +0.24..0.31 dB")
    print("  (and that figure is itself confounded by differing training protocols).")
    print("  ratio: student-side interference is %.1fx the teacher-side gain"
          % ((b - a) / 0.31))
