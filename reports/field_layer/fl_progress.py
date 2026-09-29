"""FL-V1 checkpoint tracker: pulls FL-V1's history from qbits, compares with S11-W24-KD s0 and S47 at matched
iterations, flags anomalies, and appends a row per new checkpoint to reports/field_layer/fl_v1_progress.md."""
import glob, json, os, subprocess, sys
REPO = "/home/minura/fyp-adair-distill"; os.chdir(REPO)
ARM = sys.argv[1] if len(sys.argv) > 1 else "FL-V1"
RDIR = {"FL-V1": "/var/tmp/minura/fyp-fl", "S11-FL": "/var/tmp/minura/fyp-flb", "FL-V2": None}[ARM]
raw = open(sorted(glob.glob(f"runs/1p5b/{ARM}/*/history.json"))[-1]).read() if RDIR is None and glob.glob(f"runs/1p5b/{ARM}/*/history.json") else ("[]" if RDIR is None else None)
if raw is None:
  raw = subprocess.run(["ssh", "-i", os.path.expanduser("~/.ssh/devon2qbits"), "-o", "ConnectTimeout=10",
                      "minura@192.248.10.67",
                      f"f=$(ls {RDIR}/runs/qbits/{ARM}/*/history.json 2>/dev/null | head -1); [ -n \"$f\" ] && cat \"$f\" || echo []"],
                     capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
fl = {r["iteration"]: r for r in json.loads(raw or "[]")}
if not fl:
    print(ARM, "no checkpoint yet"); sys.exit(0)
L = lambda p: {r["iteration"]: r for r in json.load(open(sorted(glob.glob(p))[-1]))}
s11, s47 = L("runs/s11_w24_kd/*/*/history.json"), L("runs/1p5b/S47-WAVSUB/S47-WAVSUB_seed0_*/history.json")
T = [("psnr_denoise", "dn"), ("psnr_derain", "dr"), ("psnr_dehaze", "dh")]
out = f"reports/field_layer/{ARM.lower().replace('-', '_')}_progress.md"
seen = set()
if os.path.exists(out):
    seen = {int(l.split("|")[1]) for l in open(out) if l.startswith("|") and l.split("|")[1].strip().isdigit()}
else:
    open(out, "w").write(f"# {ARM} progress (val PSNR; deltas vs S11-W24-KD s0 and S47 seed 0 at the same iteration)\n\n"
                         "| it | FL dn / dr / dh | − S11 (dn / dr / dh) | − S47 (dn / dr / dh) | clamp eng | premax | clip | flags |\n"
                         "|---|---|---|---|---|---|---|---|\n")
rows = []
for k in sorted(fl):
    if k in seen or k not in s11:
        continue
    r = fl[k]
    d11 = [r[t] - s11[k][t] for t, _ in T]
    d47 = [r[t] - s47[k][t] for t, _ in T] if k in s47 else [float("nan")] * 3
    flags = []
    if r.get("clamp_engage_rate", 0) > 0.15: flags.append("clamp>15%")
    if r.get("nonfinite_skips", 0): flags.append(f"skips={r['nonfinite_skips']}")
    if r.get("max_grad_norm", 0) > 50: flags.append("grad-spike")
    if all(x < -0.5 for x in d11[:2]): flags.append("layer-path behind")
    row = (f"| {k} | {r['psnr_denoise']:.2f} / {r['psnr_derain']:.2f} / {r['psnr_dehaze']:.2f} | "
           + " / ".join(f"{x:+.2f}" for x in d11) + " | " + " / ".join(f"{x:+.2f}" for x in d47) +
           f" | {100 * r.get('clamp_engage_rate', 0):.1f}% | {r.get('clamp_max_preclamp', 0):.3g} | "
           f"{100 * r.get('clip_rate', 0):.1f}% | {', '.join(flags) or 'ok'} |")
    rows.append(row)
open(out, "a").write("".join(x + "\n" for x in rows))
print("\n".join(rows) if rows else "no new checkpoint")
print("latest it:", max(fl))
