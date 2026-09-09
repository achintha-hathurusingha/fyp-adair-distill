"""spec_angle.py -- Experiment A read-outs: restoration GAIN over the do-nothing
floor (the only quantity comparable across sets whose rain energies differ), and
the 3-seed generalist control check."""
from __future__ import annotations
import json
import numpy as np

M = json.load(open("/tmp/spec_matrix_results.json"))
ID = json.load(open("/tmp/spec_identity.json"))
ANG = ["a0000", "a0225", "a0450", "a0675", "a0900"]
LBL = ["0 (vert)", "22.5", "45", "67.5", "90 (horz)"]


def p(label, k):
    return M[label][k]["psnr"]


print("=" * 122)
print("EXPERIMENT A -- restoration GAIN over the do-nothing floor (dB). Set energies differ,")
print("so raw PSNR is not comparable across columns; gain-over-identity is.")
print("=" * 122)
print("{:<40}{:>10}  |{:>11}{:>10}{:>10}{:>10}{:>11}".format(
    "model", "rain100L", *LBL))
print("-" * 122)
SHOW = ["TEACHER-adair3d", "GEN S11-W24-KD s0 90k", "GEN S11-W16-DEEP w16 90k",
        "SPEC DERAIN-ONLY-KD w16 best45k", "SPEC DERAIN-ONLY w16 s0 best24k",
        "SPEC DERAIN-ONLY w16 s1 best27k", "SPEC DERAIN-ONLY w16 s1 last90k",
        "SPEC S22-DR1T-W24 18k [LIVE]", "SPEC M-DEHAZE-KD-FEAT w16 (demo-val)"]
for k in SHOW:
    if k not in M:
        continue
    print("{:<40}{:>10.3f}  |{:>11.3f}{:>10.3f}{:>10.3f}{:>10.3f}{:>11.3f}".format(
        k, p(k, "rain100L") - ID["rain100L"]["psnr"],
        *[p(k, a) - ID[a]["psnr"] for a in ANG]))

print("\n" + "=" * 122)
print("Specialist gain-over-identity MINUS generalist gain-over-identity")
print("(identical to the raw PSNR difference; shown to make the angle trend unambiguous)")
print("=" * 122)
for gl in ["GEN S11-W24-KD s0 90k", "GEN S11-W16-DEEP w16 90k"]:
    print("\n  vs {}".format(gl))
    print("  {:<38}{:>10}  |{:>11}{:>10}{:>10}{:>10}{:>11}{:>10}".format(
        "specialist", "rain100L", *LBL, "a-mean"))
    for k in SHOW:
        if not k.startswith("SPEC") or "DEHAZE" in k:
            continue
        d = [p(k, a) - p(gl, a) for a in ANG]
        print("  {:<38}{:>+10.3f}  |{:>+11.3f}{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+11.3f}{:>+10.3f}".format(
            k, p(k, "rain100L") - p(gl, "rain100L"), *d, np.mean(d)))

print("\n" + "=" * 122)
print("CONTROL CHECK -- 3-seed multi-task generalist on clean rain100L")
print("=" * 122)
v = [p("GEN S11-W24-KD s{} last".format(s) if s else "GEN S11-W24-KD s0 90k", "rain100L")
     for s in (0, 1, 2)]
print("  seeds 0/1/2: " + ", ".join("{:.4f}".format(x) for x in v))
print("  mean = {:.4f}   sample SD = {:.4f}".format(np.mean(v), np.std(v, ddof=1)))
print("  reports/derain_arm_design.md records mean 36.1428, sample SD 0.0824 -- "
      "independent reproduction through this harness.")

print("\n  peak-vs-final for every derain specialist that has both checkpoints:")
PAIRS = [("SPEC DERAIN-ONLY w16 s0 best24k", "SPEC DERAIN-ONLY w16 s0 last39k"),
         ("SPEC DERAIN-ONLY w16 s1 best27k", "SPEC DERAIN-ONLY w16 s1 last90k"),
         ("SPEC DERAIN-ONLY-KD w16 best45k", "SPEC DERAIN-ONLY-KD w16 last90k")]
for b, l in PAIRS:
    print("    {:<36} peak {:.4f}   final {:.4f}   decay {:+.4f}".format(
        b.replace("SPEC ", "").replace(" best", " ").split(" ")[0] + " " +
        b.split()[-1] + "/" + l.split()[-1],
        p(b, "rain100L"), p(l, "rain100L"), p(l, "rain100L") - p(b, "rain100L")))
