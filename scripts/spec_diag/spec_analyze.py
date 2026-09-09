"""spec_analyze.py -- turn the measured matrix into the tables and the break-even
number for reports/specialist_economics.md. Reads only /tmp artefacts."""
from __future__ import annotations
import json
import numpy as np

M = json.load(open("/tmp/spec_matrix_results.json"))
ID = json.load(open("/tmp/spec_identity.json"))
CL = json.load(open("/tmp/spec_diag2.json"))

ANG = ["a0000", "a0225", "a0450", "a0675", "a0900"]
ANGDEG = {"a0000": 0.0, "a0225": 22.5, "a0450": 45.0, "a0675": 67.5, "a0900": 90.0}


def gp(label, key):
    r = M.get(label)
    if not r or r.get("_error"):
        return None
    if key == "denoise":
        return r.get("denoise")
    v = r.get(key)
    return v["psnr"] if v else None


order = [k for k in M if not M[k].get("_error")]
print("=" * 130)
print("TABLE 1 -- every model on every set (PSNR dB, EMA weights except where marked RAW)")
print("=" * 130)
hdr = "{:<40}{:>9}{:>9}{:>9}  |{:>9}{:>9}{:>9}{:>9}{:>9}".format(
    "model", "denoise", "rain100L", "sots", "a0(vert)", "a22.5", "a45", "a67.5", "a90(horz)")
print(hdr)
print("-" * 130)
print("{:<40}{:>9.4f}{:>9.4f}{:>9.4f}  |{:>9.4f}{:>9.4f}{:>9.4f}{:>9.4f}{:>9.4f}".format(
    "IDENTITY (do nothing)", ID["denoise"], ID["rain100L"]["psnr"], ID["sots_clean"]["psnr"],
    *[ID[a]["psnr"] for a in ANG]))
for k in order:
    vals = [gp(k, "denoise"), gp(k, "rain100L"), gp(k, "sots_clean")] + [gp(k, a) for a in ANG]
    if any(v is None for v in vals):
        print("{:<40} INCOMPLETE".format(k))
        continue
    it = M[k].get("_meta", {}).get("iteration")
    print("{:<40}{:>9.4f}{:>9.4f}{:>9.4f}  |{:>9.4f}{:>9.4f}{:>9.4f}{:>9.4f}{:>9.4f}".format(
        k, *vals))

# ---------------------------------------------------------------- Experiment A
GEN = "GEN S11-W24-KD s0 90k"
SPECS_D = [k for k in order if k.startswith("SPEC") and "DERAIN" in k.upper()]
print("\n" + "=" * 130)
print("EXPERIMENT A -- derain specialist ADVANTAGE over the generalist (dB), by rain streak angle")
print("  positive = specialist better. Generalist = " + GEN)
print("  NOTE rain100L and the a-sets are DIFFERENT rain processes; compare down a column, never across.")
print("=" * 130)
print("{:<40}{:>11}  |{:>10}{:>10}{:>10}{:>10}{:>10}{:>11}".format(
    "derain specialist", "rain100L", "a0(vert)", "a22.5", "a45", "a67.5", "a90(horz)", "a-mean"))
print("-" * 130)
gvals = {s: gp(GEN, s) for s in ["rain100L"] + ANG}
rowsA = {}
for k in SPECS_D:
    d = {s: (gp(k, s) - gvals[s]) if gp(k, s) is not None and gvals[s] is not None else None
         for s in ["rain100L"] + ANG}
    if any(v is None for v in d.values()):
        continue
    am = np.mean([d[a] for a in ANG])
    rowsA[k] = dict(d, a_mean=am)
    print("{:<40}{:>+11.3f}  |{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+11.3f}".format(
        k, d["rain100L"], *[d[a] for a in ANG], am))

print("\n  Teacher advantage over the same generalist, for scale:")
tv = {s: gp("TEACHER-adair3d", s) for s in ["rain100L"] + ANG}
print("{:<40}{:>+11.3f}  |{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+10.3f}{:>+11.3f}".format(
    "TEACHER-adair3d", tv["rain100L"] - gvals["rain100L"],
    *[tv[a] - gvals[a] for a in ANG],
    np.mean([tv[a] - gvals[a] for a in ANG])))

# ---------------------------------------------------------------- Experiment B
print("\n" + "=" * 130)
print("EXPERIMENT B -- the misrouting matrix (PSNR dB) and the cost RELATIVE TO THE GENERALIST")
print("=" * 130)
TASKS = [("denoise", "denoise"), ("derain", "rain100L"), ("dehaze", "sots_clean")]
gb = {t: gp(GEN, k) for t, k in TASKS}
print("generalist {} : ".format(GEN) + "  ".join(
    "{}={:.4f}".format(t, gb[t]) for t, _ in TASKS))
print("identity floor        : " + "  ".join(
    "{}={:.4f}".format(t, ID["denoise"] if t == "denoise" else ID[k]["psnr"]) for t, k in TASKS))
print("\n{:<40}{:>11}{:>11}{:>11}   |{:>11}{:>11}{:>11}".format(
    "model", "denoise", "derain", "dehaze", "d-denoise", "d-derain", "d-dehaze"))
print("-" * 130)
for k in order:
    v = {t: gp(k, key) for t, key in TASKS}
    if any(x is None for x in v.values()):
        continue
    print("{:<40}{:>11.4f}{:>11.4f}{:>11.4f}   |{:>+11.3f}{:>+11.3f}{:>+11.3f}".format(
        k, v["denoise"], v["derain"], v["dehaze"],
        v["denoise"] - gb["denoise"], v["derain"] - gb["derain"], v["dehaze"] - gb["dehaze"]))

json.dump({"gen": gb, "identity": {t: (ID["denoise"] if t == "denoise" else ID[k]["psnr"])
                                   for t, k in TASKS},
           "expA": rowsA},
          open("/tmp/spec_analysis.json", "w"), indent=2)
print("\nwrote /tmp/spec_analysis.json")
