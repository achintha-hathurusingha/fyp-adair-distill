"""spec_breakeven.py -- expected quality of (3 specialists + degradation classifier)
against the all-in-one generalist, and the classifier accuracy at which they tie.

Every PSNR here is MEASURED in /tmp/spec_matrix_results.json except the denoise
specialist's row, which does not exist on disk and is stated as an explicit,
labelled assumption with a sensitivity sweep."""
from __future__ import annotations
import json
import numpy as np

M = json.load(open("/tmp/spec_matrix_results.json"))
ID = json.load(open("/tmp/spec_identity.json"))
CL = json.load(open("/tmp/spec_diag2.json"))
TASKS = ["denoise", "derain", "dehaze"]
KEY = {"denoise": "denoise", "derain": "rain100L", "dehaze": "sots_clean"}


def row(label):
    r = M[label]
    return {t: (r["denoise"] if t == "denoise" else r[KEY[t]]["psnr"]) for t in TASKS}


IDF = {t: (ID["denoise"] if t == "denoise" else ID[KEY[t]]["psnr"]) for t in TASKS}

SYSTEMS = {
    "A. MATCHED WIDTH (w16 generalist vs w16 specialists) -- the clean scientific comparison": dict(
        gen="GEN S11-W16-DEEP w16 90k",
        derain="SPEC DERAIN-ONLY-KD w16 best45k",
        dehaze="SPEC M-DEHAZE-KD-FEAT w16 (demo-val)"),
    "B. DEPLOYMENT AS IT STANDS (w24 generalist we would actually ship vs the specialists on disk)": dict(
        gen="GEN S11-W24-KD s0 90k",
        derain="SPEC S22-DR1T-W24 18k [LIVE]",
        dehaze="SPEC M-DEHAZE-KD-FEAT w16 (demo-val)"),
}

# The denoise specialist does NOT exist. Assumption, deliberately generous to the
# specialist case: its diagonal equals the AdaIR TEACHER's denoise score (31.2534)
# -- a ceiling no student of ours has ever reached -- and its off-diagonal equals
# the do-nothing identity floor, which is empirically what the two specialists we
# DO have score off their own task.
TEACHER_DENOISE = row("TEACHER-adair3d")["denoise"]

CONFS = {
    "measured: nearest-centroid LOO, class-balanced (77.1%)": np.array(CL["nc_balanced"]["confusion"]),
    "measured: nearest-centroid LOO, natural sizes (82.4%)": np.array(CL["nc_natural"]["confusion"]),
    "measured: multinomial logistic 10-fold (93.1%)": np.array(CL["logistic"]["confusion"]),
}

for title, S in SYSTEMS.items():
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)
    G = row(S["gen"])
    spec = {"derain": row(S["derain"]), "dehaze": row(S["dehaze"]),
            "denoise": {"denoise": TEACHER_DENOISE, "derain": IDF["derain"], "dehaze": IDF["dehaze"]}}
    print("  generalist          : {}".format(S["gen"]))
    print("  derain specialist   : {}".format(S["derain"]))
    print("  dehaze specialist   : {}".format(S["dehaze"]))
    print("  denoise specialist  : DOES NOT EXIST -- ASSUMED diag={:.4f} (=teacher), "
          "off-diag=identity floor".format(TEACHER_DENOISE))
    print("\n  routing matrix S[specialist][task] (dB), diagonal in the first column position")
    print("  {:<22}{:>11}{:>11}{:>11}".format("specialist \\ image is", *TASKS))
    for s in TASKS:
        print("  {:<22}".format(s + "-specialist") + "".join(
            "{:>11.4f}".format(spec[s][t]) for t in TASKS))
    print("  {:<22}".format("GENERALIST") + "".join("{:>11.4f}".format(G[t]) for t in TASKS))
    print("  {:<22}".format("identity (do nothing)") + "".join("{:>11.4f}".format(IDF[t]) for t in TASKS))

    print("\n  --- benefit and cost, relative to the generalist ---")
    print("  {:<24}{:>12}{:>14}{:>14}".format("task", "diagonal", "off-diag mean", "worst off-diag"))
    for t in TASKS:
        off = [spec[s][t] for s in TASKS if s != t]
        print("  {:<24}{:>+12.3f}{:>+14.3f}{:>+14.3f}".format(
            t, spec[t][t] - G[t], np.mean(off) - G[t], min(off) - G[t]))

    D = np.array([spec[t][t] for t in TASKS])
    O = np.array([np.mean([spec[s][t] for s in TASKS if s != t]) for t in TASKS])
    Gv = np.array([G[t] for t in TASKS])
    print("\n  --- ORACLE routing (perfect classifier) ---")
    for i, t in enumerate(TASKS):
        print("      {:<10} {:+.3f} dB".format(t, D[i] - Gv[i]))
    print("      {:<10} {:+.3f} dB   <- the entire prize, before any classifier error".format(
        "MEAN", D.mean() - Gv.mean()))

    print("\n  --- BREAK-EVEN classifier accuracy (errors split evenly between the two wrong models) ---")
    for i, t in enumerate(TASKS):
        a = (Gv[i] - O[i]) / (D[i] - O[i])
        note = "  IMPOSSIBLE: specialist loses even at 100%" if a > 1 else ""
        print("      {:<10} a* = {:.4f}  ({:.1f}%){}".format(t, a, 100 * a, note))
    astar = (Gv.mean() - O.mean()) / (D.mean() - O.mean())
    print("      {:<10} a* = {:.4f}  ({:.1f}%)   <== THE NUMBER".format("OVERALL", astar, 100 * astar))

    print("\n  --- expected quality under the classifiers actually measured on these test sets ---")
    for cname, C in CONFS.items():
        E = np.array([sum(C[i, j] * spec[TASKS[j]][TASKS[i]] for j in range(3)) for i in range(3)])
        print("      {}".format(cname))
        print("        " + "  ".join("{}: {:+.3f}".format(t, E[i] - Gv[i]) for i, t in enumerate(TASKS))
              + "   |  MEAN: {:+.3f} dB".format(E.mean() - Gv.mean()))

# ------------------------------------------------------------------ sensitivity
print("\n" + "=" * 118)
print("SENSITIVITY -- does the invented denoise specialist change the verdict? (system A, matched width)")
print("=" * 118)
G = row("GEN S11-W16-DEEP w16 90k")
sd = row("SPEC DERAIN-ONLY-KD w16 best45k")
sh = row("SPEC M-DEHAZE-KD-FEAT w16 (demo-val)")
print("{:<52}{:>14}{:>18}".format("assumption for the denoise specialist", "oracle gain", "break-even acc"))
print("-" * 118)
cases = [
    ("diag = generalist ({:.2f}), off-diag = identity".format(G["denoise"]), G["denoise"], IDF),
    ("diag = teacher ({:.2f}), off-diag = identity  [used above]".format(TEACHER_DENOISE), TEACHER_DENOISE, IDF),
    ("diag = teacher + 1.0 dB ({:.2f}), off-diag = identity".format(TEACHER_DENOISE + 1.0),
     TEACHER_DENOISE + 1.0, IDF),
    ("diag = teacher, off-diag = AS GOOD AS THE GENERALIST (absurdly generous)",
     TEACHER_DENOISE, {"derain": G["derain"], "dehaze": G["dehaze"]}),
]
for name, diag, offd in cases:
    spec = {"derain": sd, "dehaze": sh,
            "denoise": {"denoise": diag, "derain": offd["derain"], "dehaze": offd["dehaze"]}}
    D = np.array([spec[t][t] for t in TASKS])
    O = np.array([np.mean([spec[s][t] for s in TASKS if s != t]) for t in TASKS])
    Gv = np.array([G[t] for t in TASKS])
    a = (Gv.mean() - O.mean()) / (D.mean() - O.mean())
    print("{:<52}{:>+14.3f}{:>17.1f}%".format(name, D.mean() - Gv.mean(), 100 * a))

# ------------------------------------------------------------------ derain alone
print("\n" + "=" * 118)
print("THE DERAIN ROW ALONE -- fully measured, no assumption anywhere")
print("=" * 118)
for gl in ["GEN S11-W16-DEEP w16 90k", "GEN S11-W24-KD s0 90k"]:
    G = row(gl)
    for sl in ["SPEC DERAIN-ONLY-KD w16 best45k", "SPEC S22-DR1T-W24 18k [LIVE]"]:
        sp = row(sl)
        wrong = [sh["derain"], IDF["derain"]]
        O = np.mean(wrong)
        a = (G["derain"] - O) / (sp["derain"] - O)
        rec = CL["logistic"]["confusion"][1][1]
        print("  gen={:<26} spec={:<32}".format(gl.replace("GEN ", ""), sl.replace("SPEC ", "")))
        print("      benefit if routed right {:+.3f} dB | cost if routed wrong {:+.3f} dB "
              "| break-even derain recall {:.1f}% | measured best recall {:.1f}%".format(
                  sp["derain"] - G["derain"], O - G["derain"], 100 * a, 100 * rec))
