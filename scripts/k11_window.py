import json, glob, os
import numpy as np
hs = []
for r in ("s33_b0v3_kd_k11", "s33_b0v3_kd_k11_v2"):
    f = sorted(glob.glob(f"runs/{r}/*/*/history.json"), key=os.path.getmtime)[-1]
    hs.append({e["iteration"]: e for e in json.load(open(f))})
c = sorted(set(hs[0]) & set(hs[1]))
print("matched iterations:", c)
print()
hdr = "{:>7}{:>12}{:>12}{:>11}{:>13}".format("it", "A psnr", "B psnr", "abs diff", "derain diff")
print("  " + hdr)
for i in c:
    a, b = hs[0][i], hs[1][i]
    dd = abs(a.get("psnr_derain", 0) - b.get("psnr_derain", 0))
    print("  {:>7}{:>12.4f}{:>12.4f}{:>11.4f}{:>13.4f}".format(
        i, a["psnr"], b["psnr"], abs(a["psnr"] - b["psnr"]), dd))
d = [abs(hs[0][i]["psnr"] - hs[1][i]["psnr"]) for i in c]
dr = [abs(hs[0][i].get("psnr_derain", 0) - hs[1][i].get("psnr_derain", 0)) for i in c]
print()
print("  mean abs diff   mean-psnr {:.4f}   derain {:.4f}".format(np.mean(d), np.mean(dr)))
print("  window {}-{}".format(c[0], c[-1]))
print()
print("  two-SEED derain floors for comparison:  3k-18k 0.192 | 21k-33k 0.160 | 51k-69k 0.108")
print("  so in the SAME early window, reproducibility {:.3f} vs seed-pair 0.192".format(np.mean(dr)))
print("  -> nondeterminism is {:.0f}% of the measured floor there".format(100 * np.mean(dr) / 0.192))
