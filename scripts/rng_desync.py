"""Do b0v3_kd_feat and s33_ctrl_live diverge, and if so from where?

Same arm, same seed, configs differing ONLY in eval.val_tasks. If validation
consumes RNG, the traces agree up to the first validation (it 3000) and diverge
after. Training loss is the sensitive quantity.
"""
import json, glob, os

def hist(p):
    f = sorted(glob.glob(f"runs/{p}/*/*/history.json"), key=os.path.getmtime)[-1]
    return {e["iteration"]: e for e in json.load(open(f))}, f

a, fa = hist("b0v3_kd_feat")
b, fb = hist("s33_ctrl_live")
print("b0v3_kd_feat  :", fa.split("/")[-2])
print("s33_ctrl_live :", fb.split("/")[-2])
print()
print(f"  {'iter':>7}{'kd_feat loss':>15}{'ctrl loss':>13}{'abs diff':>12}"
      f"{'kd derain':>12}{'ctrl derain':>13}")
common = sorted(set(a) & set(b))
for it in common[:8]:
    la, lb = a[it]["loss"], b[it]["loss"]
    print(f"  {it:>7}{la:>15.6f}{lb:>13.6f}{abs(la-lb):>12.2e}"
          f"{a[it]['psnr_derain']:>12.3f}{b[it]['psnr_derain']:>13.3f}")
print("  ...")
for it in common[-3:]:
    la, lb = a[it]["loss"], b[it]["loss"]
    print(f"  {it:>7}{la:>15.6f}{lb:>13.6f}{abs(la-lb):>12.2e}"
          f"{a[it]['psnr_derain']:>12.3f}{b[it]['psnr_derain']:>13.3f}")
first = common[0]
d0 = abs(a[first]["loss"] - b[first]["loss"])
print()
print(f"  divergence at the FIRST checkpoint (it {first}): {d0:.2e}")
if d0 < 1e-9:
    print("  -> identical at first val; any later divergence is caused BY validation")
else:
    print("  -> ALREADY different at the first checkpoint, i.e. BEFORE any")
    print("     validation could have perturbed the stream. So the runs differ")
    print("     from initialisation or in the training path itself, NOT via")
    print("     val_tasks RNG consumption.")
