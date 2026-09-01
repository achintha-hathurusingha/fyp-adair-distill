"""Verify rel_err(difference) ~= r*sqrt(2)/f against the one case with an
empirical answer, and check the derivation.

DERIVATION. Two estimates A, B each of magnitude M with relative error r, so
SD(A)=SD(B)=rM. Independent, so SD(A-B) = rM*sqrt(2). If the true difference is
a fraction f of M, then rel_err(A-B) = rM*sqrt(2)/(fM) = r*sqrt(2)/f.

CAVEAT the formula omits: it assumes INDEPENDENCE. Where the two estimates share
a component -- as the same-seed and two-seed pairs share nondeterminism -- the
difference's variance is lower and the formula is CONSERVATIVE.
"""
import numpy as np

print("formula:  rel_err(difference) = r * sqrt(2) / f\n")
cases = [("floor decomposition", 1.51, 0.48),
         ("S3.4 criterion", 0.76, 0.06),
         ("single-draw floor as threshold", 0.76, 1.00),
         ("peak-vs-neighbour selection", 0.76, 0.02),
         ("dilution result (the one that worked)", 0.76, 10.0)]
for name, r, f in cases:
    v = r * np.sqrt(2) / f
    verdict = "MEASURABLE" if v < 1.0 else "not measurable"
    print(f"  {name:<38} r={r:<5} f={f:<5} -> {100*v:>7.0f}%   {verdict}")

print("\nEMPIRICAL CHECK against the Monte Carlo I ran on the floor decomposition:")
print("  MC 95% interval on the pipeline share was 7% to 344%, centred 52%")
lo, hi, mid = 7.0, 344.0, 52.0
se_pp = (hi - lo) / (2 * 1.96)
print(f"  implied SE  {se_pp:.0f} percentage points  ->  relative error "
      f"{100*se_pp/mid:.0f}%")
print(f"  formula predicts                                  "
      f"{100*1.51*np.sqrt(2)/0.48:.0f}%")
print("  same order; the formula is a conservative rule of thumb, not exact")
print("  (MC lower because the two variance estimates are not fully independent)")
