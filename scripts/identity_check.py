"""Degenerate-parameter identity checks on the band-gate work that CLOSED a route.

S0.4f/g concluded that adaptive band gating carries no per-image signal, on both
radial and oriented geometry. That closure was reached without an identity check.
Today S0.5 produced two confident, plausible, WRONG numbers (+3.5 and -11.5 dB)
from indexing bugs, so a route-closing result that was never identity-checked
should be.

Each check has a parameter setting where a restriction becomes vacuous, so two
supposedly different computations must agree to floating point -- not "closely",
exactly.

  CHECK 1  B=1. One band covers the whole spectrum, so radial and oriented
           masks are the SAME mask. Any difference is a bug in mask
           construction, not geometry.

  CHECK 2  B=1 with DC pinned. The single band is the whole spectrum minus the
           mean, so a single scalar gain on it. Adaptive (per-image alpha) and
           static (one alpha for all) then differ ONLY through the fit, and the
           adaptive arm fitted on the whole image must reproduce the image
           exactly when the target is the input itself.

  CHECK 3  partition. Masks must tile the plane exactly once at every B.
"""
import sys
import numpy as np
from PIL import Image
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
sys.path.append("scripts")
from s0_4g_oriented import angular_masks, radial_masks

H = W = 64
print("CHECK 3 - do the masks tile the plane exactly once?")
for fn, nm in ((radial_masks, "radial"), (angular_masks, "oriented")):
    for B in (1, 4, 8, 24):
        tot = sum(m.astype(int) for m in fn(H, W, B))
        ok = tot.min() == 1 and tot.max() == 1
        print(f"   {nm:<9} B={B:<3} coverage min {tot.min()} max {tot.max()}  "
              f"{'OK' if ok else 'BROKEN'}")

print("\nCHECK 1 - at B=1 the two geometries must be the SAME mask")
for B in (1,):
    r, a = radial_masks(H, W, B), angular_masks(H, W, B)
    same = np.array_equal(r[0], a[0])
    print(f"   B={B}: identical = {same}   "
          f"{'OK' if same else 'DIFFER — geometry comparison at low B is not apples-to-apples'}")

print("\nCHECK 2 - reconstruction identity: with a full band set and alpha=1,")
print("          the band decomposition must sum back to the original exactly")
rng = np.random.default_rng(0)
x = rng.random((H, W, 3))
for fn, nm in ((radial_masks, "radial"), (angular_masks, "oriented")):
    for B in (1, 4, 24):
        masks = fn(H, W, B)
        X = np.fft.fft2(x, axes=(0, 1))
        rec = sum(np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1))) for m in masks)
        err = float(np.abs(rec - x).max())
        print(f"   {nm:<9} B={B:<3} max|sum(bands) - x| = {err:.3e}  "
              f"{'OK' if err < 1e-9 else 'BROKEN'}")

print("\nCHECK 4 - a per-image adaptive fit with the target set to the INPUT")
print("          must recover alpha = 1 for every band and reconstruct exactly")
for fn, nm in ((radial_masks, "radial"), (angular_masks, "oriented")):
    for B in (4, 24):
        masks = fn(H, W, B)
        X = np.fft.fft2(x, axes=(0, 1))
        bands = [np.real(np.fft.ifft2(X * m[..., None], axes=(0, 1))) for m in masks]
        F = np.stack([b.ravel() for b in bands], 1)
        a = np.linalg.solve(F.T @ F + 1e-12 * np.eye(B), F.T @ x.ravel())
        rec = (F @ a).reshape(x.shape)
        print(f"   {nm:<9} B={B:<3} max|alpha-1| = {np.abs(a - 1).max():.2e}   "
              f"max|rec-x| = {np.abs(rec - x).max():.2e}  "
              f"{'OK' if np.abs(a - 1).max() < 1e-6 else 'BROKEN'}")
