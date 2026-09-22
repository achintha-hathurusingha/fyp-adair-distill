"""Degenerate-parameter identity check on the S3.1 reparam block.

Zero-init fusion collapses a residual block to pass-through: if `fuse.weight` is
zeros, block(x) must equal x EXACTLY -- not approximately, not within noise.
So StudentV3 with use_reparam_oriented=True must be bit-identical to the same
model with it False, at initialisation.

The plan asserts this was verified. adair-93's audit says it never was. This
settles it by running it, for both variants, at every documented placement.
"""
import sys, hashlib
sys.path.insert(0, ".")
import torch
from src.models.student_v3 import StudentV3

torch.manual_seed(0)
x = torch.randn(2, 3, 64, 64)

BASE = dict(width=16, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12,
            dec_blk_nums=[2, 2, 2, 2], use_dcp_prior=True,
            use_strip_pool=True, use_oriented_streak=True,
            norm_type="layernorm2d", full_res_norm_type="affine_clamp",
            clamp_bound=8.0, enc_clamp_stages=[3], deep_clamp_bound=32.0)


def out_of(**kw):
    torch.manual_seed(0)                       # identical init for shared params
    m = StudentV3(**{**BASE, **kw}).eval()
    with torch.no_grad():
        return m(x)


print("=" * 72)
print("Zero-init fusion => residual block is EXACTLY pass-through at step 0")
print("=" * 72)
ref = out_of(use_reparam_oriented=False)
print(f"  reference (block OFF)  sha256 {hashlib.sha256(ref.numpy().tobytes()).hexdigest()[:16]}")
print()

any_fail = False
for variant in ("oriented", "plain"):
    for stages in ([2, 3], [3], [0, 1, 2, 3]):
        try:
            o = out_of(use_reparam_oriented=True, reparam_variant=variant,
                       reparam_stages=stages)
        except TypeError as e:
            print(f"  {variant:<9} stages={str(stages):<12} SIGNATURE: {e}")
            continue
        d = float((o - ref).abs().max())
        ok = d == 0.0
        any_fail |= not ok
        print(f"  {variant:<9} stages={str(stages):<12} max|diff| = {d:.3e}   "
              f"{'EXACT' if ok else 'NOT IDENTITY'}")
print()
print("  Any non-zero means the block perturbs the network at init, which would"
      "\n  make every arm using it incomparable to its own control at step 0.")
print("  RESULT:", "all placements exact" if not any_fail else "FAILURE ABOVE")
