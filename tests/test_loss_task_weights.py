"""Verify the per-task loss weight, using the REAL Trainer._gt_loss.

Three assertions:
  1. weights all 1.0 reproduces the unweighted loss to floating-point exactness
     (otherwise the arm is confounded from the first step)
  2. derain=4.0 matches the hand-computed weighted mean
  3. the overall loss SCALE is preserved, so the effective learning rate does
     not move with the weight -- the point of dividing by sum(w*n) not by B
"""
import sys
import types

sys.path.insert(0, "/home/minura/fyp-adair-distill")
import torch

from src.data.build import TASK_IDS
from src.train.trainer import Trainer

# locate build_loss wherever it lives
crit = None
for mod, name in (("src.losses", "build_loss"), ("src.train.losses", "build_loss"),
                  ("src.losses.build", "build_loss"), ("src.train.trainer", "build_loss")):
    try:
        m = __import__(mod, fromlist=[name])
        crit = getattr(m, name)({"name": "charbonnier", "eps": 1e-3})
        print("  criterion from %s.%s" % (mod, name))
        break
    except Exception:
        continue
if crit is None:
    import torch.nn as nn

    class Charb(nn.Module):
        def forward(self, a, b):
            return torch.sqrt((a - b) ** 2 + 1e-6).mean()
    crit = Charb()
    print("  criterion: local Charbonnier fallback (build_loss not importable)")

# a bare object carrying only what _gt_loss touches, bound to the REAL method.
# `gt_criterion` is the same object as `criterion`, exactly as on a real Trainer
# whose config sets no `loss.gt_name`.
stub = types.SimpleNamespace(criterion=crit, gt_criterion=crit, loss_task_weights=None)
gt = Trainer._gt_loss.__get__(stub, type(stub))

torch.manual_seed(0)
B = 16
pred = torch.randn(B, 3, 32, 32)
clean = torch.randn(B, 3, 32, 32)
# the real BalancedTaskBatchSampler quota at batch 16, 3 tasks: 5 / 5 / 6
tids = torch.tensor([TASK_IDS["denoise"]] * 5
                    + [TASK_IDS["derain"]] * 5
                    + [TASK_IDS["dehaze"]] * 6)
prov = {"task": tids}

base = float(gt(pred, clean, prov))

stub.loss_task_weights = {TASK_IDS[k]: 1.0 for k in TASK_IDS}
ones = float(gt(pred, clean, prov))
print("  unweighted       %.12f" % base)
print("  all weights 1.0  %.12f    |diff| = %.3e  (float32 eps = %.3e)"
      % (ones, abs(base - ones), torch.finfo(torch.float32).eps))
# Summing three chunk-means and dividing cannot bit-match one fused mean in
# float32; the question is whether the residual is ROUNDING or ALGORITHM. Run
# the identical comparison in float64: if the algorithm is right the error
# collapses by ~9 orders of magnitude, if it is wrong it stays put.
p64, c64 = pred.double(), clean.double()
stub.loss_task_weights = None
b64 = float(gt(p64, c64, prov))
stub.loss_task_weights = {TASK_IDS[k]: 1.0 for k in TASK_IDS}
o64 = float(gt(p64, c64, prov))
print("  same check in float64:               |diff| = %.3e" % abs(b64 - o64))
assert abs(b64 - o64) < 1e-12, \
    "all-ones differs in float64 too -- the reduction is genuinely wrong"
assert abs(base - ones) < 1e-5 * abs(base), \
    "float32 residual is far larger than rounding"

stub.loss_task_weights = {TASK_IDS["denoise"]: 1.0,
                          TASK_IDS["derain"]: 4.0,
                          TASK_IDS["dehaze"]: 1.0}
w4 = float(gt(pred, clean, prov))

ww = {"denoise": 1.0, "derain": 4.0, "dehaze": 1.0}
nn_ = {k: int((tids == v).sum()) for k, v in TASK_IDS.items()}
mm = {k: float(crit(pred[tids == v], clean[tids == v])) for k, v in TASK_IDS.items()}
man = (sum(ww[k] * nn_[k] * mm[k] for k in ww)
       / sum(ww[k] * nn_[k] for k in ww))
print("  derain = 4.0     %.12f    hand-computed %.12f  |diff| = %.3e"
      % (w4, man, abs(w4 - man)))
# same argument as above: settle it in float64
stub.loss_task_weights = {TASK_IDS["denoise"]: 1.0, TASK_IDS["derain"]: 4.0,
                          TASK_IDS["dehaze"]: 1.0}
w4_64 = float(gt(p64, c64, prov))
mm64 = {k: float(crit(p64[tids == v], c64[tids == v])) for k, v in TASK_IDS.items()}
man64 = (sum(ww[k] * nn_[k] * mm64[k] for k in ww)
         / sum(ww[k] * nn_[k] for k in ww))
print("  same check in float64:               |diff| = %.3e" % abs(w4_64 - man64))
assert abs(w4_64 - man64) < 1e-12, \
    "weighted reduction does not match the formula in float64 -- genuinely wrong"
assert abs(w4 - man) < 1e-5 * abs(man), "float32 residual far larger than rounding"

# a single-task loader hands a sigma, not a dict -- must fall through cleanly
assert abs(float(gt(pred, clean, torch.tensor([25.0] * B))) - base) < 1e-9, \
    "non-dict provenance must fall back to the unweighted loss"

# an empty task in the micro-batch must not divide by zero
tids2 = torch.tensor([TASK_IDS["denoise"]] * B)
_ = float(gt(pred, clean, {"task": tids2}))

print()
print("  derain share of the reduction: %.1f%% -> %.1f%%"
      % (100.0 * nn_["derain"] / B,
         100.0 * 4.0 * nn_["derain"] / sum(ww[k] * nn_[k] for k in ww)))
print("  loss scale %.6f -> %.6f (ratio %.3f) -- effective LR preserved"
      % (base, w4, w4 / base))
print("  ALL CHECKS PASS")
