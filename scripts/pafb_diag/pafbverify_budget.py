#!/usr/bin/env python
"""VERIFIER Phase 1: PAFB cost at the REAL w24 decoder insertion points, and
what a per-pixel ('spatial') rate head would cost instead of the global one.

w24: width 24, enc [2,2,4,8] -> chan 24/48/96/192, bottleneck 384.
decoder channels 192@32, 96@64, 48@128, 24@256 for a 256x256 input.
Baseline: 16,632,387 params, 9.3275 G MACs @256. Budget +2.00% p / +8.00% MACs.
"""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, "/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter")
from spatial_lowpass.adaptive import PyramidAdaptiveFrequencyBlock  # noqa: E402

BASE_PARAMS = 16632387
BASE_MACS = 9.3275e9


def macs(m, dim, size, in_img=3):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, in_img, size, size)
    y = torch.randn(1, dim, size, size)
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        m.eval()(x, y)
    return int(fc.get_total_flops()) // 2


class SpatialRatePAFB(nn.Module):
    """What 'spatial' mode must become: the SAME block with the rate head
    emitting a per-pixel (B,L,H,W) map instead of (B,L,1,1). Nothing else
    changes. Used here only to price the mode, not as a proposed design."""

    def __init__(self, dim, num_levels=5, in_dim=3, reduction=8,
                 feat_size=None):
        super().__init__()
        self.blk = PyramidAdaptiveFrequencyBlock(
            dim=dim, num_levels=num_levels, in_dim=in_dim,
            reduction=reduction, mining="pooling", feat_size=feat_size)

    def forward(self, x, y):
        h, w = y.shape[-2], y.shape[-1]
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        mining = self.blk.mining
        feat = mining.proj(x)
        # per-pixel weights: rate head runs at FULL resolution, no GAP
        weights = torch.softmax(mining.rate(feat), dim=1)
        branches = mining.branches(feat)
        low = sum(weights[:, k:k + 1] * branches[k]
                  for k in range(mining.num_levels))
        high = feat - low
        low = low * self.blk.spatial_gate(high)
        high = high * self.blk.channel_gate(low)
        agg = self.blk.proj(low + high)
        out = self.blk.fuse(torch.cat([y, agg], dim=1))
        return out * self.blk.para1 + y * self.blk.para2


# (dim, size) at 256x256 input
POINTS = [("dec0", 192, 32), ("dec1", 96, 64), ("dec2", 48, 128),
          ("dec3", 24, 256)]

out = {"baseline": {"params": BASE_PARAMS, "macs_256": BASE_MACS,
                    "budget_params_pct": 2.0, "budget_macs_pct": 8.0}}
out["per_insertion_point"] = {}
for tag, dim, size in POINTS:
    rec = {}
    b = PyramidAdaptiveFrequencyBlock(dim=dim, num_levels=5, in_dim=3,
                                      mining="pooling", feat_size=size)
    p = sum(q.numel() for q in b.parameters())
    m = macs(b, dim, size)
    rec["scalar"] = {"dim": dim, "size": size, "params": p, "macs": m,
                     "pct_params": round(100 * p / BASE_PARAMS, 4),
                     "pct_macs": round(100 * m / BASE_MACS, 4)}
    sb = SpatialRatePAFB(dim, feat_size=size)
    p2 = sum(q.numel() for q in sb.parameters())
    m2 = macs(sb, dim, size)
    rec["spatial_rate_head"] = {"params": p2, "macs": m2,
                                "pct_params": round(100 * p2 / BASE_PARAMS, 4),
                                "pct_macs": round(100 * m2 / BASE_MACS, 4),
                                "macs_delta_vs_scalar": m2 - m,
                                "macs_ratio_vs_scalar": round(m2 / m, 4)}
    out["per_insertion_point"][tag] = rec

# AdaIR-style: 3 blocks at dec0/dec1/dec2
for combo_name, tags in (("adair_3x_dec0_1_2", ["dec0", "dec1", "dec2"]),
                         ("all_4", ["dec0", "dec1", "dec2", "dec3"])):
    for mode in ("scalar", "spatial_rate_head"):
        tp = sum(out["per_insertion_point"][t][mode]["params"] for t in tags)
        tm = sum(out["per_insertion_point"][t][mode]["macs"] for t in tags)
        out.setdefault("totals", {})[f"{combo_name}_{mode}"] = {
            "params": tp, "macs": tm,
            "pct_params": round(100 * tp / BASE_PARAMS, 4),
            "pct_macs": round(100 * tm / BASE_MACS, 4),
            "within_budget": (100 * tp / BASE_PARAMS <= 2.0
                              and 100 * tm / BASE_MACS <= 8.0)}

print(json.dumps(out, indent=1))
