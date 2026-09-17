#!/usr/bin/env python
"""VERIFIER Phase 1: ONNX legality + cost of the ORIGINAL PAFB primitive.

Exports the standalone block, histograms its op types, diffs against a FRESH
export of the s11_w24_kd baseline (cache is re-verified, not trusted), and
measures params/MACs at 128 and 256 with torch.utils.flop_counter.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

REPO = Path("/home/minura/fyp-adair-distill")
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter")

from spatial_lowpass.adaptive import PyramidAdaptiveFrequencyBlock  # noqa: E402
from src.export.op_coverage import op_histogram  # noqa: E402

OUT = {}
WORK = Path("/tmp/pafbverify_onnx")
WORK.mkdir(exist_ok=True)


# ------------------------------------------------------------------ baseline
def baseline_hist():
    from src.models.student_v3 import build_student_v3
    from src.export.to_onnx import export_onnx
    from src.utils.config import load_yaml
    cfg = load_yaml(str(REPO / "configs/train/s11_w24_kd.yaml"))
    arch = dict(cfg["arch"])
    m = build_student_v3(arch).eval()
    p = WORK / "pafbverify_baseline_w24.onnx"
    export_onnx(m, p, (1, 3, 256, 256), opset=17)
    h = dict(op_histogram(p))
    n = sum(x.numel() for x in m.parameters())
    return h, n, arch


try:
    bh, bparams, barch = baseline_hist()
    OUT["baseline"] = {"params": bparams, "arch_width": barch.get("width"),
                       "hist": bh, "n_op_types": len(bh)}
    cached = json.load(open("/tmp/base_w24_hist.json"))
    OUT["baseline"]["cache_matches_fresh_export"] = (cached == bh)
    OUT["baseline"]["cache_diff"] = {
        k: [cached.get(k), bh.get(k)] for k in set(cached) | set(bh)
        if cached.get(k) != bh.get(k)}
except Exception as e:  # noqa: BLE001
    OUT["baseline"] = {"ERROR": repr(e)}
    bh = {}


# ------------------------------------------------------ standalone PAFB export
class Wrap(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x, y):
        return self.blk(x, y)


def export_block(tag, blk, dim, size):
    m = Wrap(blk).eval()
    x = torch.randn(1, 3, size, size)
    y = torch.randn(1, dim, size, size)
    p = WORK / f"pafbverify_{tag}.onnx"
    torch.onnx.export(m, (x, y), str(p), opset_version=17,
                      input_names=["x", "y"], output_names=["out"],
                      do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(p)))
    return dict(op_histogram(p))


OUT["pafb_standalone"] = {}
for mining in ("pooling", "pyramid"):
    try:
        blk = PyramidAdaptiveFrequencyBlock(dim=24, num_levels=5, in_dim=3,
                                            mining=mining).eval()
        h = export_block(f"pafb_{mining}", blk, 24, 64)
        newops = sorted(set(h) - set(bh))
        OUT["pafb_standalone"][mining] = {
            "hist": h,
            "op_types_NOT_in_w24_baseline": newops,
            "Softmax_count": h.get("Softmax", 0),
            "Div_count": h.get("Div", 0),
            "baseline_Div_count": bh.get("Div", 0),
            "Resize_count": h.get("Resize", 0),
            "baseline_Resize_count": bh.get("Resize", 0),
        }
    except Exception as e:  # noqa: BLE001
        OUT["pafb_standalone"][mining] = {"ERROR": repr(e)}


# --------------------------------------------------------------------- cost
def cost(blk, dim, size):
    from torch.utils.flop_counter import FlopCounterMode
    m = blk.eval()
    x = torch.randn(1, 3, size, size)
    y = torch.randn(1, dim, size, size)
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        m(x, y)
    flops = fc.get_total_flops()
    return {"params": sum(p.numel() for p in m.parameters()),
            "flops_fwd": int(flops), "macs": int(flops) // 2,
            "macs_per_px_per_ch": round(flops / 2 / (size * size * dim), 2)}


OUT["cost"] = {}
for mining in ("pooling", "pyramid"):
    for dim in (24, 48):
        for size in (128, 256):
            try:
                blk = PyramidAdaptiveFrequencyBlock(dim=dim, num_levels=5,
                                                    in_dim=3, mining=mining)
                OUT["cost"][f"{mining}_dim{dim}_{size}"] = cost(blk, dim, size)
            except Exception as e:  # noqa: BLE001
                OUT["cost"][f"{mining}_dim{dim}_{size}"] = {"ERROR": repr(e)}

print(json.dumps(OUT, indent=1))
