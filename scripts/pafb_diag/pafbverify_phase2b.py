#!/usr/bin/env python
"""VERIFIER Phase 2b: mode separation re-run with para1 LIVE (para1=0 makes the
block an exact identity, which makes any mode comparison vacuously pass), plus
the full ONNX op-type diff for all four mode x weight_norm combinations, plus
cost per mode.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = Path("/home/minura/fyp-adair-distill")
sys.path.insert(0, str(REPO))
from src.models.pafb import PAFB  # noqa: E402
from src.export.op_coverage import op_histogram  # noqa: E402

WORK = Path("/tmp/pafbverify_onnx2"); WORK.mkdir(exist_ok=True)
R = {}
BASE_HIST = json.load(open("/tmp/base_w24_hist.json"))
ALLOWED = {"Conv", "ReduceMean", "Add", "Mul", "Sub", "Relu", "Sigmoid", "Clip",
           "MaxPool", "AveragePool", "Split", "Concat", "Resize",
           "GlobalAveragePool"}
HISTORICAL = {"Reshape", "Transpose", "DepthToSpace"}
FORBIDDEN = {"DFT", "STFT", "MelWeightMatrix", "MatMul", "MatMulInteger",
             "Gemm", "Einsum", "QLinearMatMul", "Softmax", "LogSoftmax",
             "Hardmax", "Erf", "ReduceL2", "LpNormalization", "DeformConv",
             "GridSample", "GatherND", "GatherElements", "ScatterND",
             "ScatterElements", "TopK", "NonZero", "Compress"}
INT8_CAUTION = {"ReduceMean", "Sqrt", "Pow", "Div", "DepthToSpace", "Slice"}


def classify(op):
    if op in FORBIDDEN:
        return "FORBIDDEN"
    if op in ALLOWED:
        return "SUPPORTED"
    if op in HISTORICAL:
        return "VERIFIED-HISTORICAL"
    return "UNKNOWN"


def md(a, b):
    return float((a - b).abs().max())


def build(mode, para1=0.0, norm="softmax", dim=48, size=64, seed=42):
    torch.manual_seed(seed)
    return PAFB(dim=dim, mode=mode, mining="pooling", num_levels=5, in_dim=3,
                feat_size=size, weight_norm=norm, para1_init=para1).eval()


# ------------------------------------------------- AC6 with the branch LIVE
def ac6_live():
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 64, 64)
    ref = torch.randn(2, 3, 64, 64)
    P = 1.0  # para1 forced live so the frequency branch reaches the output

    s, p = build("scalar", P), build("spatial", P)
    with torch.no_grad():
        ys, yp = s(x, ref), p(x, ref)
    out["A_random_input_modes_DIFFER_maxabs"] = md(ys, yp)
    out["A_relative_rms"] = float(
        ((ys - yp).pow(2).mean().sqrt() / ys.pow(2).mean().sqrt()))

    p2 = build("spatial", P)
    p2.block.mining.pafb_spatial = False
    with torch.no_grad():
        out["B_flip_one_flag_equals_scalar_maxabs"] = md(ys, p2(x, ref))

    s3, p3 = build("scalar", P), build("spatial", P)
    for m in (s3, p3):
        m.block.mining.proj.padding_mode = "replicate"
    c = torch.randn(2, 3, 1, 1).expand(2, 3, 64, 64).contiguous()
    with torch.no_grad():
        out["C_constant_cutoff_map_modes_AGREE_maxabs"] = md(s3(x, c), p3(x, c))
        _, bd = p3(x, c, return_bands=True)
    out["C_spatial_weightmap_spatial_std"] = float(bd["level_weights"].std(
        dim=(-2, -1)).max())

    s4, p4 = build("scalar", P), build("spatial", P)
    z = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        out["D_zero_input_modes_agree_maxabs"] = md(s4(x, z), p4(x, z))

    # how spatially varying is the learned map at init?
    with torch.no_grad():
        _, bp = build("spatial", P)(x, ref, return_bands=True)
    w = bp["level_weights"]
    out["E_spatial_weightmap_std_over_space"] = float(w.std(dim=(-2, -1)).mean())
    out["E_spatial_weightmap_mean_range"] = [float(w.min()), float(w.max())]

    # stage-1 bands alone (independent of para1)
    for mode in ("scalar", "spatial"):
        m = build(mode)
        with torch.no_grad():
            feat = m.block.mining.proj(F.interpolate(
                ref, size=(64, 64), mode="bilinear", align_corners=False))
            low, high, w2 = m.block.mining(F.interpolate(
                ref, size=(64, 64), mode="bilinear", align_corners=False))
        out[f"F_{mode}_recon_low_plus_high_minus_feat_maxabs"] = md(
            low + high, feat)
    return out


R["AC6_mode_separation_para1_LIVE"] = ac6_live()


# ------------------------------------------------ smallest gradient identity
def min_grad():
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 32, 32); ref = torch.randn(2, 3, 32, 32)
    for mode in ("scalar", "spatial"):
        m = build(mode, para1=1e-3, size=32)
        m.zero_grad(); m(x, ref).pow(2).mean().backward()
        g = {n: float(p.grad.abs().max()) for n, p in m.named_parameters()}
        out[mode] = dict(sorted(g.items(), key=lambda kv: kv[1])[:4])
    return out


R["smallest_gradients"] = min_grad()


# --------------------------------------------------------------- ONNX diff
class W(nn.Module):
    def __init__(self, b):
        super().__init__(); self.b = b

    def forward(self, x, ref):
        return self.b(x, ref)


def export_hist(tag, mode, norm, dim=48, size=64):
    m = W(build(mode, 0.0, norm, dim, size)).eval()
    p = WORK / f"pafbverify_{tag}.onnx"
    torch.onnx.export(m, (torch.randn(1, dim, size, size),
                          torch.randn(1, 3, size, size)), str(p),
                      opset_version=17, input_names=["x", "ref"],
                      output_names=["out"], do_constant_folding=True,
                      dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(p)))
    h = dict(op_histogram(p))
    new = sorted(set(h) - set(BASE_HIST))
    cls = {o: classify(o) for o in new}
    return {"hist": h, "new_op_types": new, "classification": cls,
            "n_FORBIDDEN": sum(1 for v in cls.values() if v == "FORBIDDEN"),
            "n_UNKNOWN": sum(1 for v in cls.values() if v == "UNKNOWN"),
            "gate_verdict": ("FAIL" if any(
                v in ("FORBIDDEN", "UNKNOWN") for v in cls.values())
                else ("CONDITIONAL" if new else "PASS")),
            "int8_caution_growth": {
                o: [BASE_HIST.get(o, 0), h.get(o, 0)]
                for o in INT8_CAUTION if h.get(o, 0) > 0}}


R["onnx"] = {}
for mode in ("scalar", "spatial"):
    for norm in ("softmax", "expdiv"):
        tag = f"{mode}_{norm}"
        try:
            R["onnx"][tag] = export_hist(tag, mode, norm)
        except Exception as e:  # noqa: BLE001
            R["onnx"][tag] = {"ERROR": repr(e)[:300]}

# op-type SET equality between modes (AC6c)
try:
    for norm in ("softmax", "expdiv"):
        a = set(R["onnx"][f"scalar_{norm}"]["hist"])
        b = set(R["onnx"][f"spatial_{norm}"]["hist"])
        R["onnx"][f"AC6c_optype_set_equal_{norm}"] = {
            "equal": a == b, "only_scalar": sorted(a - b),
            "only_spatial": sorted(b - a)}
except Exception as e:  # noqa: BLE001
    R["onnx"]["AC6c_ERROR"] = repr(e)


# -------------------------------------------------------------------- cost
def cost(mode, norm, dim, size):
    from torch.utils.flop_counter import FlopCounterMode
    m = build(mode, 0.0, norm, dim, size)
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        m(torch.randn(1, dim, size, size), torch.randn(1, 3, size, size))
    return {"params": sum(p.numel() for p in m.parameters()),
            "macs": int(fc.get_total_flops()) // 2}


BASE_P, BASE_M = 16632387, 9.3275e9
R["cost"] = {}
POINTS = [("dec0", 192, 32), ("dec1", 96, 64), ("dec2", 48, 128)]
for mode in ("scalar", "spatial"):
    tp = tm = 0
    per = {}
    for tag, dim, size in POINTS:
        c = cost(mode, "softmax", dim, size)
        per[tag] = c; tp += c["params"]; tm += c["macs"]
    R["cost"][mode] = {
        "per_point": per, "total_params": tp, "total_macs": tm,
        "pct_params": round(100 * tp / BASE_P, 4),
        "pct_macs": round(100 * tm / BASE_M, 4),
        "within_budget_2pct_8pct": (100 * tp / BASE_P <= 2.0
                                    and 100 * tm / BASE_M <= 8.0)}
R["cost"]["macs_ratio_spatial_over_scalar"] = round(
    R["cost"]["spatial"]["total_macs"] / R["cost"]["scalar"]["total_macs"], 4)

print(json.dumps(R, indent=1, default=str))
