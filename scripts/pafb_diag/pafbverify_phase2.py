#!/usr/bin/env python
"""VERIFIER Phase 2: check the builder's port against the FROZEN criteria.
Re-runs everything; does not reuse the builder's own check script.
"""
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

REPO = Path("/home/minura/fyp-adair-distill")
ORIG = "/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter"
sys.path.insert(0, str(REPO))

from src.models.pafb import PAFB, blend_weights  # noqa: E402
from src.models.spatial_lowpass.pooling_pyramid import (  # noqa: E402
    PoolingBranchLowPass as VendPB)
from src.models.spatial_lowpass.pyramid import (  # noqa: E402
    SpatialLowPassPyramid as VendPyr)

# import the ORIGINAL under a distinct package name so both coexist
sys.path.insert(0, ORIG)
spec = importlib.util.spec_from_file_location(
    "orig_pp", ORIG + "/spatial_lowpass/pooling_pyramid.py")
R = {}


def md(a, b):
    return float((a - b).abs().max())


# ---------------------------------------------------------------- AC1 / AC2
def ac1():
    from spatial_lowpass.pooling_pyramid import PoolingBranchLowPass as OrigPB
    from spatial_lowpass.pyramid import SpatialLowPassPyramid as OrigPyr
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, 64)
    out = {}
    torch.manual_seed(0); a = OrigPyr(8, 5).eval()
    torch.manual_seed(0); b = VendPyr(8, 5).eval()
    with torch.no_grad():
        la, lb = a(x), b(x)
    out["pyramid_max_abs_diff"] = max(md(p, q) for p, q in zip(la, lb))
    for var in ("pure", "blur", "blur2"):
        torch.manual_seed(0); a = OrigPB(8, 4, variant=var, fine_blurs=2).eval()
        torch.manual_seed(0); b = VendPB(8, 4, variant=var, fine_blurs=2).eval()
        with torch.no_grad():
            la, lb = a(x), b(x)
        out[f"poolbank_{var}_max_abs_diff"] = max(
            md(p, q) for p, q in zip(la, lb))
    # AC5c: blur kernel is the exact binomial, and a buffer
    k = VendPyr(1, 5).blur.kernel
    want = torch.tensor([[1., 2., 1.], [2., 4., 2.],
                         [1., 2., 1.]]).view(1, 1, 3, 3) / 16.0
    out["blur_kernel_max_abs_diff_vs_binomial"] = md(k, want)
    out["blur_kernel_is_buffer_not_param"] = "kernel" in dict(
        VendPyr(1, 5).blur.named_buffers())
    out["blur_kernel_requires_grad"] = bool(k.requires_grad)
    return out


R["AC1_AC2_AC5c_vendor_identity"] = ac1()


# ------------------------------------------------- AC10 / AC6b determinism
def build(mode, seed=42, dim=48, size=64, norm="softmax", para1=0.0):
    torch.manual_seed(seed)
    return PAFB(dim=dim, mode=mode, mining="pooling", num_levels=5,
                in_dim=3, feat_size=size, weight_norm=norm,
                para1_init=para1).eval()


def sd_equal(a, b):
    ka, kb = set(a.state_dict()), set(b.state_dict())
    if ka != kb:
        return {"keys_differ": True, "only_a": sorted(ka - kb),
                "only_b": sorted(kb - ka)}
    worst, where = 0.0, None
    for k in ka:
        d = md(a.state_dict()[k].float(), b.state_dict()[k].float())
        if d > worst:
            worst, where = d, k
    return {"keys_differ": False, "n_tensors": len(ka),
            "max_abs_diff": worst, "worst_key": where}


R["AC10_determinism_same_mode"] = sd_equal(build("scalar"), build("scalar"))
R["AC6b_state_dict_scalar_vs_spatial"] = sd_equal(build("scalar"),
                                                  build("spatial"))
R["AC6b_param_counts"] = {
    m: sum(p.numel() for p in build(m).parameters())
    for m in ("scalar", "spatial")}


# ------------------------------------------------------------------- AC6
def ac6():
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 64, 64)
    ref = torch.randn(2, 3, 64, 64)
    s, p = build("scalar"), build("spatial")

    with torch.no_grad():
        ys, yp = s(x, ref), p(x, ref)
    out["A_random_input_modes_differ_maxabs"] = md(ys, yp)

    # decisive: flip the ONE flag on the SPATIAL instance -> must equal scalar
    p2 = build("spatial")
    p2.block.mining.pafb_spatial = False
    with torch.no_grad():
        y2 = p2(x, ref)
    out["B_flip_flag_on_spatial_equals_scalar_maxabs"] = md(ys, y2)

    # spatially CONSTANT descriptor => spatial weight map is constant
    # => the two modes must agree. proj is a zero-padded 3x3 conv, which
    # breaks constancy at the border, so switch BOTH to replicate padding
    # (identical weights, identical change) and feed a constant.
    s3, p3 = build("scalar"), build("spatial")
    for m in (s3, p3):
        m.block.mining.proj.padding_mode = "replicate"
    const_ref = torch.randn(2, 3, 1, 1).expand(2, 3, 64, 64).contiguous()
    with torch.no_grad():
        a, b = s3(x, const_ref), p3(x, const_ref)
    out["C_constant_cutoff_map_modes_agree_maxabs"] = md(a, b)
    # and confirm the weight map really was constant
    with torch.no_grad():
        _, bands = p3(x, const_ref, return_bands=True)
    w = bands["level_weights"]
    out["C_spatial_weightmap_shape"] = list(w.shape)
    out["C_spatial_weightmap_spatial_std"] = float(
        w.std(dim=(-2, -1)).max()) if w.dim() == 4 and w.shape[-1] > 1 else 0.0

    # zero input: proj(0)=0 exactly (no bias) -> GAP(0)=0 -> modes must agree
    s4, p4 = build("scalar"), build("spatial")
    z = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        out["D_zero_input_modes_agree_maxabs"] = md(s4(x, z), p4(x, z))

    # weight-map shapes actually differ between modes (the intended property)
    with torch.no_grad():
        _, bs = build("scalar")(x, ref, return_bands=True)
        _, bp = build("spatial")(x, ref, return_bands=True)
    out["E_scalar_weight_shape"] = list(bs["level_weights"].shape)
    out["E_spatial_weight_shape"] = list(bp["level_weights"].shape)
    out["E_weights_sum_to_one_scalar_maxdev"] = float(
        (bs["level_weights"].sum(1) - 1).abs().max())
    out["E_weights_sum_to_one_spatial_maxdev"] = float(
        (bp["level_weights"].sum(1) - 1).abs().max())
    return out


R["AC6_mode_separation"] = ac6()


# ---------------------------------------------------------- AC4 / AC5 grads
def ac45():
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 32, 32)
    ref = torch.randn(2, 3, 32, 32)
    for mode in ("scalar", "spatial"):
        rec = {}
        m = build(mode, size=32)
        with torch.no_grad():
            rec["identity_at_init_maxabs_out_minus_y"] = md(m(x, ref), x)
        # grads at exact init
        m.zero_grad()
        m(x, ref).pow(2).mean().backward()
        zero, live = [], []
        for n, p in m.named_parameters():
            g = 0.0 if p.grad is None else float(p.grad.abs().max())
            (zero if g == 0.0 else live).append(n)
        rec["init_zero_grad_params"] = zero
        rec["init_live_grad_params"] = live
        # grads with para1 nonzero
        m2 = build(mode, size=32, para1=1e-3)
        m2.zero_grad()
        m2(x, ref).pow(2).mean().backward()
        z2 = {n: (0.0 if p.grad is None else float(p.grad.abs().max()))
              for n, p in m2.named_parameters()}
        rec["para1_nonzero_n_params"] = len(z2)
        rec["para1_nonzero_DEAD_params"] = [n for n, g in z2.items() if g == 0.0]
        rec["para1_nonzero_min_grad"] = min(z2.values())
        # one optimiser step from exact init unlocks the branch
        m3 = build(mode, size=32)
        opt = torch.optim.Adam(m3.parameters(), lr=1e-3)
        opt.zero_grad(); m3(x, ref).pow(2).mean().backward(); opt.step()
        rec["para1_absmax_after_1_step"] = float(m3.block.para1.abs().max())
        m3.zero_grad(); m3(x, ref).pow(2).mean().backward()
        rec["dead_params_after_1_step"] = [
            n for n, p in m3.named_parameters()
            if p.grad is None or float(p.grad.abs().max()) == 0.0]
        out[mode] = rec
    return out


R["AC4_AC5_identity_and_gradients"] = ac45()


# --------------------------------------------------------------- AC3 DC gain
def ac3():
    out = {}
    for mode in ("scalar", "spatial"):
        for norm in ("softmax", "expdiv"):
            m = build(mode, size=64, norm=norm)
            m.block.mining.proj.padding_mode = "replicate"
            torch.manual_seed(3)
            c = torch.randn(1, 3, 1, 1).expand(1, 3, 64, 64).contiguous()
            with torch.no_grad():
                feat = m.block.mining.proj(c)
                br = m.block.mining.branches(feat)
                w = blend_weights(m.block.mining.rate(
                    feat if mode == "spatial"
                    else torch.nn.functional.adaptive_avg_pool2d(feat, 1)),
                    norm)
                low = sum(w[:, k:k + 1] * br[k]
                          for k in range(m.block.mining.num_levels))
            out[f"{mode}_{norm}"] = {
                "low_minus_feat_maxabs_on_constant": md(low, feat),
                "high_maxabs_on_constant": md(feat - low,
                                              torch.zeros_like(feat)),
                "weights_sum_maxdev": float((w.sum(1) - 1).abs().max()),
            }
    return out


R["AC3_dc_gain"] = ac3()


# ------------------------------------------------- weight_norm equivalence
def wn():
    torch.manual_seed(0)
    lg = torch.randn(4, 8, 16, 16) * 6
    a = blend_weights(lg, "softmax")
    b = blend_weights(lg, "expdiv")
    return {"max_abs_diff": md(a, b),
            "max_abs_diff_extreme_logits": md(
                blend_weights(lg * 20, "softmax"),
                blend_weights(lg * 20, "expdiv"))}


R["weight_norm_softmax_vs_expdiv"] = wn()


# ----------------------------------------------------- feat_size crash claim
def crash():
    out = {}
    for tag, (dim, hw, fs) in {
        "16x16_no_feat_size": (48, (16, 16), None),
        "16x16_with_feat_size": (48, (16, 16), 16),
        "17x9_no_feat_size": (48, (17, 9), None),
        "17x9_with_feat_size": (48, (17, 9), (17, 9)),
        "8x8_no_feat_size": (48, (8, 8), None),
        "8x8_with_feat_size": (48, (8, 8), 8),
    }.items():
        try:
            m = PAFB(dim=dim, mode="spatial", in_dim=3, feat_size=fs).eval()
            with torch.no_grad():
                m(torch.randn(1, dim, *hw), torch.randn(1, 3, *hw))
            out[tag] = "OK"
        except Exception as e:  # noqa: BLE001
            out[tag] = f"RAISED: {type(e).__name__}: {str(e)[:120]}"
    return out


R["feat_size_small_map_behaviour"] = crash()

print(json.dumps(R, indent=1, default=str))
