#!/usr/bin/env python
"""PAFB legalisation: per-substitution behavioural diff, on REAL decoder features.

Owned by the LEGALISER agent. Every file this writes is prefixed `pafblegal_`.

What it measures
----------------
Builds the ORIGINAL pafb.py (from /tmp/pafblegal_pafb_ORIGINAL.py, the pre-edit
copy) and the NEW one under the same seed, so their state_dicts are bitwise
equal, then runs both on the ACTUAL decoder features the S11-W24-KD checkpoint
produces at the three insertion sites for real rain100L / bsd68 / sots images.

Variants (all parameter-identical):
    ORIG              softmax, .expand() global branch, ReduceMax gates
    NEW/softmax/maxpool   expand deleted + MaxPool-lowered maxima   (claim: EXACT)
    NEW/softmax/mean      expand deleted + mean-only gates          (approximation)
    NEW/signorm/maxpool   + sigmoid-normalised blend  <-- the new DEFAULT
    NEW/signorm/mean      both approximations
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = Path("/home/minura/fyp-adair-distill")
sys.path.insert(0, str(REPO))

import src.models  # noqa: E402,F401  (needed so the relative imports resolve)
from src.models.pafb import PAFB as PAFB_NEW  # noqa: E402
from src.models.student_v3 import build_student_v3  # noqa: E402

# ---- load the pre-edit pafb.py as src.models.pafb_ORIGINAL_pafblegal ----------
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "src.models.pafb_ORIGINAL_pafblegal", "/home/minura/fyp-adair-distill/scripts/pafb_legal/pafblegal_pafb_PRE_EDIT.py.txt")
_orig = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _orig
_spec.loader.exec_module(_orig)
PAFB_ORIG = _orig.PAFB

CKPT = ("/home/minura/fyp-adair-distill/runs/s11_w24_kd/S11-W24-KD/"
        "S11-W24-KD_seed0_20260904_010017/best.pth")
SITES = ["dec1", "dec2", "dec3"]
FEAT_SIZES = {"dec1": 32, "dec2": 64, "dec3": 128}
OUT = Path("/home/minura/fyp-adair-distill/scripts/pafb_legal/pafblegal_equiv.json")
R = {}


def md(a, b):
    return float((a - b).abs().max())


def rrms(a, b):
    return float(((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()))


def relmax(a, b):
    """max |a-b| / (|b| + eps) over elements where |b| is above its own median."""
    d = (a - b).abs()
    m = b.abs()
    thr = m.median()
    sel = m > thr
    if sel.sum() == 0:
        return float("nan")
    return float((d[sel] / m[sel]).max())


# ---------------------------------------------------------------- real feats
def real_features():
    import numpy as np
    from PIL import Image

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    _cfg = ck["config"]
    arch = dict(_cfg.get("arch") or _cfg["model"])
    arch.update(pafb_stages=SITES, pafb_spatial=False, pafb_para1_init=0.0,
                pafb_feat_sizes=FEAT_SIZES)
    model = build_student_v3(arch).eval()
    sd = ck["model"]
    _e = ck.get("ema")
    if isinstance(_e, dict) and set(_e) & set(sd):
        sd = _e
    if isinstance(sd, dict) and "shadow" in sd:
        sd = sd["shadow"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    R["ckpt_load"] = {
        "missing_all_pafb": all(k.startswith("pafb.") for k in missing),
        "n_missing": len(missing), "n_unexpected": len(unexpected),
        "unexpected_sample": list(unexpected)[:5]}

    grabs = {s: [] for s in SITES}

    def mk(s):
        def hook(mod, inp, out):
            grabs[s].append(inp[0].detach().clone())
        return hook

    hs = [model.pafb[s].register_forward_hook(mk(s)) for s in SITES]

    root = REPO / "data/test"
    paths = []
    paths += sorted((root / "derain/rain100L/input").glob("*"))[:3]
    paths += sorted((root / "denoise/bsd68").glob("*"))[:3]
    for cand in ["dehaze/sots_clean/input", "dehaze/sots/input",
                 "dehaze/SOTS/input"]:
        g = sorted((root / cand).glob("*"))[:3]
        if g:
            paths += g
            break
    R["images"] = [str(p) for p in paths]
    with torch.no_grad():
        for p in paths:
            im = Image.open(p).convert("RGB")
            a = torch.from_numpy(np.asarray(im).astype("float32") / 255.0)
            a = a.permute(2, 0, 1)[None]
            a = a[:, :, :128, :128]
            if a.shape[-1] < 128 or a.shape[-2] < 128:
                a = F.interpolate(a, size=(128, 128), mode="bilinear",
                                  align_corners=False)
            model(a)
    for h in hs:
        h.remove()
    feats = {s: torch.cat(grabs[s], 0) for s in SITES}
    R["feat_shapes"] = {s: list(v.shape) for s, v in feats.items()}
    R["feat_stats"] = {s: {"mean": float(v.mean()), "std": float(v.std()),
                           "absmax": float(v.abs().max())}
                       for s, v in feats.items()}
    return feats, {s: model.pafb[s].dim for s in SITES}


FEATS, DIMS = real_features()


def build(kind, dim, size, para1, norm=None, gred=None, seed=42, in_dim=None):
    torch.manual_seed(seed)
    if kind == "orig":
        return PAFB_ORIG(dim=dim, mode="scalar", mining="pooling", num_levels=5,
                         in_dim=in_dim, feat_size=size, para1_init=para1,
                         weight_norm="softmax").eval()
    return PAFB_NEW(dim=dim, mode="scalar", mining="pooling", num_levels=5,
                    in_dim=in_dim, feat_size=size, para1_init=para1,
                    weight_norm=norm, gate_reduce=gred).eval()


VARIANTS = [("softmax_maxpool", "softmax", "maxpool"),
            ("softmax_mean", "softmax", "mean"),
            ("signorm_maxpool", "signorm", "maxpool"),
            ("signorm_mean", "signorm", "mean")]

# ------------------------------------------------- A. per-substitution diffs
R["per_site"] = {}
for s in SITES:
    dim, size = DIMS[s], FEAT_SIZES[s]
    x = FEATS[s]
    site = {"dim": dim, "feat_size": size, "n_inputs": int(x.shape[0])}
    o1 = build("orig", dim, size, 1.0)
    with torch.no_grad():
        yo, bo = o1(x, return_bands=True)
    site["orig_params"] = sum(p.numel() for p in o1.parameters())
    site["orig_weight_sum_dev"] = float(
        (bo["level_weights"].sum(1) - 1).abs().max())
    for tag, norm, gred in VARIANTS:
        n1 = build("new", dim, size, 1.0, norm, gred)
        # state_dicts must be bitwise equal for the comparison to be one-variable
        sd_diff = max(float((a - b).abs().max())
                      for a, b in zip(o1.state_dict().values(),
                                      n1.state_dict().values()))
        with torch.no_grad():
            yn, bn = n1(x, return_bands=True)
        e = {"state_dict_maxdiff": sd_diff,
             "params": sum(p.numel() for p in n1.parameters()),
             "out_p1_maxabs": md(yn, yo), "out_p1_relrms": rrms(yn, yo),
             "out_p1_relmax": relmax(yn, yo),
             "low_maxabs": md(bn["low"], bo["low"]),
             "low_relrms": rrms(bn["low"], bo["low"]),
             "high_maxabs": md(bn["high"], bo["high"]),
             "w_maxabs": md(bn["level_weights"], bo["level_weights"]),
             "w_sum_dev": float((bn["level_weights"].sum(1) - 1).abs().max()),
             "recon_low_plus_high_vs_feat": None}
        # low + high == feat, to floating point
        with torch.no_grad():
            feat = n1.block.mining.proj(x)
        e["recon_low_plus_high_vs_feat"] = md(bn["low"] + bn["high"], feat)
        # what training actually sees at the arm's para1_init
        n2 = build("new", dim, size, 1.0e-3, norm, gred)
        o2 = build("orig", dim, size, 1.0e-3)
        with torch.no_grad():
            e["out_p1e-3_maxabs"] = md(n2(x), o2(x))
            e["out_p1e-3_relrms"] = rrms(n2(x), o2(x))
        site[tag] = e
    R["per_site"][s] = site

# ------------------------------------------------------- B. invariants
inv = {}
for s in SITES:
    dim, size = DIMS[s], FEAT_SIZES[s]
    x = FEATS[s]
    d = {}
    for tag, norm, gred in VARIANTS:
        m0 = build("new", dim, size, 0.0, norm, gred)
        with torch.no_grad():
            d[f"{tag}_identity_at_init_maxabs"] = md(m0(x), x)
    inv[s] = d
R["identity_at_init"] = inv

# ------------------------------------------------ C. mode separation, para1=1
# Reproduces the verifier's AC6 with the in_dim=3 / ref signature, at para1=1.0.
def ac6(norm, gred):
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 64, 64)
    ref = torch.randn(2, 3, 64, 64)
    P = 1.0

    def bld(mode, seed=42):
        torch.manual_seed(seed)
        return PAFB_NEW(dim=48, mode=mode, mining="pooling", num_levels=5,
                        in_dim=3, feat_size=64, para1_init=P,
                        weight_norm=norm, gate_reduce=gred).eval()

    sc, sp = bld("scalar"), bld("spatial")
    with torch.no_grad():
        ys, yp = sc(x, ref), sp(x, ref)
    out["A_random_modes_DIFFER_maxabs"] = md(ys, yp)
    out["A_relative_rms"] = rrms(yp, ys)

    p2 = bld("spatial")
    p2.block.mining.pafb_spatial = False
    with torch.no_grad():
        out["B_flip_one_flag_equals_scalar_maxabs"] = md(ys, p2(x, ref))

    s3, p3 = bld("scalar"), bld("spatial")
    c = torch.randn(2, 3, 1, 1).expand(2, 3, 64, 64).contiguous()
    with torch.no_grad():
        out["C_constant_cutoff_modes_AGREE_maxabs"] = md(s3(x, c), p3(x, c))
        _, bd = p3(x, c, return_bands=True)
    out["C_spatial_weightmap_spatial_std"] = float(
        bd["level_weights"].std(dim=(-2, -1)).max())
    out["C_weight_sum_dev"] = float((bd["level_weights"].sum(1) - 1).abs().max())

    s4, p4 = bld("scalar"), bld("spatial")
    z = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        out["D_zero_input_modes_agree_maxabs"] = md(s4(x, z), p4(x, z))

    s5 = bld("scalar")
    s5.block.para1.data.zero_()
    with torch.no_grad():
        out["E_identity_at_para1_zero_maxabs"] = md(s5(x, ref), x)

    out["F_param_count_scalar"] = sum(p.numel() for p in bld("scalar").parameters())
    out["F_param_count_spatial"] = sum(p.numel() for p in bld("spatial").parameters())
    return out


R["mode_separation"] = {f"{n}_{g}": ac6(n, g) for _, n, g in VARIANTS}

# --------------------------------------- D. the blend-weight functions alone
def weight_probe():
    torch.manual_seed(7)
    out = {}
    for scale, name in [(0.1, "s0.1"), (1.0, "s1"), (3.0, "s3"), (10.0, "s10")]:
        lg = torch.randn(4096, 8, 1, 1) * scale
        sm = _orig.blend_weights(lg, "softmax")
        import src.models.pafb as newp
        sn = newp.blend_weights(lg, "signorm")
        out[name] = {
            "logit_std": float(lg.std()),
            "max_abs_weight_diff": md(sn, sm),
            "mean_abs_weight_diff": float((sn - sm).abs().mean()),
            "mean_total_variation": float((sn - sm).abs().sum(1).mean() / 2),
            "softmax_entropy_bits": float(
                (-sm * sm.clamp_min(1e-12).log2()).sum(1).mean()),
            "signorm_entropy_bits": float(
                (-sn * sn.clamp_min(1e-12).log2()).sum(1).mean()),
            "softmax_max_weight_mean": float(sm.max(1).values.mean()),
            "signorm_max_weight_mean": float(sn.max(1).values.mean()),
            "softmax_sum_dev": float((sm.sum(1) - 1).abs().max()),
            "signorm_sum_dev": float((sn.sum(1) - 1).abs().max()),
            "signorm_min_weight": float(sn.min()),
        }
    # shift invariance: softmax(l + c) == softmax(l); signorm does NOT
    lg = torch.randn(1024, 8, 1, 1)
    import src.models.pafb as newp
    for c in (1.0, 3.0):
        out[f"shift_{c}"] = {
            "softmax_shift_maxdiff": md(_orig.blend_weights(lg + c, "softmax"),
                                        _orig.blend_weights(lg, "softmax")),
            "signorm_shift_maxdiff": md(newp.blend_weights(lg + c, "signorm"),
                                        newp.blend_weights(lg, "signorm"))}
    return out


R["blend_weight_functions"] = weight_probe()

# ------------------------------- E. the weights the REAL head actually emits
def real_weights():
    out = {}
    import src.models.pafb as newp
    for s in SITES:
        dim, size = DIMS[s], FEAT_SIZES[s]
        m = build("new", dim, size, 1.0, "signorm", "maxpool")
        with torch.no_grad():
            feat = m.block.mining.proj(FEATS[s])
            lg = m.block.mining.rate(F.adaptive_avg_pool2d(feat, 1))
            sm = _orig.blend_weights(lg, "softmax")
            sn = newp.blend_weights(lg, "signorm")
        out[s] = {"logit_std": float(lg.std()),
                  "logit_absmax": float(lg.abs().max()),
                  "softmax_w_mean": [round(v, 6) for v in
                                     sm.mean(0).flatten().tolist()],
                  "signorm_w_mean": [round(v, 6) for v in
                                     sn.mean(0).flatten().tolist()],
                  "max_abs_w_diff": md(sn, sm),
                  "mean_total_variation": float((sn - sm).abs().sum(1).mean() / 2)}
    return out


R["real_head_weights"] = real_weights()

OUT.write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
print("\nwrote", OUT)
