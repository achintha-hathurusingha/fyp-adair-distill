#!/usr/bin/env python
"""PAFB legalisation, part 2: transfer functions, effective sigma, DC gain,
mode separation done correctly, and the reachability of the blend simplex.

Owned by the LEGALISER agent.  Writes reports/pafblegal_transfer.json only.
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = Path("/home/minura/fyp-adair-distill")
sys.path.insert(0, str(REPO))
import src.models  # noqa: E402,F401
import src.models.pafb as newp  # noqa: E402
from src.models.pafb import PAFB  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "src.models.pafb_ORIGINAL_pafblegal", "/home/minura/fyp-adair-distill/scripts/pafb_legal/pafblegal_pafb_PRE_EDIT.py.txt")
_orig = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _orig
_spec.loader.exec_module(_orig)

OUT = Path("/home/minura/fyp-adair-distill/scripts/pafb_legal/pafblegal_transfer.json")
R = {}
N, C, S = 24, 4, 128


def md(a, b):
    return float((a - b).abs().max())


# ---------------------------------------------------------- transfer of a bank
def branch_transfers(bank, seed=1234):
    """H_k(fx,fy) = E[Y_k X*] / E[|X|^2], per branch, over white-noise draws."""
    g = torch.Generator().manual_seed(seed)
    num = None
    den = None
    outs = None
    with torch.no_grad():
        for _ in range(N):
            x = torch.randn(1, C, S, S, generator=g)
            bs = bank(x)
            X = torch.fft.fft2(x)
            if num is None:
                num = [torch.zeros(S, S, dtype=torch.cfloat) for _ in bs]
                den = torch.zeros(S, S)
                outs = len(bs)
            den = den + (X.abs() ** 2).sum(dim=(0, 1))
            for k, b in enumerate(bs):
                if b.shape[-1] != S:          # the (B,C,1,1) global branch
                    b = b.expand(-1, -1, S, S)
                Y = torch.fft.fft2(b)
                num[k] = num[k] + (Y * X.conj()).sum(dim=(0, 1))
    return [n / den for n in num], outs


def freq_grid(s=S):
    f = torch.fft.fftfreq(s)
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    return (fx ** 2 + fy ** 2)


F2 = freq_grid()


def fit_sigma(H):
    """Golden-section fit of |H| to exp(-2 pi^2 sigma^2 f^2) over the plane."""
    mag = H.abs()

    def cost(s):
        model = torch.exp(-2 * math.pi ** 2 * s * s * F2)
        return float(((mag - model) ** 2).mean())

    lo, hi = 1e-3, 60.0
    gr = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(90):
        if cost(c) < cost(d):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    s = (a + b) / 2
    model = torch.exp(-2 * math.pi ** 2 * s * s * F2)
    resid = float(((mag - model) ** 2).mean() ** 0.5)
    return s, resid


def f6db(H):
    """Lowest radial frequency at which |H| falls to 0.5."""
    mag = H.abs()
    f = torch.fft.fftfreq(S)
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    r = (fx ** 2 + fy ** 2).sqrt()
    order = torch.argsort(r.flatten())
    rm, mm = r.flatten()[order], mag.flatten()[order]
    below = (mm < 0.5).nonzero()
    return float(rm[below[0, 0]]) if len(below) else float("nan")


# ---- the bank is provably unchanged, but measure both anyway ----------------
torch.manual_seed(42)
m_new = PAFB(dim=C, mode="scalar", mining="pooling", num_levels=5,
             feat_size=S, weight_norm="signorm", gate_reduce="maxpool").eval()
torch.manual_seed(42)
m_old = _orig.PAFB(dim=C, mode="scalar", mining="pooling", num_levels=5,
                   feat_size=S, weight_norm="softmax").eval()

Hn, nb = branch_transfers(m_new.block.mining.branches)
Ho, _ = branch_transfers(m_old.block.mining.branches)

R["n_branches"] = nb
R["per_branch"] = []
for k in range(nb):
    s_n, res_n = fit_sigma(Hn[k])
    s_o, res_o = fit_sigma(Ho[k])
    R["per_branch"].append({
        "branch": k,
        "sigma_NEW": round(s_n, 4), "sigma_ORIG": round(s_o, 4),
        "sigma_delta": round(s_n - s_o, 8),
        "gauss_fit_rms_resid": round(res_n, 5),
        "f6db": round(f6db(Hn[k]), 5),
        "DC_gain_NEW": round(float(Hn[k][0, 0].real), 9),
        "DC_gain_ORIG": round(float(Ho[k][0, 0].real), 9),
        "H_max_abs_diff_NEW_vs_ORIG": float((Hn[k] - Ho[k]).abs().max())})

R["branch_transfer_max_abs_diff_over_all_branches"] = max(
    float((Hn[k] - Ho[k]).abs().max()) for k in range(nb))


# ------------------------------------- composite filter under the two norms
def composite(w, H):
    out = torch.zeros_like(H[0])
    for k in range(len(H)):
        out = out + float(w[k]) * H[k]
    return out


def compare_norms(logits, tag):
    sm = _orig.blend_weights(logits, "softmax").flatten()
    sn = newp.blend_weights(logits, "signorm").flatten()
    Hs, Hg = composite(sm, Hn), composite(sn, Hn)
    ss, _ = fit_sigma(Hs)
    sg, _ = fit_sigma(Hg)
    return {"tag": tag,
            "softmax_w": [round(float(v), 5) for v in sm],
            "signorm_w": [round(float(v), 5) for v in sn],
            "softmax_sigma_eff": round(ss, 4),
            "signorm_sigma_eff": round(sg, 4),
            "sigma_eff_delta": round(sg - ss, 4),
            "softmax_f6db": round(f6db(Hs), 5),
            "signorm_f6db": round(f6db(Hg), 5),
            "softmax_DC_gain": round(float(Hs[0, 0].real), 9),
            "signorm_DC_gain": round(float(Hg[0, 0].real), 9),
            "max_abs_H_diff": float((Hg - Hs).abs().max()),
            "mean_abs_H_diff": float((Hg - Hs).abs().mean())}


torch.manual_seed(3)
cases = []
# (a) what an UNTRAINED / trained-baseline head actually emits: tiny logits
cases.append(compare_norms(torch.randn(1, nb, 1, 1) * 0.1, "logits sd 0.10 (as measured on the trained baseline's features)"))
cases.append(compare_norms(torch.randn(1, nb, 1, 1) * 1.0, "logits sd 1.0"))
cases.append(compare_norms(torch.randn(1, nb, 1, 1) * 3.0, "logits sd 3.0"))
cases.append(compare_norms(torch.randn(1, nb, 1, 1) * 10.0, "logits sd 10.0"))
# (b) a head that has learned to SELECT one branch: one-hot-ish logits
for k in (0, 2, 4, 6, 7):
    lg = torch.full((1, nb, 1, 1), -5.0)
    lg[0, k] = 5.0
    cases.append(compare_norms(lg, f"select branch {k} (+5 / -5)"))
R["composite"] = cases

# reachable range of the effective sigma, per norm, by sweeping a selector
def sweep(norm, amp):
    out = []
    for k in range(nb):
        lg = torch.full((1, nb, 1, 1), -amp)
        lg[0, k] = amp
        w = (_orig.blend_weights(lg, "softmax") if norm == "softmax"
             else newp.blend_weights(lg, "signorm")).flatten()
        s, _ = fit_sigma(composite(w, Hn))
        out.append(round(s, 4))
    return out


R["sigma_reachable_by_selection"] = {
    f"{n}_amp{a}": sweep(n, a)
    for n in ("softmax", "signorm") for a in (2.0, 5.0, 10.0)}


# ------------------------------------------- can signorm reach any simplex pt?
def reachability():
    torch.manual_seed(11)
    tgt = torch.distributions.Dirichlet(torch.ones(nb) * 0.4).sample((512,))
    t = 0.5 / tgt.max(dim=1, keepdim=True).values
    p = (t * tgt).clamp(1e-6, 1 - 1e-6)
    lg = torch.log(p / (1 - p))[:, :, None, None]
    got = newp.blend_weights(lg, "signorm")[:, :, 0, 0]
    return {"n": int(tgt.shape[0]),
            "max_abs_error_reconstructing_target_weights": md(got, tgt),
            "target_min_weight": float(tgt.min()),
            "note": ("signorm reaches the whole open simplex: given any target "
                     "w, l_k = logit(t*w_k) with t = 0.5/max(w) reproduces it. "
                     "Expressiveness is identical to softmax; only the "
                     "parameterisation (and hence the gradient geometry and the "
                     "shift-invariance) differs.")}


R["signorm_reachability"] = reachability()


# ---------------------------- mode separation, with the proj padding fixed
def ac6(norm, gred):
    """Verifier AC6 at para1=1.0. The `proj` padding is switched to replicate
    first: with zero padding a spatially CONSTANT ref is not constant after a
    3x3 conv at the border, so the spatial weight map varies there and the two
    modes legitimately differ. The verifier's own script does the same."""
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 64, 64)
    ref = torch.randn(2, 3, 64, 64)

    def bld(mode):
        torch.manual_seed(42)
        return PAFB(dim=48, mode=mode, mining="pooling", num_levels=5, in_dim=3,
                    feat_size=64, para1_init=1.0, weight_norm=norm,
                    gate_reduce=gred).eval()

    sc, sp = bld("scalar"), bld("spatial")
    with torch.no_grad():
        ys, yp = sc(x, ref), sp(x, ref)
    out["A_random_modes_DIFFER_maxabs"] = md(ys, yp)
    out["A_relative_rms"] = float(
        ((yp - ys).pow(2).mean().sqrt() / ys.pow(2).mean().sqrt()))

    p2 = bld("spatial")
    p2.block.mining.pafb_spatial = False
    with torch.no_grad():
        out["B_flip_one_flag_equals_scalar_maxabs"] = md(ys, p2(x, ref))

    s3, p3 = bld("scalar"), bld("spatial")
    for m in (s3, p3):
        m.block.mining.proj.padding_mode = "replicate"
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

    # stage-1 reconstruction, the RAW bands (return_bands gives the GATED ones)
    for mode in ("scalar", "spatial"):
        m = bld(mode)
        with torch.no_grad():
            xr = F.interpolate(ref, size=(64, 64), mode="bilinear",
                               align_corners=False)
            feat = m.block.mining.proj(xr)
            low, high, w = m.block.mining(xr)
        out[f"E_{mode}_raw_low_plus_high_minus_feat_maxabs"] = md(low + high, feat)
        out[f"E_{mode}_raw_weight_sum_dev"] = float((w.sum(1) - 1).abs().max())
        out[f"E_{mode}_low_is_full_res"] = list(low.shape)
    return out


R["mode_separation_fixed"] = {
    f"{n}_{g}": ac6(n, g)
    for n, g in (("signorm", "maxpool"), ("softmax", "maxpool"),
                 ("signorm", "mean"))}

# the ORIGINAL, same test, so the two are comparable
def ac6_orig():
    out = {}
    torch.manual_seed(0)
    x = torch.randn(2, 48, 64, 64)
    ref = torch.randn(2, 3, 64, 64)

    def bld(mode):
        torch.manual_seed(42)
        return _orig.PAFB(dim=48, mode=mode, mining="pooling", num_levels=5,
                          in_dim=3, feat_size=64, para1_init=1.0,
                          weight_norm="softmax").eval()

    sc, sp = bld("scalar"), bld("spatial")
    with torch.no_grad():
        ys, yp = sc(x, ref), sp(x, ref)
    out["A_random_modes_DIFFER_maxabs"] = md(ys, yp)
    s3, p3 = bld("scalar"), bld("spatial")
    for m in (s3, p3):
        m.block.mining.proj.padding_mode = "replicate"
    c = torch.randn(2, 3, 1, 1).expand(2, 3, 64, 64).contiguous()
    with torch.no_grad():
        out["C_constant_cutoff_modes_AGREE_maxabs"] = md(s3(x, c), p3(x, c))
    return out


R["mode_separation_ORIGINAL"] = ac6_orig()

OUT.write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
print("\nwrote", OUT)
