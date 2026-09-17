#!/usr/bin/env python
"""PAFB legalisation, part 3: the two zero-gradient parameters at dec3.

Question: are `pafb.dec3.block.mining.rate.{0,2}.weight` DISCONNECTED from the
loss, or merely UNDERFLOWING to 0 in fp32?

Three hypotheses, each with a discriminating test:

  H1 disconnected      autograd.grad(..., allow_unused=True) returns None.
  H2 fp32 underflow    the same backward in float64 gives a tiny nonzero value,
                       and scaling the loss by 1e12 makes the fp32 value
                       nonzero too.
  H3 dead ReLU         `rate` is Conv(dim -> hidden, bias=False) -> ReLU ->
                       Conv(hidden -> L, bias=False) with hidden = dim//8 = 3
                       at dec3. If every one of those 3 pre-activations is <= 0
                       for every sample, BOTH convolutions get EXACTLY zero
                       gradient, in any precision, permanently -- there is no
                       bias to move the unit back. That is a structural bug,
                       not a numerical one, and it would not be fixed by a
                       larger para1.

Owned by the LEGALISER agent. Writes reports/pafblegal_grad.json only.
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
from src.models.pafb import PAFB  # noqa: E402
from src.models.student_v3 import build_student_v3  # noqa: E402

CKPT = ("/home/minura/fyp-adair-distill/runs/s11_w24_kd/S11-W24-KD/"
        "S11-W24-KD_seed0_20260904_010017/best.pth")
SITES = ["dec1", "dec2", "dec3"]
FEAT_SIZES = {"dec1": 32, "dec2": 64, "dec3": 128}
OUT = Path("/home/minura/fyp-adair-distill/scripts/pafb_legal/pafblegal_grad.json")
R = {}
WATCH = [f"pafb.{s}.block.mining.rate.{i}.weight" for s in SITES for i in (0, 2)]


def make(para1, spatial=False, dtype=torch.float32, seed=0, trained=False):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch = dict(cfg.get("arch") or cfg["model"])
    arch.update(pafb_stages=SITES, pafb_spatial=spatial,
                pafb_para1_init=para1, pafb_feat_sizes=FEAT_SIZES)
    torch.manual_seed(seed)
    m = build_student_v3(arch)
    if trained:
        m.load_state_dict(ck["model"], strict=False)
    return m.to(dtype).train()


def grads(model, scale=1.0, dtype=torch.float32, seed=1):
    torch.manual_seed(seed)
    x = torch.rand(2, 3, 128, 128, dtype=dtype)
    t = torch.rand(2, 3, 128, 128, dtype=dtype)
    model.zero_grad(set_to_none=True)
    loss = (model(x) - t).abs().mean() * scale
    loss.backward()
    g = {}
    for n, p in model.named_parameters():
        if n in WATCH:
            g[n] = (None if p.grad is None else float(p.grad.abs().max()))
    return g, float(loss)


# --------------------------------------------- reproduce the reported finding
R["H0_reproduce_fp32_para1_1e-3_scalar"] = grads(make(1e-3))[0]
R["H0_reproduce_fp32_para1_1e-3_spatial"] = grads(make(1e-3, spatial=True))[0]
R["H0_reproduce_fp32_para1_1e-3_scalar_TRAINED_BACKBONE"] = grads(
    make(1e-3, trained=True))[0]

# --------------------------------------------- H1: is it actually connected?
def connectivity(para1=1e-3):
    m = make(para1)
    torch.manual_seed(1)
    x = torch.rand(2, 3, 128, 128)
    out = m(x)
    named = dict(m.named_parameters())
    ps = [named[n] for n in WATCH]
    gs = torch.autograd.grad(out.abs().mean(), ps, allow_unused=True,
                             retain_graph=True)
    return {n: ("DISCONNECTED (grad is None)" if g is None
                else f"connected, max|g|={float(g.abs().max()):.6e}")
            for n, g in zip(WATCH, gs)}


R["H1_autograd_allow_unused"] = connectivity()

# --------------------------------------------- H2: precision / loss scaling
R["H2_float64_para1_1e-3"] = grads(make(1e-3, dtype=torch.float64),
                                   dtype=torch.float64)[0]
R["H2_fp32_loss_scaled_1e12"] = grads(make(1e-3), scale=1e12)[0]
R["H2_fp32_para1_1.0"] = grads(make(1.0))[0]
R["H2_fp32_para1_0.1"] = grads(make(0.1))[0]
R["H2_fp32_para1_1e-2"] = grads(make(1e-2))[0]

# --------------------------------------------- H3: is the ReLU dead?
def relu_health(trained=False, seeds=(0, 1, 2)):
    out = {}
    for seed in seeds:
        m = make(1e-3, seed=seed, trained=trained)
        torch.manual_seed(1)
        x = torch.rand(4, 3, 128, 128)
        cap = {}

        def mk(s):
            def hook(mod, inp, o):
                cap[s] = (inp[0].detach(), o.detach())
            return hook

        hs = [m.pafb[s].register_forward_hook(mk(s)) for s in SITES]
        with torch.no_grad():
            m(x)
        for h in hs:
            h.remove()
        d = {}
        for s in SITES:
            blk = m.pafb[s].block.mining
            feat_in = cap[s][0]
            with torch.no_grad():
                feat = blk.proj(feat_in)
                desc = F.adaptive_avg_pool2d(feat, 1)
                pre = blk.rate[0](desc)              # (B, hidden, 1, 1)
                post = torch.relu(pre)
            d[s] = {"hidden_units": int(pre.shape[1]),
                    "pre_relu_frac_positive": float((pre > 0).float().mean()),
                    "pre_relu_min": float(pre.min()),
                    "pre_relu_max": float(pre.max()),
                    "post_relu_all_zero": bool(float(post.abs().max()) == 0.0),
                    "n_units_positive_for_any_sample":
                        int((pre.amax(dim=0) > 0).sum()),
                    "descriptor_absmax": float(desc.abs().max())}
        out[f"seed{seed}"] = d
    return out


R["H3_relu_health_random_init"] = relu_health(False)
R["H3_relu_health_trained_backbone"] = relu_health(True)


# ------------------------------- magnitude budget along the chain, per site
def chain(para1=1e-3):
    m = make(para1)
    torch.manual_seed(1)
    x = torch.rand(2, 3, 128, 128)
    cap = {}

    def mk(s):
        def hook(mod, inp, o):
            cap[s] = inp[0].detach()
        return hook

    hs = [m.pafb[s].register_forward_hook(mk(s)) for s in SITES]
    with torch.no_grad():
        m(x)
    for h in hs:
        h.remove()
    out = {}
    for s in SITES:
        blk = m.pafb[s].block.mining
        with torch.no_grad():
            feat = blk.proj(cap[s])
            br = blk.branches(feat)
            full = [b if b.shape[-1] == feat.shape[-1]
                    else b.expand_as(feat) for b in br]
            st = torch.stack(full, 0)
        out[s] = {
            "feat_std": float(feat.std()),
            "branch_spread_std_over_branches": float(st.std(dim=0).mean()),
            "branch_spread_relative": float(st.std(dim=0).mean()
                                            / (feat.std() + 1e-12)),
            "branch_max_pairwise_absdiff": float(
                (st.amax(0) - st.amin(0)).abs().max())}
    return out


R["chain_branch_spread"] = chain()

# ------------------------------- standalone block, for comparison with the verifier
def standalone():
    out = {}
    for dim, size, tag in ((96, 32, "dec1-like"), (48, 64, "dec2-like"),
                           (24, 128, "dec3-like")):
        for p1 in (1e-3, 1.0):
            torch.manual_seed(42)
            b = PAFB(dim=dim, mode="scalar", mining="pooling", num_levels=5,
                     feat_size=size, para1_init=p1)
            torch.manual_seed(3)
            x = torch.randn(2, dim, size, size)
            b.zero_grad()
            b(x).pow(2).mean().backward()
            g = {n: float(p.grad.abs().max())
                 for n, p in b.named_parameters() if "rate" in n}
            out[f"{tag}_para1={p1}"] = g
    return out


R["standalone_rate_grads"] = standalone()

OUT.write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
print("\nwrote", OUT)
