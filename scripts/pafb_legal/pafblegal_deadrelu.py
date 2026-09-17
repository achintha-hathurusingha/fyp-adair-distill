#!/usr/bin/env python
"""PAFB legalisation, part 3b: the dead-ReLU mechanism behind the zero grads.

`mining.rate` is  Conv2d(dim, hidden, 1, bias=False) -> ReLU -> Conv2d(hidden,
L, 1, bias=False), with hidden = max(1, dim // 8).  At dec3 (dim 24) that is
THREE hidden units and there is no bias anywhere on the path (mining.proj is
also bias=False).  If all three pre-activations are <= 0 for every sample then
BOTH convolutions receive EXACTLY zero gradient, in any precision.

This sweeps seeds and correlates deadness with the observed gradient.

Owned by the LEGALISER agent. Writes reports/pafblegal_deadrelu.json only.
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
from src.models.student_v3 import build_student_v3  # noqa: E402

CKPT = ("/home/minura/fyp-adair-distill/runs/s11_w24_kd/S11-W24-KD/"
        "S11-W24-KD_seed0_20260904_010017/best.pth")
SITES = ["dec1", "dec2", "dec3"]
FEAT_SIZES = {"dec1": 32, "dec2": 64, "dec3": 128}
OUT = Path("/home/minura/fyp-adair-distill/scripts/pafb_legal/pafblegal_deadrelu.json")
_CK = torch.load(CKPT, map_location="cpu", weights_only=False)
_CFG = _CK["config"]
R = {}


def build(seed, para1=1e-3, trained=False):
    arch = dict(_CFG.get("arch") or _CFG["model"])
    arch.update(pafb_stages=SITES, pafb_spatial=False, pafb_para1_init=para1,
                pafb_feat_sizes=FEAT_SIZES)
    torch.manual_seed(seed)
    m = build_student_v3(arch)
    if trained:
        m.load_state_dict(_CK["model"], strict=False)
    return m.train()


def probe(seed, trained=False, real=True):
    m = build(seed, trained=trained)
    if real:
        import numpy as np
        from PIL import Image
        ps = (sorted((REPO / "data/test/derain/rain100L/input").glob("*"))[:2]
              + sorted((REPO / "data/test/denoise/bsd68").glob("*"))[:2])
        xs = []
        for p in ps:
            a = torch.from_numpy(
                np.asarray(Image.open(p).convert("RGB")).astype("float32") / 255)
            xs.append(a.permute(2, 0, 1)[None, :, :128, :128])
        x = torch.cat(xs, 0)
    else:
        torch.manual_seed(1)
        x = torch.rand(4, 3, 128, 128)

    cap = {}

    def mk(s):
        def hook(mod, inp, o):
            cap[s] = inp[0].detach()
        return hook

    hs = [m.pafb[s].register_forward_hook(mk(s)) for s in SITES]
    m.zero_grad(set_to_none=True)
    out = m(x)
    (out.abs().mean()).backward()
    for h in hs:
        h.remove()

    row = {}
    for s in SITES:
        blk = m.pafb[s].block.mining
        with torch.no_grad():
            desc = F.adaptive_avg_pool2d(blk.proj(cap[s]), 1)
            pre = blk.rate[0](desc)
        g0 = float(blk.rate[0].weight.grad.abs().max())
        g2 = float(blk.rate[2].weight.grad.abs().max())
        row[s] = {"hidden": int(pre.shape[1]),
                  "all_units_dead": bool(float(pre.amax()) <= 0),
                  "n_units_alive": int((pre.amax(dim=0) > 0).sum()),
                  "grad_rate0": g0, "grad_rate2": g2,
                  "grad_exactly_zero": bool(g0 == 0.0 and g2 == 0.0),
                  "fp16_would_flush_to_zero":
                      bool(float(torch.tensor(g0, dtype=torch.float16)) == 0.0)}
    return row


for trained in (False, True):
    key = "trained_backbone" if trained else "random_init"
    rows = {}
    n_dead = {s: 0 for s in SITES}
    n_zero = {s: 0 for s in SITES}
    n_fp16 = {s: 0 for s in SITES}
    for seed in range(12):
        r = probe(seed, trained=trained)
        rows[f"seed{seed}"] = r
        for s in SITES:
            n_dead[s] += int(r[s]["all_units_dead"])
            n_zero[s] += int(r[s]["grad_exactly_zero"])
            n_fp16[s] += int(r[s]["fp16_would_flush_to_zero"])
    R[key] = {"per_seed": rows,
              "n_seeds": 12,
              "n_seeds_all_hidden_units_dead": n_dead,
              "n_seeds_grad_exactly_zero": n_zero,
              "n_seeds_fp32_grad_below_fp16_min_subnormal": n_fp16}

R["note"] = (
    "hidden units per site: dec1 dim96 -> 12, dec2 dim48 -> 6, dec3 dim24 -> 3. "
    "No bias on mining.proj, rate.0 or rate.2, so a site whose hidden units are "
    "all <= 0 has EXACTLY zero gradient on both rate convs, in any precision. "
    "fp16 min positive subnormal is 5.96e-8; under the arm's amp:true a "
    "gradient smaller than that flushes to zero in the fp16 backward unless "
    "GradScaler lifts it.")

OUT.write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
print("\nwrote", OUT)
