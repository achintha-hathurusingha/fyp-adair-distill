"""CPU learning-speed proxy for the BLOCK question (diagnosis of BGBlock vs NAFBlock, and HaarShrinkBlock).

Tiny 3-level U-Net (w16, enc [2,2], mid 2, dec [2,2] = 10 blocks), joint denoise sigma25 + derain (Rain100L
train), 64x64 patches, batch 8 (4+4), AdamW 1e-3 (betas .9/.9, wd 1e-4), cosine, warmup 100, grad-clip 1, L1.
Eval: 32 BSD68 center crops 128 (fixed noise) and 32 Rain100L-test center crops 128. Same seed / data order
for every arm. This is a SIGNAL test (small, short), not a benchmark.

usage: python block_proxy.py ARM [ARM ...]  --iters 3000   -> block_proxy_<ARM>.json
"""
from __future__ import annotations

import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.models.nafnet import NAFBlock  # noqa: E402
from src.models.fieldlayer import BGBlock  # noqa: E402
from src.models.norms import build_norm  # noqa: E402
from block import HaarShrinkBlock  # noqa: E402

import os; torch.set_num_threads(int(os.environ.get("NT", "8")))
D = REPO / "data"


# ------------------------------------------------------------------ BGBlock ablations (diagnosis)
class BGVar(nn.Module):
    """BGBlock with one factor changed at a time. gate='sigmoid' + sca=False == BGBlock exactly."""
    def __init__(self, c, nt, gate="sigmoid", sca=False, k=7):
        super().__init__()
        self.gate, self.use_sca = gate, sca
        self.norm1, self.norm2 = build_norm(nt, c, clamp_bound=8.0), build_norm(nt, c, clamp_bound=8.0)
        self.v, self.g, self.o = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.fa, self.fg, self.fo = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        if sca:
            self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1)); self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def _g(self, t):
        return torch.sigmoid(t) if self.gate == "sigmoid" else t

    def forward(self, x):
        n = self.norm1(x)
        y = self.dw(self.v(n)) * self._g(self.g(n))
        if self.use_sca:
            y = y * self.sca(y)
        x = x + self.beta * self.o(y)
        z = self.norm2(x)
        return x + self.gamma * self.fo(self.fa(z) * self._g(self.fg(z)))


def policy(name, level):
    if name == "s11":                      # StudentV3: affine+clip8 at full res, LN at 1/2 and below
        return "affine_clamp" if level == 0 else "layernorm2d"
    if name == "flv2":                     # FL-V2: affine+clip8 at full and 1/2 res, LN from 1/4
        return "affine_clamp" if level < 2 else "layernorm2d"
    return "affine_clamp"                  # "free"


ARMS = {
    "NAF":        lambda c, l: NAFBlock(c, norm_type=policy("s11", l), clamp_bound=8.0),
    "NAF-SIG":    lambda c, l: NAFBlock(c, norm_type=policy("s11", l), clamp_bound=8.0, gate_type="sigmoid"),
    "BG":         lambda c, l: BGBlock(c, norm_type=policy("flv2", l)),
    "BG-S11N":    lambda c, l: BGVar(c, policy("s11", l)),
    "BG-SCA":     lambda c, l: BGVar(c, policy("flv2", l), sca=True),
    "BG-BIL":     lambda c, l: BGVar(c, policy("flv2", l), gate="simple"),
    "HSB":        lambda c, l: HaarShrinkBlock(c, l),
    "HSB-FREE":   lambda c, l: HaarShrinkBlock(c, l, norm="free"),
    "HSB-SQ":     lambda c, l: HaarShrinkBlock(c, l, energy="square"),
    "HSB-SHIFT":  lambda c, l, _n=[0]: (_n.__setitem__(0, _n[0] + 1), HaarShrinkBlock(c, l, shift=_n[0] % 2 == 0))[1],
    "HSB-LIN":    lambda c, l: HaarShrinkBlock(c, l, gate="linear"),
    "HSB-LIN-S":  lambda c, l: HaarShrinkBlock(c, l, gate="linear", ffn_expand=1.0),
    "HSB-S":      lambda c, l: HaarShrinkBlock(c, l, ffn_expand=1.0),
}


class TinyUNet(nn.Module):
    def __init__(self, blk, w=16, enc=(2, 2), mid=2, dec=(2, 2)):
        super().__init__()
        self.intro, self.ending = nn.Conv2d(3, w, 3, padding=1), nn.Conv2d(w, 3, 3, padding=1)
        self.enc, self.down, self.up, self.dec = (nn.ModuleList() for _ in range(4))
        c = w
        for l, n in enumerate(enc):
            self.enc.append(nn.Sequential(*[blk(c, l) for _ in range(n)])); self.down.append(nn.Conv2d(c, 2 * c, 2, 2)); c *= 2
        self.mid = nn.Sequential(*[blk(c, len(enc)) for _ in range(mid)])
        for j, n in enumerate(dec):
            self.up.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2))); c //= 2
            self.dec.append(nn.Sequential(*[blk(c, len(dec) - 1 - j) for _ in range(n)]))

    def forward(self, inp, stats=None):
        x = self.intro(inp); sk = []
        for e, d in zip(self.enc, self.down):
            x = e(x); sk.append(x); x = d(x)
        x = self.mid(x)
        if stats is not None: stats["mid_absmax"] = float(x.abs().max())
        for u, dc, s in zip(self.up, self.dec, reversed(sk)):
            x = dc(u(x) + s)
        if stats is not None: stats["dec0_absmax"] = float(x.abs().max())
        return inp + self.ending(x)


# ------------------------------------------------------------------ data
def _load(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))).permute(2, 0, 1).contiguous()


def load_data(n_dn=300, seed=0):
    rng = random.Random(seed)
    dn = sorted((D / "Train/Denoise").iterdir()); rng.shuffle(dn)
    dn = [_load(p) for p in dn[:n_dn]]
    rin = sorted((D / "Train/Derain/input").iterdir())
    dr = [(_load(p), _load(D / "Train/Derain/target" / p.name)) for p in rin]
    te_dn = [_load(p) for p in sorted((D / "test/denoise/bsd68").iterdir())[:32]]
    te_ri = sorted((D / "test/derain/rain100L/input").iterdir())[:32]
    te_dr = [(_load(p), _load(D / "test/derain/rain100L/target" / p.name)) for p in te_ri]
    return dn, dr, te_dn, te_dr


def crop(t, s, rng):
    _, h, w = t.shape
    y, x = rng.randint(0, h - s), rng.randint(0, w - s)
    return y, x


def batch(dn, dr, rng, gen, s=64, k=4):
    xs, ys = [], []
    for _ in range(k):
        im = dn[rng.randrange(len(dn))]; y, x = crop(im, s, rng)
        c = im[:, y:y + s, x:x + s].float() / 255
        xs.append(c + torch.randn(c.shape, generator=gen) * 25 / 255); ys.append(c)
    for _ in range(k):
        a, b = dr[rng.randrange(len(dr))]; y, x = crop(a, s, rng)
        xs.append(a[:, y:y + s, x:x + s].float() / 255); ys.append(b[:, y:y + s, x:x + s].float() / 255)
    x, y = torch.stack(xs), torch.stack(ys)
    if rng.random() < 0.5: x, y = x.flip(-1), y.flip(-1)
    return x, y


def center(t, s=128):
    _, h, w = t.shape; y, x = (h - s) // 2, (w - s) // 2
    return t[:, y:y + s, x:x + s].float() / 255


def make_test(te_dn, te_dr):
    g = torch.Generator().manual_seed(123)
    c = torch.stack([center(t) for t in te_dn])
    dn = (c + torch.randn(c.shape, generator=g) * 25 / 255, c)
    dr = (torch.stack([center(a) for a, _ in te_dr]), torch.stack([center(b) for _, b in te_dr]))
    return dn, dr


def psnr(a, b):
    mse = ((a.clamp(0, 1) - b) ** 2).flatten(1).mean(1)
    return float((10 * torch.log10(1 / mse)).mean())


@torch.no_grad()
def evaluate(m, test):
    m.eval(); out = {}
    for name, (x, y) in zip(("dn", "dr"), test):
        out[name] = psnr(torch.cat([m(x[i:i + 8]) for i in range(0, len(x), 8)]), y)
    st = {}; m(test[1][0][:4], stats=st); out.update(st)
    m.train(); return out


def run(arm, iters, data, test, seed=0):
    torch.manual_seed(seed)
    m = TinyUNet(ARMS[arm])
    npar = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.9), weight_decay=1e-4)
    rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    hist, t0, nonfinite = [], time.time(), 0
    for it in range(1, iters + 1):
        lr = 1e-3 * (it / 100 if it <= 100 else 0.5 * (1 + math.cos(math.pi * (it - 100) / (iters - 100))))
        for gp in opt.param_groups: gp["lr"] = lr
        x, y = batch(data[0], data[1], rng, gen)
        loss = (m(x) - y).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(loss): nonfinite += 1; continue
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 500 == 0 or it == iters:
            ev = evaluate(m, test); ev.update(it=it, loss=float(loss), sec=round(time.time() - t0, 1))
            hist.append(ev); print(arm, ev, flush=True)
    gst = []
    for mod in m.modules():
        if isinstance(mod, HaarShrinkBlock): mod.track = True
    with torch.no_grad(): m(test[0][0][:4]); m(test[1][0][:4])
    for mod in m.modules():
        if isinstance(mod, HaarShrinkBlock) and mod.last_stats: gst.append(mod.last_stats["gate_sat"])
    res = {"arm": arm, "params": npar, "hsb_gate_sat_mean": (sum(gst) / len(gst)) if gst else None, "iters": iters, "nonfinite_steps": nonfinite, "hist": hist}
    (HERE / (f"block_proxy_{arm}.json" if seed == 0 else f"block_proxy_{arm}_s{seed}.json")).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("arms", nargs="+"); ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = load_data(); test = make_test(data[2], data[3])
    for arm in a.arms:
        run(arm, a.iters, data, test, a.seed)
