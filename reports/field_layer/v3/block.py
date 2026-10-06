"""HaarShrinkBlock (HSB) -- a bounded, band-domain restoration block for the FL-V3 body.
Design + evidence: reports/field_layer/v3/BLOCK_DESIGN.md.  Interface (Agent B imports this):

    HaarShrinkBlock(c: int, level: int = 0, **kw)      # level 0 = full res ... 4 = 1/16

Token mixer ("band-shrinkage mixer"), per block:
    n  = N_l(x)                                   N_0 = affine+clip8, N_{>=1} = LayerNorm2d (S11 policy)
    u  = W_a n                                    1x1, c -> c
    V  = H u                                      fixed orthonormal Haar analysis, stride 2 (c -> 4c at 1/2)
    V' = D V                                      depthwise 3x3 in the band domain (own kernel per subband)
    pi = E |V'| + G(GAP n) + b                    E: grouped 1x1 (4 -> 4 bands of the same channel)
                                                  G: 1x1 c->c on the pooled input, then grouped 1 -> 4
    Y  = sigma(pi) (.) V'                         bounded shrinkage gain in (0, 1), x2 folded into H^T
    x  = x + beta (.) W_o (2 H^T Y)               fixed Haar synthesis (grouped 1x1 + PixelShuffle)
Channel FFN:
    z  = N_l(x);  x = x + gamma (.) W_2 ((W_p z) (.) (W_q z))      (SimpleGate on a BOUNDED z)

 * sigma(pi) with E = G = 0 is 1/2 -> the fixed 2 H^T makes the mixer an exact linear band filter at init;
   beta = gamma = 0 -> the block is the identity at init.
 * the gate is an even function of each wavelet coefficient (|V'|) whose threshold is set by the
   cross-band energy of the same channel (parent/child dependency) and by a global statistic
   (noise level / degradation context): a learned, blind, bounded garrote / Wiener shrinkage.
 * growth: |Y| <= |V'| (gain <= 1 per coefficient, <= 2 after the fold) -> the mixer is LINEAR in its
   input; the FFN is quadratic but in z, which is clipped (level 0) or unit-scale (LN, level >= 1).

Ops: Conv (1x1, depthwise 3x3, grouped 1x1, fixed stride-2 2x2), Abs, Add, Mul, Sigmoid, Clip,
GlobalAveragePool, DepthToSpace (+ a static Slice crop if shift=True; Pad only for odd sizes). No Div/Sqrt/Pow
no LayerNorm at full resolution, no FFT/attention/routing.

kw:  norm="s11" (affine_clamp at level 0, LayerNorm2d at >= 1) | "free" (affine_clamp everywhere)
     ffn_expand=4/3 (-> ~7 c^2 params, = NAFBlock),  mix_expand=1,  k=3 (band-domain DW kernel),
     shift=False (True: analyse on a 1-pixel-shifted Haar grid -- alternate per block = cycle spinning),
     clamp_bound=8.0, energy="abs" | "square"
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from src.models.norms import build_norm  # noqa: E402

__all__ = ["HaarShrinkBlock", "HaarUNet", "drop_in_body", "haar_analysis_weight", "haar_synthesis_weight"]

# rows = flattened 2x2 filters (index dy*2+dx): LL, LH (horizontal detail), HL (vertical detail), HH
_HAAR = 0.5 * torch.tensor([[1.0, 1.0, 1.0, 1.0],
                            [1.0, -1.0, 1.0, -1.0],
                            [1.0, 1.0, -1.0, -1.0],
                            [1.0, -1.0, -1.0, 1.0]])          # orthonormal and symmetric: M M^T = I


def haar_analysis_weight(c: int) -> torch.Tensor:
    """(4c, 1, 2, 2) weight for conv2d(groups=c, stride=2): out channel 4i+k = band k of channel i."""
    return _HAAR.view(4, 1, 2, 2).repeat(c, 1, 1, 1).clone()


def haar_synthesis_weight(c: int, gain: float = 1.0) -> torch.Tensor:
    """(4c, 4, 1, 1) weight for conv2d(groups=c): out channel 4i+j = pixel j = sum_k M[k, j] band_k;
    followed by PixelShuffle(2) (channel 4i + dy*2+dx -> position (2y+dy, 2x+dx) of channel i)."""
    return (gain * _HAAR.t()).reshape(4, 4, 1, 1).repeat(c, 1, 1, 1).clone()


def _norm(policy: str, c: int, level: int, clamp_bound: float) -> nn.Module:
    if policy == "s11":
        nt = "affine_clamp" if level == 0 else "layernorm2d"
    elif policy == "free":
        nt = "affine_clamp"
    else:                                   # any build_norm name, used at every level
        nt = policy
    return build_norm(nt, c, clamp_bound=clamp_bound)


class HaarShrinkBlock(nn.Module):
    def __init__(self, c: int, level: int = 0, *, norm: str = "s11", ffn_expand: float = 4 / 3,
                 mix_expand: int = 1, k: int = 3, shift: bool = False, clamp_bound: float = 8.0,
                 energy: str = "abs", gate: str = "sigmoid", **_ignored) -> None:
        super().__init__()
        self.c, self.level, self.shift, self.energy, self.gate = c, level, bool(shift), energy, gate
        if gate not in ("sigmoid", "linear"):
            raise ValueError(f"gate must be 'sigmoid' or 'linear', got {gate!r}")
        m = c * mix_expand
        self.m = m
        self.norm1 = _norm(norm, c, level, clamp_bound)
        self.w_a = nn.Conv2d(c, m, 1)
        self.register_buffer("h_an", haar_analysis_weight(m), persistent=False)
        self.register_buffer("h_syn", haar_synthesis_weight(m, gain=2.0 if gate == "sigmoid" else 1.0),
                             persistent=False)
        self.dw = nn.Conv2d(4 * m, 4 * m, k, padding=k // 2, groups=4 * m)
        self.e = nn.Conv2d(4 * m, 4 * m, 1, groups=m)           # cross-band energy -> threshold
        self.g_mix = nn.Conv2d(c, m, 1)                           # global statistic (GAP of n)
        self.g_exp = nn.Conv2d(m, 4 * m, 1, groups=m, bias=False)
        # zero only the LAST factor of each gate path (e, g_exp): pi = 0 at init, and every factor still
        # receives gradient (zeroing g_mix AND g_exp would be a dead saddle -- caught by test_block.py)
        nn.init.zeros_(self.e.weight); nn.init.zeros_(self.e.bias); nn.init.zeros_(self.g_exp.weight)
        self.w_o = nn.Conv2d(m, c, 1)
        self.norm2 = _norm(norm, c, level, clamp_bound)
        h = max(1, int(round(ffn_expand * c)))
        self.h = h
        self.f1a = nn.Conv2d(c, h, 1)                             # two convs, not chunk(): chunk exports
        self.f1b = nn.Conv2d(c, h, 1)                             # Shape/Gather/Div/Slice (dynamic split)
        self.f2 = nn.Conv2d(h, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.last_stats: dict[str, float] | None = None
        self.track = False

    # ---- fixed Haar frame -------------------------------------------------------------------
    def _analysis(self, u: torch.Tensor):
        _, _, H, W = u.shape
        if self.shift:                                # shifted Haar grid: zero-pad 1 px on every side via the
            p = 1                                     # conv's own padding (static; no Pad op) -> cycle spinning
            pb, pr = H % 2, W % 2
        else:
            p = 0
            pb, pr = H % 2, W % 2                     # odd sizes only: pad to even (never hit at 256 / 1088x1920)
        if pb or pr:
            u = F.pad(u, (0, pr, 0, pb))
        return F.conv2d(u, self.h_an, stride=2, padding=p, groups=self.m), (p, p, H, W)

    def _synthesis(self, y: torch.Tensor, crop) -> torch.Tensor:
        z = F.pixel_shuffle(F.conv2d(y, self.h_syn, groups=self.m), 2)
        pt, pl, H, W = crop
        if z.shape[-2] != H or z.shape[-1] != W:
            z = z[:, :, pt:pt + H, pl:pl + W]
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.norm1(x)
        v, crop = self._analysis(self.w_a(n))
        v = self.dw(v)
        mag = torch.abs(v) if self.energy == "abs" else v * v
        pi = self.e(mag) + self.g_exp(self.g_mix(F.adaptive_avg_pool2d(n, 1)))
        # sigmoid: bounded gain in (0,1) (x2 folded into h_syn); linear: non-saturating gain 1 + pi (degree 2,
        # bounded because n is clipped / layer-normalised). Both are exactly 1 at init (pi = 0).
        s = torch.sigmoid(pi) if self.gate == "sigmoid" else pi + 1.0
        if self.track:
            self.last_stats = {"gate_mean": float(s.mean()), "gate_sat": float(((s < 0.02) | (s > 0.98)).float().mean())}
        x = x + self.beta * self.w_o(self._synthesis(s * v, crop))
        z = self.norm2(x)
        return x + self.gamma * self.f2(self.f1a(z) * self.f1b(z))


# ---- a plain w24 U-Net skeleton (static checks / params only; Agent B owns the real architecture) --------
class HaarUNet(nn.Module):
    def __init__(self, width: int = 24, enc=(2, 2, 4, 8), mid: int = 12, dec=(2, 2, 2, 2),
                 block=HaarShrinkBlock, alternate_shift: bool = False, **kw) -> None:
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.downs, self.ups, self.decoders = (nn.ModuleList() for _ in range(4))
        ch, idx = width, 0

        def mk(ch, lvl):
            nonlocal idx
            idx += 1
            return block(ch, lvl, shift=(alternate_shift and idx % 2 == 0), **kw)
        for lvl, nb in enumerate(enc):
            self.encoders.append(nn.Sequential(*[mk(ch, lvl) for _ in range(nb)]))
            self.downs.append(nn.Conv2d(ch, 2 * ch, 2, stride=2)); ch *= 2
        self.middle = nn.Sequential(*[mk(ch, len(enc)) for _ in range(mid)])
        for j, nb in enumerate(dec):
            self.ups.append(nn.Sequential(nn.Conv2d(ch, 2 * ch, 1, bias=False), nn.PixelShuffle(2))); ch //= 2
            self.decoders.append(nn.Sequential(*[mk(ch, len(dec) - 1 - j) for _ in range(nb)]))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, inp):
        x = self.intro(inp); skips = []
        for e, d in zip(self.encoders, self.downs):
            x = e(x); skips.append(x); x = d(x)
        x = self.middle(x)
        for u, dcd, s in zip(self.ups, self.decoders, reversed(skips)):
            x = dcd(u(x) + s)
        return inp + self.ending(x)


def _count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def drop_in_body(width: int = 24, enc=(2, 2, 4, 8), mid: int = 12, dec=(2, 2, 2, 2), hw=(256, 256), **kw) -> dict:
    """Params per stage and MACs of the HaarShrinkBlock body vs the StudentV3 NAFBlock body (same geometry)."""
    from src.models.nafnet import NAFBlock
    rows, tot = [], {"hsb_params": 0, "naf_params": 0, "hsb_macs": 0, "naf_macs": 0}
    stages = [(f"enc{i}", i, n) for i, n in enumerate(enc)] + [("mid", len(enc), mid)] + \
             [(f"dec{j}", len(dec) - 1 - j, n) for j, n in enumerate(dec)]
    for name, lvl, nb in stages:
        c = width * 2 ** lvl
        hh, ww = hw[0] >> lvl, hw[1] >> lvl
        hsb = HaarShrinkBlock(c, lvl, **kw)
        naf = NAFBlock(c, norm_type="affine_clamp" if lvl == 0 else "layernorm2d", clamp_bound=8.0)
        mh, mn = _macs(hsb, c, hh, ww), _macs(naf, c, hh, ww)
        r = {"stage": name, "level": lvl, "c": c, "blocks": nb, "hsb_params_blk": _count(hsb),
             "naf_params_blk": _count(naf), "hsb_mmac_blk": mh / 1e6, "naf_mmac_blk": mn / 1e6}
        rows.append(r)
        tot["hsb_params"] += nb * r["hsb_params_blk"]; tot["naf_params"] += nb * r["naf_params_blk"]
        tot["hsb_macs"] += nb * mh; tot["naf_macs"] += nb * mn
    tot["hsb_gmac"] = tot.pop("hsb_macs") / 1e9; tot["naf_gmac"] = tot.pop("naf_macs") / 1e9
    return {"rows": rows, "total": tot}


def _macs(block: nn.Module, c: int, h: int, w: int) -> int:
    """Conv MACs by forward hooks (elementwise ops excluded)."""
    total = [0]

    def hook(mod, inp, out):
        k = mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3]
        total[0] += out.numel() * k
    hs = [m.register_forward_hook(hook) for m in block.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        block(torch.zeros(1, c, h, w))
    for hd in hs:
        hd.remove()
    # fixed Haar convs are F.conv2d calls (not modules): analysis 4 MAC/out, synthesis 4 MAC/out
    if isinstance(block, HaarShrinkBlock):
        total[0] += 2 * 4 * (4 * block.m * (h // 2) * (w // 2))
    return total[0]


if __name__ == "__main__":
    import json
    print(json.dumps(drop_in_body(), indent=1))
