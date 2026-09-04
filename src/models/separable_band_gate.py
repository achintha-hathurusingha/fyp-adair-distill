"""Separable Band Gate (SBG) -- AdaIR's frequency block, rebuilt so that it (a) works,
(b) runs on an NPU, and (c) gates each band with the degree of freedom our own ablation
says that band actually needs.

1. The split: an EXACT spatial equivalent, not an approximation
--------------------------------------------------------------
The repaired AdaIR mask (Himeth's `freq_fix.py`) is

    M(u, v) = sigmoid((alpha - u)/tau) * sigmoid((beta - v)/tau),
    u = |i - H/2|/(H/2),   v = |j - W/2|/(W/2)

a product of two INDEPENDENT 1-D profiles -- separable and axis-aligned, not radial.
That is the whole basis of this block, because a separable frequency mask has a
separable spatial kernel:

    F^-1{ X . M_v(u) M_h(v) }  =  x * (g_v (x) g_h)

so masking the spectrum IS convolving with a K x 1 kernel then a 1 x K kernel. An
identity, not an approximation -- unlike DFMG's Plancherel argument, which recovered
only per-band ENERGY and discarded phase.

A cutoff in frequency is a kernel WIDTH in space, so a learned cutoff needs a
variable-width blur. We build one the way the teacher builds a soft mask edge -- by
sigmoid blending -- but over a binomial scale space instead of over frequency bins:

    V_0 = x,  V_k = b_v(V_(k-1))
    low_v = V_0 + sum_k sigmoid((c - c_k)/tau) . (V_k - V_(k-1))

Larger cutoff = wider passband = less blur, so the blend is driven by (1 - alpha).

2. The gating: AdaIR's own cross-wise design, one deviation
----------------------------------------------------------
AdaIR's FreRefine does NOT self-gate. It gates cross-wise (net/model.py:269-286):
a SPATIAL mask derived from HIGH multiplies LOW (its "H-L unit"), and a
squeeze-excite CHANNEL gate derived from LOW multiplies HIGH ("L-H unit"). Its own
dehaze ablation credits these +0.15 and +0.58 dB. We reproduce that structure.

The one deviation, and its evidence: our inference ablation on DFMG measured
within-degradation adaptivity worth +1.540 dB on derain versus +0.384 on dehaze, while
DFMG's train-time benefit was on dehaze and nil on derain. A per-CHANNEL scalar cannot
express adaptivity that varies ACROSS an image, which is exactly how rain streaks vary.
So the high band additionally receives a PER-PIXEL self-gate. Haze, a smooth global
field, needs no such thing and does not get one.

3. NPU
------
Ops: Conv, ReduceMean, Sigmoid, Mul, Add, Sub -- all inside the set this project has
run at 1347/1347 layers on a Galaxy S24. Note AdaIR's SpatialGate uses channel MAX and
MEAN; we use mean only, because ReduceMax/ReduceMin are absent from all three curated
backend tables (the same finding that forced the dark-channel prior's rewrite).
Zero-init output projection, so the block is exactly identity at initialisation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _binomial(k: int) -> torch.Tensor:
    c = torch.tensor([1.0])
    for _ in range(k - 1):
        c = F.pad(c, (1, 0)) + F.pad(c, (0, 1))
    return c / c.sum()


def _blur_init(w: torch.Tensor, k: int, vertical: bool) -> None:
    """Depthwise separable blur initialised to the discrete Gaussian (binomial)."""
    c = _binomial(k)
    with torch.no_grad():
        w.zero_()
        w.copy_(c.view(1, 1, k, 1).expand_as(w).clone() if vertical
                else c.view(1, 1, 1, k).expand_as(w).clone())


class SeparableBandGate(nn.Module):
    """Learned separable low/high split with AdaIR-style cross gating.

    Args:
        channels: feature channels in and out.
        levels: scale-space depth per axis (each level is one further blur).
        kernel: separable blur length.
        reduction: bottleneck width of the predictors.
        tau: cutoff softness; mirrors the teacher's mask tau = 0.05.
        spatial_high: give the high band a per-pixel self-gate (our deviation).
        gate_kernel: receptive field of the H->L spatial gate (AdaIR uses 7).
    """

    def __init__(self, channels: int, levels: int = 3, kernel: int = 5,
                 reduction: int = 8, tau: float = 0.05,
                 spatial_high: bool = True, gate_kernel: int = 7) -> None:
        super().__init__()
        self.C, self.L, self.tau = channels, levels, tau
        # NOTE: store 1/tau and MULTIPLY. Dividing by tau emits ONNX Div
        # (6 of them: one per scale level per axis) because the numerator is
        # dynamic so the constant never folds -- and Div is absent from all
        # three curated backend tables. Identical arithmetic, deployable op.
        self.register_buffer("inv_tau", torch.tensor(1.0 / tau))
        hid = max(8, channels // reduction)

        self.blur_v = nn.Conv2d(channels, channels, (kernel, 1),
                                padding=(kernel // 2, 0), groups=channels, bias=False)
        self.blur_h = nn.Conv2d(channels, channels, (1, kernel),
                                padding=(0, kernel // 2), groups=channels, bias=False)
        _blur_init(self.blur_v.weight, kernel, vertical=True)
        _blur_init(self.blur_h.weight, kernel, vertical=False)

        # the teacher's rate_conv, same structure: GAP -> 1x1 -> act -> 1x1 -> sigmoid,
        # emitting the two INDEPENDENT axis cutoffs (alpha, beta).
        self.rate = nn.Sequential(
            nn.Conv2d(channels, hid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hid, 2, 1), nn.Sigmoid())
        self.register_buffer("cuts",
                             (torch.arange(levels, dtype=torch.float32) + 0.5) / levels)

        # AdaIR H-L unit: spatial mask FROM high, applied TO low. Channel mean only
        # (ReduceMax is unsupported on every curated backend).
        self.hl_gate = nn.Sequential(
            nn.Conv2d(1, 1, gate_kernel, padding=gate_kernel // 2), nn.Sigmoid())
        # AdaIR L-H unit: squeeze-excite FROM low, applied TO high.
        self.lh_gate = nn.Sequential(
            nn.Conv2d(channels, hid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hid, channels, 1), nn.Sigmoid())
        # our deviation: per-pixel self-gate on the high band (rain varies spatially)
        self.high_spatial = (nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())
                             if spatial_high else None)

        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self._last_cutoffs: torch.Tensor | None = None

    def _scale_axis(self, x: torch.Tensor, blur: nn.Module,
                    drive: torch.Tensor) -> torch.Tensor:
        """Blend along one axis' scale space. ``drive`` is (B,1,1,1) in [0,1]."""
        cur, acc = x, x
        for k in range(self.L):
            nxt = blur(cur)
            s = torch.sigmoid((drive - self.cuts[k]) * self.inv_tau)
            acc = acc + s * (nxt - cur)
            cur = nxt
        return acc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ab = self.rate(F.adaptive_avg_pool2d(x, 1))          # (B,2,1,1) = alpha, beta
        alpha, beta = ab[:, :1], ab[:, 1:]
        self._last_cutoffs = ab.detach().flatten(1) if not self.training else None

        # separable: one axis then the other, exactly the mask's factorisation
        low = self._scale_axis(x, self.blur_v, 1.0 - alpha)
        low = self._scale_axis(low, self.blur_h, 1.0 - beta)
        high = x - low

        low_g = low * self.hl_gate(high.mean(dim=1, keepdim=True))       # H -> L, spatial
        high_g = high * self.lh_gate(F.adaptive_avg_pool2d(low, 1))      # L -> H, channel
        if self.high_spatial is not None:
            high_g = high_g * self.high_spatial(high)                    # per-pixel
        return x + self.out(low_g + high_g)

    @torch.no_grad()
    def cutoffs(self, x: torch.Tensor) -> torch.Tensor:
        """(alpha, beta) per sample -- lets us run the teacher's own per-task analysis."""
        return self.rate(F.adaptive_avg_pool2d(x, 1)).flatten(1)
