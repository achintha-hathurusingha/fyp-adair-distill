"""Global context at the bottleneck -- aimed at the LOW-FREQUENCY half of the teacher gap.

WHY THIS AND NOT ANOTHER BAND GATE. We decomposed the student-minus-teacher MSE excess by
radial frequency band (exact, by Parseval). On derain, **75% of the gap sits in the two
LOWEST bands and only 1.4% above band 3.** Every frequency block this project has built uses
oriented band-pass atoms, which are zero-mean and have no response at DC -- carefully-built
high-frequency machinery aimed at a low-frequency gap. And the oracle for that entire family
(a linear, data-dependent reweighting of feature bands) is +0.87 dB derain, below what two
seeds can resolve. Repairing inside that family cannot contribute anything.

Low-frequency error is the classic signature of insufficient effective receptive field. The
teacher has full-image attention at every stage; the student is local convolutions, so its
large-scale reconstruction has no mechanism to be globally consistent. This block gives it
one, at the bottleneck, where the resolution is lowest and the cost is therefore smallest.

MECHANISM. Pyramid pooling: average-pool the bottleneck to 1x1, 2x2 and 4x4, project each
with a 1x1 conv, resize back, concatenate with the input and fuse. The 1x1 branch is literal
global context -- every output position sees the whole image. This is the ParseNet/PSPNet
idea, chosen here because it is the cheapest way to buy true global support and because every
operator it needs is already legal: AveragePool, GlobalAveragePool, Conv, Resize, Concat,
Add. No MatMul, no Softmax, no FFT.

IDENTITY AT INIT. `fuse` is zero-initialised, so the block starts as an exact no-op and
cannot degrade the model at step 0. That matters here: S17 showed the previous frequency
block, which did NOT start at identity, costing -0.752 dB dehaze at width 24.

WHAT THIS DOES NOT CLAIM. It targets the band where the gap was measured to live; it does not
follow that closing that band is achievable, only that it is where the recoverable dB is. The
measurement was on 128px crops (n=24) and the decomposition, not the magnitude, is the
finding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GlobalContextGate(nn.Module):
    """Pyramid-pooled global context, residual and zero-initialised.

    Args:
        channels: bottleneck channel count.
        scales: pooled grid sizes. 1 is true global context; 2 and 4 give coarse layout.
        reduction: channel reduction inside each branch, to keep the fuse cheap.
    """

    def __init__(self, channels: int, scales: tuple[int, ...] = (1, 2, 4),
                 reduction: int = 8) -> None:
        super().__init__()
        self.scales = tuple(scales)
        red = max(channels // reduction, 8)   # reduction=8 keeps the arm inside the gate budget
        self.branch = nn.ModuleList(
            [nn.Conv2d(channels, red, 1, bias=True) for _ in self.scales])
        self.act = nn.ReLU(inplace=True)
        self.fuse = nn.Conv2d(channels + red * len(self.scales), channels, 1, bias=True)
        # exact identity at step 0
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        outs = [x]
        for s, conv in zip(self.scales, self.branch):
            # s == 1 traces to GlobalAveragePool and exports cleanly. For s > 1,
            # adaptive_avg_pool2d FAILS to export ("input size not accessible") -- caught by
            # the export gate before any training. An explicit avg_pool2d with a kernel
            # derived from the (statically known) trace shape becomes a plain AveragePool
            # with static attributes, which does export.
            if s == 1:
                p = F.adaptive_avg_pool2d(x, 1)      # GlobalAveragePool
            else:
                k = max(int(h) // s, 1)
                p = F.avg_pool2d(x, kernel_size=k, stride=k, ceil_mode=True)  # AveragePool
            p = self.act(conv(p))                    # Conv + Relu
            if s != 1 or (h, w) != (1, 1):
                p = F.interpolate(p, size=(h, w), mode="nearest")   # Resize
            outs.append(p)
        return x + self.fuse(torch.cat(outs, dim=1))  # Concat + Conv + Add
