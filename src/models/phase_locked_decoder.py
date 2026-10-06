"""Phase-Locked Decoder path (PLDB) for StudentV3's fine decoder stages.

Design, evidence and pre-registered reading rule: reports/decoder_block/DESIGN.md (diagnosis in DIAGNOSIS.md,
falsification oracle in oracle_results.json). Same maths as reports/decoder_block/block.py, written as a path applied
to a stage's output so the stage's existing NAFBlocks keep their parameter names (decoders.<i>.0/.1) and an S48
checkpoint warm-starts it exactly:

    y = NAFBlock_1(NAFBlock_0(x))                 # the unchanged S48 pair
    r = W_out(ReLU(W_mix([DW_1x9 | DW_9x1](split(ReLU(W_in(AvgPool2(y))))))))
    out = y + NearestUp2(r)                       # W_out zero-initialised -> out == y at init

The correction is constant inside every 2x2 cell, so it can only change cell means: the within-cell detail of y
passes through untouched ("cell-detail invariant"). Ops: Conv, AveragePool, Relu, Split, Concat, Resize, Add (NPU-legal).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PhaseLockedPath(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        if channels <= 0 or hidden <= 0 or hidden % 2:
            raise ValueError("channels must be positive and hidden must be positive and even")
        self.channels, self.hidden = channels, hidden
        half = hidden // 2
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.horizontal = nn.Conv2d(half, half, (1, 9), padding=(0, 4), groups=half)
        self.vertical = nn.Conv2d(half, half, (9, 1), padding=(4, 0), groups=half)
        self.mix = nn.Conv2d(hidden, hidden, 1)
        self.project = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(y, kernel_size=2, stride=2)
        z = F.relu(self.expand(low))
        h, v = torch.split(z, self.hidden // 2, dim=1)
        z = torch.cat((self.horizontal(h), self.vertical(v)), dim=1)
        r = self.project(F.relu(self.mix(z)))
        return y + F.interpolate(r, scale_factor=2, mode="nearest")
