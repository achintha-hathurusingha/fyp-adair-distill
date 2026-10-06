"""Mean-Orthogonal Correction Escrow for two adjacent decoder stages.

Only torch is required. At 256x256, pass D2 [B,48,128,128],
D1 [B,24,256,256], and the existing padded RGB output
[B,3,256,256]. The module is an exact identity at initialization.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MeanOrthogonalCorrectionEscrow(nn.Module):
    def __init__(
        self,
        d2_channels: int = 48,
        d1_channels: int = 24,
        hidden_channels: int = 24,
    ) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(d2_channels, hidden_channels, 1)
        self.spatial = nn.Conv2d(
            hidden_channels, hidden_channels, 5, padding=2,
            groups=hidden_channels,
        )
        self.to_rgb = nn.Conv2d(hidden_channels, 3, 1)
        self.confidence = nn.Conv2d(d1_channels, 1, 3, padding=1)
        self.rgb_offset = nn.Conv2d(d2_channels, 3, 1)

        nn.init.zeros_(self.to_rgb.weight)
        nn.init.zeros_(self.to_rgb.bias)
        nn.init.zeros_(self.rgb_offset.weight)
        nn.init.zeros_(self.rgb_offset.bias)

    def forward(
        self,
        d2: torch.Tensor,
        d1: torch.Tensor,
        base_rgb: torch.Tensor,
    ) -> torch.Tensor:
        proposal = self.to_rgb(self.spatial(self.reduce(d2)))
        proposal = F.interpolate(proposal, scale_factor=2.0, mode="nearest")
        confidence = torch.sigmoid(self.confidence(d1))
        gated = proposal * confidence
        spatial_correction = gated - F.adaptive_avg_pool2d(gated, 1)
        global_correction = self.rgb_offset(F.adaptive_avg_pool2d(d2, 1))
        return base_rgb + spatial_correction + global_correction
