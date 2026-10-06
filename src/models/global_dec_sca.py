"""Global bottleneck-to-decoder channel scaling.

Implements Minura's whiteboard sketch, as specified in
reports/gsca/GSCA_MATH_AND_PREREG.md sections 1 and 2.
"""

import torch
from torch import nn


class GlobalDecoderSCA(nn.Module):
    """Minura's whiteboard gate; see reports/gsca/GSCA_MATH_AND_PREREG.md.

    Pool the middle tensor once and scale each decoder stage by 1 + Conv(v).
    """

    def __init__(self, middle_channels: int, decoder_channels: list[int]) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.heads = nn.ModuleList(
            nn.Conv2d(middle_channels, channels, 1)
            for channels in decoder_channels
        )
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def descriptor(self, middle: torch.Tensor) -> torch.Tensor:
        return self.pool(middle)

    def forward(self, x: torch.Tensor, v: torch.Tensor, stage: int) -> torch.Tensor:
        return x * (1 + self.heads[stage](v))
