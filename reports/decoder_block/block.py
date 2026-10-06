"""Phase-Locked Decoder Block. Standalone PyTorch; no project imports."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PhaseLockedDecoderBlock(nn.Module):
    """Replace a two-block decoder stage while retaining its warm-started core.

    Pass the original first and second NAFBlock instances as ``first`` and
    ``second``. For an isolated test, both may be ``nn.Identity()``. H and W
    must be even; S48 pads inputs to a multiple of 16 before decoding.
    """

    def __init__(
        self,
        channels: int,
        hidden: int,
        first: nn.Module | None = None,
        second: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if channels <= 0 or hidden <= 0 or hidden % 2:
            raise ValueError("channels must be positive and hidden must be positive and even")

        self.channels = channels
        self.hidden = hidden
        self.first = first if first is not None else nn.Identity()
        self.second = second if second is not None else nn.Identity()

        self.expand = nn.Conv2d(channels, hidden, 1)
        half = hidden // 2
        self.horizontal = nn.Conv2d(
            half, half, (1, 9), padding=(0, 4), groups=half
        )
        self.vertical = nn.Conv2d(
            half, half, (9, 1), padding=(4, 0), groups=half
        )
        self.mix = nn.Conv2d(hidden, hidden, 1)
        self.project = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.second(self.first(x))
        low = F.avg_pool2d(y, kernel_size=2, stride=2)
        features = F.relu(self.expand(low))
        horizontal, vertical = torch.split(features, self.hidden // 2, dim=1)
        features = torch.cat(
            (self.horizontal(horizontal), self.vertical(vertical)), dim=1
        )
        correction = self.project(F.relu(self.mix(features)))
        correction = F.interpolate(correction, scale_factor=2, mode="nearest")
        return y + correction

    def extra_macs(self, height: int, width: int) -> int:
        """Convolution MACs of the new path; excludes the supplied core."""
        if height % 2 or width % 2:
            raise ValueError("height and width must be even")
        c, e = self.channels, self.hidden
        return (2 * c * e + 9 * e + e * e) * (height // 2) * (width // 2)

