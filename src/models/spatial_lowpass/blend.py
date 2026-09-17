# ---------------------------------------------------------------------------
# VENDORED, UNMODIFIED, from the Spatial-Lowpass-Filter project.
#   origin : /home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/spatial_lowpass/blend.py
#   copied : 2026-09-17  (source md5 df2d2dea39f7f5dece063d100df38592)
#   by     : the PAFB port; see src/models/pafb.py for the block this repo
#            actually instantiates.
#
# Everything below this header is a byte-for-byte copy of the origin file.
# Do NOT edit it here -- edit upstream and re-vendor, or the two copies drift
# and the bit-identity check in /tmp/pafbbuild_identity.py starts lying.
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn

from .pyramid import SpatialLowPassPyramid


class AdjustableLowPass(nn.Module):
    """Adjustable-cutoff low-pass filter built from softmax-blended pyramid levels.

    `cutoff` is a single continuous scalar in [0, num_levels - 1]: cutoff=0
    selects the finest (least blurred) level and cutoff=num_levels-1 the
    coarsest. Levels are combined with softmax-normalized weights peaked
    around `cutoff`, so intermediate values continuously blend neighboring
    levels instead of jumping between discrete pyramid stages. The weights
    always sum to 1.0 by construction, which is also the fix the design
    plan calls for against INT8 overflow when the levels are summed.
    """

    def __init__(self, channels: int, num_levels: int = 5, temperature: float = 0.5,
                 padding_mode: str = "replicate"):
        super().__init__()
        self.pyramid = SpatialLowPassPyramid(channels, num_levels,
                                             padding_mode=padding_mode)
        self.num_levels = num_levels
        self.temperature = temperature
        self.register_buffer("level_index", torch.arange(num_levels, dtype=torch.float32))

    def blend_weights(self, cutoff: float, device: torch.device | None = None) -> torch.Tensor:
        idx = self.level_index if device is None else self.level_index.to(device)
        logits = -((idx - cutoff) ** 2) / self.temperature
        return torch.softmax(logits, dim=0)

    def forward(self, x: torch.Tensor, cutoff: float):
        levels = self.pyramid(x)
        weights = self.blend_weights(cutoff, device=x.device)
        blended = sum(w * lvl for w, lvl in zip(weights, levels))
        return blended, weights
