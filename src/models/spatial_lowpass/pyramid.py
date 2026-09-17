# ---------------------------------------------------------------------------
# VENDORED, UNMODIFIED, from the Spatial-Lowpass-Filter project.
#   origin : /home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/spatial_lowpass/pyramid.py
#   copied : 2026-09-17  (source md5 ba4df7760c33c3585c5d4b982f60674d)
#   by     : the PAFB port; see src/models/pafb.py for the block this repo
#            actually instantiates.
#
# Everything below this header is a byte-for-byte copy of the origin file.
# Do NOT edit it here -- edit upstream and re-vendor, or the two copies drift
# and the bit-identity check in /tmp/pafbbuild_identity.py starts lying.
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

_GAUSSIAN_3X3 = torch.tensor(
    [[1.0, 2.0, 1.0],
     [2.0, 4.0, 2.0],
     [1.0, 2.0, 1.0]]
) / 16.0


class DepthwiseGaussianBlur(nn.Module):
    """Fixed (non-learned) 3x3 Gaussian-approximation blur.

    groups=channels makes this a depthwise convolution: it blurs each
    channel independently instead of mixing them, which is both what plain
    spatial blurring requires and far cheaper on NPU hardware than a full
    (channel-mixing) convolution.
    """

    def __init__(self, channels: int, padding_mode: str = "replicate"):
        super().__init__()
        kernel = _GAUSSIAN_3X3.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        self.register_buffer("kernel", kernel)
        self.channels = channels
        self.padding_mode = padding_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Replicate padding avoids the zero-padding vignette/halo that
        # would otherwise build up after repeated pool+blur+upsample passes
        # (see README Phase 3 / "Padding Halos").
        #
        # padding_mode is settable only so the aliasing measurement can select
        # "circular". Replicate padding is not circularly shift-invariant, so a
        # white-noise transfer measurement scores its boundary mismatch as if it
        # were aliasing -- an exact Gaussian convolution scores 67% "aliasing"
        # at sigma=16 under replicate padding and exactly 0% under circular.
        # Measuring with circular padding isolates the genuine aliasing caused
        # by strided pooling. Deployment always uses replicate.
        x = F.pad(x, (1, 1, 1, 1), mode=self.padding_mode)
        return F.conv2d(x, self.kernel, groups=self.channels)


class SpatialLowPassPyramid(nn.Module):
    """NPU-native Gaussian-pyramid low-pass filter.

    Builds `num_levels` progressively coarser blurred versions of the input
    using only AvgPool2d(2, 2) and the fixed depthwise 3x3 blur above, then
    upsamples every level back to the input resolution.

    Level 0 is the input passed through one blur only (finest / least
    blurred). Level k (k > 0) is level k-1 average-pooled by 2x then
    blurred, so each successive level roughly doubles the effective sigma.
    """

    def __init__(self, channels: int, num_levels: int = 5,
                 padding_mode: str = "replicate"):
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels
        self.blur = DepthwiseGaussianBlur(channels, padding_mode=padding_mode)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, w = x.shape[-2], x.shape[-1]
        levels = []
        cur = x
        for level in range(self.num_levels):
            if level > 0:
                cur = self.pool(cur)
            cur = self.blur(cur)
            levels.append(cur)
        # size=(h, w) is an explicit static tuple, never scale_factor: NPU
        # graph compilation needs shapes fixed ahead of time, so the target
        # size is read once from the actual input and passed as a constant.
        return [
            F.interpolate(lvl, size=(h, w), mode="bilinear", align_corners=False)
            for lvl in levels
        ]
