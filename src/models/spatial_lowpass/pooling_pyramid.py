# ---------------------------------------------------------------------------
# VENDORED, UNMODIFIED, from the Spatial-Lowpass-Filter project.
#   origin : /home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/spatial_lowpass/pooling_pyramid.py
#   copied : 2026-09-17  (source md5 f614c4661f81cb3c96b0cd98537a1648)
#   by     : the PAFB port; see src/models/pafb.py for the block this repo
#            actually instantiates.
#
# Everything below this header is a byte-for-byte copy of the origin file.
# Do NOT edit it here -- edit upstream and re-vendor, or the two copies drift
# and the bit-identity check in /tmp/pafbbuild_identity.py starts lying.
# ---------------------------------------------------------------------------
"""Option A -- the pooling-branch low-pass filter.

A variant of `SpatialLowPassPyramid` with a different branch set:

    branch 0   the input itself, unfiltered          (no low-pass at all)
    branch 1   AvgPool 2  -> bilinear up to (H, W)   (mild smoothing)
    branch 2   AvgPool 4  -> bilinear up to (H, W)   (more)
    branch 3   AvgPool 8  -> bilinear up to (H, W)   (heavy)
    branch 4   global average -> broadcast to (H, W) (DC only)

    low  = sum_k a_k * branch_k          (weights sum to 1)
    high = x - low

Two differences from `SpatialLowPassPyramid`, and they are the whole reason
this module exists:

* **An identity branch.** The pyramid's finest branch is `blur(x)`, so its
  mildest achievable setting still carries ~sigma 0.75 of blur and `high` is
  never empty. With an identity branch the filter can be switched off, i.e. the
  adaptive block can learn "this feature map needs no split here".
* **A true DC branch.** The pyramid's coarsest branch is level 4 (~sigma 16),
  which on a 20x30 feature map is coarse but still not global. Global average
  pooling is the exact zero-frequency limit and reaches the whole map at any
  resolution, which is what removes the small-filter problem outright.

`variant` selects what happens ahead of each decimation:

* ``"pure"``  -- nothing. Pooling only, as originally proposed. Cheapest, but
  an N-wide box filter is a poor anti-alias filter for an N-fold decimation,
  so this aliases.
* ``"blur"``  -- one fixed depthwise 3x3 binomial blur before each pool, the
  same kernel `SpatialLowPassPyramid` uses. Adds 9 MACs/px/ch per level and is
  the standard anti-alias fix.
* ``"blur2"`` -- blur before *and* after each pool, which is the schedule
  `SpatialLowPassPyramid` actually runs (its level k is
  ``blur(pool(blur(pool(...))))``). The trailing blur runs at the decimated
  resolution, so it costs a quarter of the leading one. This is the variant that
  matches the pyramid's aliasing figure.

Cascaded and direct pooling are the same operator (the average of disjoint 2x2
averages *is* the 4x4 average), so the cascade is used purely because it is
cheaper: pooling level k-1 again costs 4 accumulations per output pixel
regardless of k, where a direct AvgPool(2^k) costs 4^k.

Every op here -- AvgPool2d, GlobalAveragePool, static-size bilinear Resize,
depthwise Conv2d, mul, add, sub, softmax -- is in the QNN supported set, the
same inventory `scripts/verify_block.py` checks for PAFB.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pyramid import DepthwiseGaussianBlur


def pool_levels_for(size: int, max_levels: int = 4) -> int:
    """How many pooled branches are worth building for a `size` x `size` map.

    A pooled branch that decimates down to 1x1 produces exactly the whole-map
    average, which is what the global branch already gives -- measured max
    difference 1.1e-08 for pool16 on a 16x16 feature map. Building it costs
    arithmetic and adds a branch the weight head has to learn to ignore.

    So the ladder is capped at the depth whose coarsest branch still has more
    than one pixel: 3 levels at 16x16, 4 at 32x32 and above. Call this per
    decoder scale rather than using one constant everywhere.
    """
    levels = 0
    while levels < max_levels and size // (2 ** (levels + 1)) >= 2:
        levels += 1
    return max(1, levels)


class PoolingBranchLowPass(nn.Module):
    """The branch bank. Returns every branch upsampled to the input size.

    `num_pool_levels` counts the pooled branches only; the identity and global
    branches are added on top, so the default of 3 gives the five branches
    listed in the module docstring.
    """

    def __init__(self, channels: int, num_pool_levels: int = 3,
                 variant: str = "blur", use_identity: bool = True,
                 use_global: bool = True, fine_blurs: int = 0,
                 padding_mode: str = "replicate"):
        super().__init__()
        if variant not in ("pure", "blur", "blur2"):
            raise ValueError(
                f"variant must be 'pure', 'blur' or 'blur2', got {variant!r}")
        self.channels = channels
        self.num_pool_levels = num_pool_levels
        self.variant = variant
        self.use_identity = use_identity
        self.use_global = use_global
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        # Extra full-resolution branches made by repeating the same fixed 3x3
        # binomial blur (sigma ~0.75, ~1.06, ~1.30 for 1, 2, 3 applications --
        # blurs compose as sigma^2 = sigma_1^2 + sigma_2^2).
        #
        # The pooled ladder starts at sigma ~2, so without these the only thing
        # available between "no filtering at all" and sigma 2 is a blend of the
        # two, which is a passband pedestal plus a rolloff rather than a gentle
        # low-pass -- measured at 53.7% relative error against a true sigma 1
        # Gaussian in results/basis_fidelity.json.
        #
        # Repeated 3x3 depthwise convolutions, NOT a separable Gaussian with a
        # sigma-dependent kernel width: the kernel here is the one fixed 3x3 the
        # pyramid already uses, so nothing about the compiled graph depends on
        # the cutoff. See research/option-a-pooling-branches.md.
        self.fine_blurs = fine_blurs
        self.blur = (DepthwiseGaussianBlur(channels, padding_mode=padding_mode)
                     if variant in ("blur", "blur2") or fine_blurs > 0 else None)

    @property
    def num_branches(self) -> int:
        return (self.num_pool_levels + self.fine_blurs
                + int(self.use_identity) + int(self.use_global))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, w = x.shape[-2], x.shape[-1]
        branches = []
        if self.use_identity:
            branches.append(x)
        fine = x
        for _ in range(self.fine_blurs):
            fine = self.blur(fine)
            branches.append(fine)

        cur = x
        for _ in range(self.num_pool_levels):
            if self.blur is not None:
                cur = self.blur(cur)
            cur = self.pool(cur)
            if self.variant == "blur2":
                cur = self.blur(cur)
            # Static size tuple, never scale_factor -- QNN compiles shapes ahead
            # of time and rejects a dynamic scale factor.
            branches.append(
                F.interpolate(cur, size=(h, w), mode="bilinear", align_corners=False))

        if self.use_global:
            # Broadcast, not interpolate: upsampling a 1x1 map is a constant fill,
            # and `expand` is free where a Resize is not.
            branches.append(F.adaptive_avg_pool2d(x, 1).expand(-1, -1, h, w))
        return branches


class AdjustablePoolingLowPass(nn.Module):
    """`PoolingBranchLowPass` driven by a single continuous `cutoff` scalar.

    The analysis counterpart of `AdjustableLowPass`: same softmax-of-a-parabola
    weighting, so the two designs are swept over a comparable knob and the
    resulting transfer functions are measured the same way. In the deployed
    block the weights come from a tiny network instead (see
    `PoolingBranchMining` in adaptive.py), exactly as they do for the pyramid.
    """

    def __init__(self, channels: int, num_pool_levels: int = 3,
                 temperature: float = 0.35, variant: str = "blur",
                 use_identity: bool = True, use_global: bool = True,
                 fine_blurs: int = 0, padding_mode: str = "replicate"):
        super().__init__()
        self.branches = PoolingBranchLowPass(
            channels, num_pool_levels, variant=variant, use_identity=use_identity,
            use_global=use_global, fine_blurs=fine_blurs, padding_mode=padding_mode)
        self.num_levels = self.branches.num_branches
        self.temperature = temperature
        self.register_buffer("level_index",
                             torch.arange(self.num_levels, dtype=torch.float32))

    def blend_weights(self, cutoff: float, device: torch.device | None = None):
        idx = self.level_index if device is None else self.level_index.to(device)
        logits = -((idx - cutoff) ** 2) / self.temperature
        return torch.softmax(logits, dim=0)

    def forward(self, x: torch.Tensor, cutoff: float):
        branches = self.branches(x)
        weights = self.blend_weights(cutoff, device=x.device)
        low = sum(w * b for w, b in zip(weights, branches))
        return low, weights
