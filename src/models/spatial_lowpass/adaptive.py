# ---------------------------------------------------------------------------
# VENDORED, UNMODIFIED, from the Spatial-Lowpass-Filter project.
#   origin : /home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/spatial_lowpass/adaptive.py
#   copied : 2026-09-17  (source md5 60d46e43dbdedd5d54a3955d683b3f5d)
#   by     : the PAFB port; see src/models/pafb.py for the block this repo
#            actually instantiates.
#
# Everything below this header is a byte-for-byte copy of the origin file.
# Do NOT edit it here -- edit upstream and re-vendor, or the two copies drift
# and the bit-identity check in /tmp/pafbbuild_identity.py starts lying.
# ---------------------------------------------------------------------------
"""PAFB -- Pyramid Adaptive Frequency Block.

An FFT-free replacement for AdaIR's Adaptive Frequency Learning Block
(`FreModule` in c-yn/AdaIR, net/model.py). It keeps AdaIR's two-stage shape --
mine a low/high pair from the degraded input, then let the two bands modulate
each other and the decoder feature -- and changes only what has to change to run
on a Qualcomm Hexagon NPU through QNN.

Stage 1, SPFM (Spatial Pyramid Frequency Mining), replaces AdaIR's FFT mining:

    AdaIR                                   PAFB
    ------------------------------------    ------------------------------------
    GAP -> 1x1 -> GELU -> 1x1 -> sigmoid    GAP -> 1x1 -> ReLU -> 1x1 -> softmax
      -> 2 scalars (t_h, t_w)                 -> L level weights
    rectangular box mask in shifted FFT     softmax-weighted blend of L Gaussian
      -> low = |IFFT(F .* M)|                 pyramid levels
      -> high = |IFFT(F .* (1-M))|          -> low = sum_k w_k * level_k
                                            -> high = feat - low

Three consequences of that swap, all measured in results/split_fidelity.json:

* `high = feat - low` is exact, so low + high == feat to floating-point
  precision. AdaIR's `torch.abs()` on the inverse transform is a pointwise
  nonlinearity, so its two branches do not re-add to the input (measured
  reconstruction error 0.13-0.30 on real images) and overlap heavily
  (branch correlation 0.67-0.77 where an ideal split gives 0).
* The passband is isotropic. AdaIR's box is rectangular, hence anisotropic by
  construction, with axis-aligned ringing.
* The cutoff knob is data, not graph structure. Every cutoff runs the identical
  operator graph with different scalar weights, which is what lets the whole
  block compile once, statically -- see research/pyramid-vs-gaussian.md for why
  an adjustable-sigma Gaussian cannot do this.

Stage 2, FMoM, is AdaIR's own bidirectional gating (SpatialGate / ChannelGate).
It contains no FFT and is kept. AdaIR's three Restormer-style channel
cross-attention layers around it are replaced by concat + 1x1 fusion, because
the backbone here is NAFNet, whose entire premise is that restoration does not
need attention or exp-based activations; softmax over C x C tensors is also the
pattern QNN's static-shape compiler handles worst.

Operator inventory (all confirmed supported by the QNN execution provider):
Conv2d incl. depthwise, AvgPool2d, GlobalAveragePool, ReduceMax, ReduceMean,
bilinear Resize with a static size, Pad, Slice, Concat, Sigmoid, ReLU, Softmax,
and elementwise add/sub/mul. No FFT, no complex tensors, no dynamic shapes.
scripts/verify_block.py exports the block and checks this claim rather than
trusting it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooling_pyramid import PoolingBranchLowPass, pool_levels_for
from .pyramid import SpatialLowPassPyramid


class SpatialGate(nn.Module):
    """H->L unit, as in AdaIR: where the high band is active, let the low band through."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([x.max(dim=1, keepdim=True)[0],
                            x.mean(dim=1, keepdim=True)], dim=1)
        return torch.sigmoid(self.spatial(pooled))


class ChannelGate(nn.Module):
    """L->H unit, as in AdaIR: the low band decides which channels of the high band matter."""

    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, dim // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        # amax, not adaptive_max_pool2d: the latter exports as ONNX GlobalMaxPool,
        # which the QNN execution provider does not support, while amax over the
        # spatial dims exports as ReduceMax, which it does. Numerically identical.
        mx = self.mlp(x.amax(dim=(-2, -1), keepdim=True))
        return torch.sigmoid(avg + mx)


class SpatialPyramidMining(nn.Module):
    """Stage 1: predict a per-image cutoff and split a feature map with it.

    The cutoff is predicted as `num_levels` logits from a globally pooled
    descriptor and softmaxed into blend weights. This matches AdaIR's own
    adaptivity granularity -- one cutoff per image, applied to every channel and
    every pixel -- rather than exceeding it; AdaIR predicts two globally pooled
    scalars in exactly the same way.

    Softmax weights are what keep the DC gain at exactly 1.0 regardless of the
    predicted cutoff, which matters both because this sits in a residual decoder
    path and because summing L unnormalised levels is what overflows INT8.
    """

    def __init__(self, in_dim: int, dim: int, num_levels: int = 5, reduction: int = 8):
        super().__init__()
        self.num_levels = num_levels
        self.proj = nn.Conv2d(in_dim, dim, 3, padding=1, bias=False)
        self.pyramid = SpatialLowPassPyramid(dim, num_levels)
        hidden = max(1, dim // reduction)
        # ReLU, not AdaIR's GELU: GELU needs exp(), which integer-only NPU
        # backends implement by lookup table at a cost in both latency and
        # quantisation error.
        self.rate = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, num_levels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.proj(x)
        logits = self.rate(F.adaptive_avg_pool2d(feat, 1))      # (B, L, 1, 1)
        weights = torch.softmax(logits, dim=1)
        levels = self.pyramid(feat)                             # L x (B, dim, H, W)
        low = sum(weights[:, k:k + 1] * levels[k] for k in range(self.num_levels))
        return low, feat - low, weights


class PoolingBranchMining(nn.Module):
    """Stage 1, alternative branch set (`spatial_lowpass/pooling_pyramid.py`).

    Identical to `SpatialPyramidMining` -- same predicted-weights head, same
    softmax, same `high = feat - low` -- except for which branches the weights
    mix. This one adds the two endpoints the pyramid's branch set cannot express,
    plus two fine branches that keep the gentle end of the range reachable:

    * an **identity branch**, so `low = feat` and `high = 0` is reachable, i.e.
      the block can learn to leave a feature map unsplit at some scale rather
      than being forced to remove at least sigma ~0.75 of detail;
    * a **global-average branch**, the exact zero-frequency limit, which reaches
      the whole feature map at any resolution;
    * **two fine branches** made by repeating the same fixed 3x3 binomial blur at
      full resolution (sigma ~0.75 and ~1.06). Without them the basis jumps
      straight from all-pass to sigma 2, and a blend of those two is a passband
      pedestal rather than a gentle low-pass -- 53.7% relative error against a
      true sigma 1 Gaussian, against 2.4% with them (results/basis_fidelity.json).

    Note what these fine branches are NOT: a Gaussian whose kernel width is a
    function of sigma. Every convolution here uses the one fixed 3x3 kernel, so
    no part of the compiled graph depends on the cutoff. That distinction is the
    whole reason an adjustable sigma has to become an adjustable blend.

    Measured against `SpatialPyramidMining` (results/option_a_comparison.json and
    results/basis_fidelity.json, written up in
    research/option-a-pooling-branches.md): wider adjustable range (sigma 0.25 ->
    unbounded against 0.75 -> 15.25), lower aliasing (<=0.67% against <=0.87%),
    lower high-branch leakage at matched cutoffs (10.8% against 12.7%), and a
    lower mean error against true Gaussians across sigma 1-16 (6.8% against
    7.5%), for 63.3 against 42.3 MACs/px/ch -- the extra cost being the two
    full-resolution fine blurs.
    """

    def __init__(self, in_dim: int, dim: int, num_pool_levels: int = 4,
                 reduction: int = 8, variant: str = "blur2", fine_blurs: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, dim, 3, padding=1, bias=False)
        self.branches = PoolingBranchLowPass(dim, num_pool_levels, variant=variant,
                                             fine_blurs=fine_blurs)
        self.num_levels = self.branches.num_branches
        hidden = max(1, dim // reduction)
        self.rate = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, self.num_levels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.proj(x)
        weights = torch.softmax(self.rate(F.adaptive_avg_pool2d(feat, 1)), dim=1)
        branches = self.branches(feat)
        low = sum(weights[:, k:k + 1] * branches[k] for k in range(self.num_levels))
        return low, feat - low, weights


class PyramidAdaptiveFrequencyBlock(nn.Module):
    """The full block. Drop-in for AdaIR's `FreModule(dim, num_heads, bias)`.

    Call signature matches AdaIR's: `forward(x, y)` where `x` is the original
    degraded image and `y` the decoder feature to be refined. Like AdaIR, the
    bands are always re-mined from the raw input at each scale rather than from
    evolving decoder features.

    `para1`/`para2` are AdaIR's LayerScale-style residual weights, initialised to
    0 and 1, so the block starts as an exact identity on `y` and training decides
    how much of the frequency branch to admit.

    `mining` selects the branch set of stage 1. Both options predict their blend
    weights the same way and differ only in what they blend:

    * ``"pyramid"``  -- `SpatialPyramidMining`, `num_levels` blurred pyramid levels.
    * ``"pooling"``  -- `PoolingBranchMining`, the same ladder plus an identity
      branch, a global-average branch, and two full-resolution fine blurs.
      Measured best of every deployable design in research/design-audit.md, and
      the default.

    `feat_size` is the spatial size of `y` at this decoder scale. Supplying it
    trims pooled branches that would decimate to 1x1 and therefore duplicate the
    global branch -- at the 16x16 latent scale that removes one branch for free.
    Leaving it None keeps the full ladder at every scale.
    """

    def __init__(self, dim: int, num_levels: int = 5, in_dim: int = 3,
                 reduction: int = 8, mining: str = "pooling",
                 feat_size: int | None = None):
        super().__init__()
        if mining == "pooling":
            # num_levels is the pyramid's level count; the pooled ladder is one
            # shorter, so the default 5 gives pool2/4/8/16 plus the identity and
            # global branches -- the exact configuration measured as
            # "option_a_full" in results/option_a_comparison.json.
            pooled = max(1, num_levels - 1)
            if feat_size is not None:
                # At the deepest decoder scale the coarsest pooled branch
                # decimates to 1x1 and becomes the global branch exactly, so
                # building it is pure waste. Pass the feature size to drop it.
                pooled = min(pooled, pool_levels_for(feat_size, pooled))
            self.mining = PoolingBranchMining(in_dim, dim, pooled, reduction)
        elif mining == "pyramid":
            self.mining = SpatialPyramidMining(in_dim, dim, num_levels, reduction)
        else:
            raise ValueError(f"mining must be 'pooling' or 'pyramid', got {mining!r}")
        self.spatial_gate = SpatialGate()
        self.channel_gate = ChannelGate(dim)
        self.proj = nn.Conv2d(dim, dim, 1)
        # Concat + 1x1 replaces AdaIR's channel cross-attention: no softmax over
        # a C x C matrix, no L2 normalisation, and a static operator graph.
        self.fuse = nn.Conv2d(dim * 2, dim, 1, bias=False)
        self.para1 = nn.Parameter(torch.zeros(dim, 1, 1))
        self.para2 = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor,
                return_bands: bool = False):
        h, w = y.shape[-2], y.shape[-1]
        # Static size tuple, never scale_factor: QNN requires shapes fixed at
        # compile time and rejects models with dynamic shapes outright.
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

        low, high, weights = self.mining(x)
        low = low * self.spatial_gate(high)
        high = high * self.channel_gate(low)

        agg = self.proj(low + high)
        out = self.fuse(torch.cat([y, agg], dim=1))
        out = out * self.para1 + y * self.para2
        if return_bands:
            return out, {"low": low, "high": high, "level_weights": weights}
        return out
