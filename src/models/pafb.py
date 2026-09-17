"""PAFB -- Pyramid Adaptive Frequency Block, wired for this repo's student.

WHAT THIS FILE IS. A thin, auditable adapter around the vendored
`src/models/spatial_lowpass/` package (a byte-for-byte copy of
`/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/spatial_lowpass/`).
The filter design, its branch bank, its weight head and its gating stage are all
upstream's and are NOT re-implemented here. This file adds exactly four things:

  1. a single-argument `forward(x) -> x`-shaped interface, so the block can drop
     into a decoder stage the way every other block in `src/models/` does;
  2. a `mode` switch, `"scalar"` vs `"spatial"`, described below;
  3. a `weight_norm` switch -- `"signorm"` (default, export-legal),
     `"softmax"` (upstream's, FORBIDDEN by the gate) and `"expdiv"`;
  4. a `gate_reduce` switch, which is how the two channel/spatial MAX reductions
     in upstream's stage 2 are lowered. See OP LEGALITY.

  The vendored package itself is STILL byte-identical to upstream. Every
  substitution below is done by subclassing an upstream module and replacing
  its `forward`, exactly as the original port did for the mining stage. Nothing
  under `src/models/spatial_lowpass/` was edited, so the port's AC1
  bit-identity check keeps meaning what it said.

THE TWO MODES, AND THE ONE PROPERTY THAT DIFFERS
------------------------------------------------
Upstream's stage 1 predicts the blend weights from a GLOBALLY POOLED descriptor:

    logits  = rate(GAP(feat))          -> (B, L, 1, 1)
    weights = normalise(logits)
    low     = sum_k weights[:, k] * branch_k

so the cutoff is one number per image per branch, applied identically at every
pixel. Composed with a fixed branch bank, stage 1 is therefore a LINEAR,
SPATIALLY STATIONARY filter whose coefficients happen to be image-dependent.
That is `mode="scalar"`, and it is upstream's design unchanged.

`mode="spatial"` deletes the `GAP` and nothing else:

    logits  = rate(feat)               -> (B, L, H, W)

The same two 1x1 convolutions, the same ReLU, the same parameter tensors of the
same shapes, the same dim=1 normalisation, the same branch bank, the same
`high = feat - low`, the same stage 2. Every branch is already a
full-resolution (B, C, H, W) tensor -- except the global branch, which is
(B, C, 1, 1) and BROADCASTS, see OP LEGALITY item 1 -- so a per-pixel weight map
blends with the identical `Mul` + `Add` the scalar path uses; the scalar path
just happens to broadcast a 1x1 map. The two modes are parameter-identical:
build them under the same seed and their `state_dict()`s match bitwise.

So the pair isolates ONE property: whether the frequency cutoff is allowed to
vary across the image. That is deliberate and it is the point. Our own oracle
says a spatially STATIONARY linear frequency filter ceilings at +0.87 dB on
derain, while PER-PATCH spatial adaptation reaches 2.24 of 3.48 dB. `"scalar"`
is by construction the first case.

  CAVEAT, and it is not small. Only STAGE 1 is stationary in `"scalar"` mode.
  Upstream's stage 2 (`SpatialGate`) already multiplies the low band by a
  per-pixel sigmoid map derived from the high band, so the FULL block is
  spatially varying in both modes. The scalar/spatial contrast measures the
  granularity of the CUTOFF, not the stationarity of the block. Reading a
  scalar-mode result as "the +0.87 dB stationary-filter oracle" would be wrong.

  UPSTREAM DELIBERATELY DID NOT BUILD THIS. `research/design-audit.md` Part 3
  rules per-pixel cutoffs out of scope -- "Per-pixel cutoffs would EXCEED the
  module being replaced ... do not build it into this block" -- on the grounds
  that AdaIR's own adaptivity is one cutoff per image. `mode="spatial"` is
  therefore a deviation from the upstream design, added for this repo's
  experiment, not a feature ported from it.

IDENTITY AT INIT, AND THE GRADIENT TRAP
---------------------------------------
Upstream initialises `para1 = 0`, `para2 = 1`, so `out = fuse(...) * 0 + y * 1`
is an EXACT identity on `y` at step 0. Measured max|out - y| = 0.0.

That is a LayerScale-style zero gate, and it has the same step-0 signature as
this project's DFMG failure: at initialisation `d out / d fuse_out = para1 = 0`,
so every parameter upstream of `para1` -- `fuse`, `proj`, both gates and the
whole mining stage -- receives EXACTLY zero gradient on the first backward.
The difference from DFMG, and the reason this is survivable, is that `para1`
ITSELF has a large gradient (`d out / d para1 = fuse_out != 0`), so the gate
leaves zero on the first optimizer step and the entire block becomes live from
step 1 onward. DFMG's zero-init had no such escape and trained a frozen random
kernel for 90k iterations.

`para1_init` exists so this does not have to be taken on trust. Leave it at
`0.0` for upstream's exact identity; set it to a small value (1e-3) for a
near-identity whose upstream gradients are nonzero at step 0 as well. Both are
verified in the port's check script.

  KNOWN, MEASURED, NOT FIXED HERE -- the cutoff head UNDERFLOWS, it is not
  disconnected. At `para1_init=1e-3`, in `mode="scalar"`, inside the full
  StudentV3 graph, `pafb.dec3.block.mining.rate.{0,2}.weight` come back from
  `backward()` with grad EXACTLY 0.0 in fp32. It is not a broken graph: the
  same head in a standalone block at the same init has |grad| ~ 4.5e-11, and
  raising `para1_init` to 1.0 makes the in-model gradient nonzero and ~1e3 x
  larger. The chain is d loss/d rate ~ para1 * (dL/dout) * (branch spread),
  and at the full-resolution site the branch spread is small because the finest
  branches are nearly equal. See reports/pafb_legalisation.md. This is a
  TRAINING-RECIPE issue (para1_init / lr on the rate head), deliberately NOT
  changed in this file.

OP LEGALITY -- read this before wiring it in
--------------------------------------------
The port as first written added SEVEN new ONNX op types over the s11_w24_kd
baseline, five of them disqualifying: `Softmax` (FORBIDDEN), `ReduceMax`,
`Equal`, `Expand`, `Where` (all UNKNOWN), plus `AveragePool` and `Resize`
(both SUPPORTED, so merely CONDITIONAL). Three substitutions remove all five.

1. `Equal` / `Expand` / `Where` -- DELETED, zero behaviour change.
   `PoolingBranchLowPass.forward` ends with
   `F.adaptive_avg_pool2d(x, 1).expand(-1, -1, h, w)`. Traced with runtime
   `h, w` that lowers to `Shape -> ConstantOfShape -> Equal -> Where -> Expand`
   -- the exact pattern `src/models/student_v3.py:82-93` already records as
   unsupported. `_LegalPoolingBank` drops the `.expand()`: a `(B, C, 1, 1)`
   tensor broadcasts against `(B, C, H, W)` in the subsequent `Mul`/`Add` for
   free. Verified bitwise identical (max|diff| = 0.0).

2. `ReduceMax` -- RE-LOWERED, zero behaviour change (`gate_reduce="maxpool"`,
   the default).
   `SpatialGate` takes a max over CHANNELS and `ChannelGate` an `amax` over the
   two SPATIAL dims. Both are global maxima over a static extent, so both are
   expressible as `MaxPool` with a window equal to that extent -- and `MaxPool`
   is in the curated ALLOWED table AND already in the baseline graph (1 node).
   The spatial one is a plain `F.max_pool2d(x, (H, W))`; the channel one views
   `(B, C, H, W)` as `(B, 1, C, H*W)` and pools a `(C, 1)` window. Both are
   EXACT -- verified bitwise identical (max|diff| = 0.0) -- so unlike the
   precedent in `src/models/separable_band_gate.py:49`, which dropped the max
   branch outright, nothing is approximated here.

   `gate_reduce="mean"` is that SBG-style approximation, kept for measurement
   and for the case where a backend rejects a full-extent MaxPool: the channel
   max becomes a second copy of the channel mean (so the `Conv2d(2, 1, 7)`
   keeps its shape and the parameter count is unchanged) and the `amax` branch
   of `ChannelGate` becomes a second copy of its `avg` branch. It is NOT the
   default because it is a real function change -- measured in
   reports/pafb_legalisation.md at max|diff| ~ 1e-1 on the block output with
   `para1=1`, i.e. ~30% relative RMS, against 0.0 for `"maxpool"`.

3. `Softmax` -- REPLACED, and this one DOES change the function
   (`weight_norm="signorm"`, the default).
   The branch count is static (8 at the sites we use, 7 where `feat_size` trims
   the ladder), so normalise-by-sum can be written with ops the baseline already
   emits: `Sigmoid`, a `Clip` floor, a static `Split`, seven `Add`s and eight
   `Div`s -- `Div` is in the baseline 136 times, `Clip` 24, `Split` 1. Zero new
   op types. What it preserves exactly: the weights sum to 1 (hence DC gain
   1.0, hence the INT8 no-overflow guarantee) and every weight is positive.
   What it does NOT preserve: softmax is peaked and shift-invariant in the
   logits; sigmoid-normalised is neither. At the small logits this head
   produces at init the two agree closely, but they are different functions and
   a trained head could exploit the difference. Numbers in
   reports/pafb_legalisation.md.

   `weight_norm="softmax"` is upstream's and returns the gate to FAIL.
   `weight_norm="expdiv"` is the algebraic rewrite of softmax; it also FAILS
   (it trades `Softmax` for `Exp` + `ReduceSum`, both UNKNOWN). Both are kept
   only so the substitution can be measured against them.

Residual, and unavoidable: `AveragePool` and `Resize` are new op types. Both
are SUPPORTED in the curated table, so they cap the verdict at CONDITIONAL --
they cannot be removed without deleting the pooled branch ladder, which is the
block. The INT8-caution counts (`Slice`, `ReduceMean`, `Div`) also grow, which
is independently CONDITIONAL. CONDITIONAL is the best a block with a pooling
pyramid can score here, and the gate's contract allows training only after a
real AI Hub INT8 job; that job is still outstanding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .spatial_lowpass.adaptive import (
    ChannelGate,
    PoolingBranchMining,
    PyramidAdaptiveFrequencyBlock,
    SpatialGate,
    SpatialPyramidMining,
)
from .spatial_lowpass.pooling_pyramid import PoolingBranchLowPass

__all__ = ["PAFB", "blend_weights", "blend_weight_list"]

# Floor under the sigmoid before the normalise-by-sum, so the denominator can
# never be zero. In fp32 `sigmoid` only flushes to 0 below about -745, but in
# fp16 it does so below about -12, and a 0/0 there would be silent NaN. The
# floor costs one `Clip` (24 already in the baseline) and does NOT break the
# sum-to-1 guarantee, because it is applied BEFORE the sum.
_WEIGHT_FLOOR = 1.0e-4


def blend_weight_list(logits: torch.Tensor, norm: str = "signorm") -> list:
    """Normalise branch logits over dim=1; return the per-branch (B,1,*,*) list.

    The list, not a concatenated tensor, is what the blend actually consumes --
    `low = sum_k w_k * branch_k` -- so returning it avoids a Concat immediately
    followed by eight Slices in the exported graph.

    Three lowerings:

    * ``"signorm"``  `w = clip(sigmoid(l), 1e-4)`, then `w_k / sum_j w_j`.
      Ops: Sigmoid, Clip, Split, 7 x Add, 8 x Div -- all already in the
      baseline graph. The weights sum to 1 by construction. This is NOT
      softmax; see the module docstring.
    * ``"softmax"``  upstream's. Emits ONNX `Softmax`, which the gate holds
      FORBIDDEN.
    * ``"expdiv"``   `exp(l - max l) / sum exp(...)`, the usual overflow-guarded
      rewrite of softmax. Numerically identical to it, and also illegal: it
      emits `Exp` + `ReduceSum`, both UNKNOWN.
    """
    if norm == "signorm":
        w = torch.clamp(torch.sigmoid(logits), min=_WEIGHT_FLOOR)
        parts = list(torch.split(w, 1, dim=1))
        total = parts[0]
        for p in parts[1:]:
            total = total + p
        return [p / total for p in parts]
    if norm == "softmax":
        return list(torch.split(torch.softmax(logits, dim=1), 1, dim=1))
    if norm == "expdiv":
        e = torch.exp(logits - logits.amax(dim=1, keepdim=True))
        return list(torch.split(e / e.sum(dim=1, keepdim=True), 1, dim=1))
    raise ValueError(
        f"weight_norm must be 'signorm', 'softmax' or 'expdiv', got {norm!r}")


def blend_weights(logits: torch.Tensor, norm: str = "signorm") -> torch.Tensor:
    """`blend_weight_list` concatenated back into a (B, L, *, *) tensor.

    Kept because the port's check scripts and the band diagnostics want one
    tensor. The forward path does not use it except to build the optional
    `return_bands` dict, where ONNX dead-code elimination removes it.
    """
    return torch.cat(blend_weight_list(logits, norm), dim=1)


class _LegalPoolingBank(PoolingBranchLowPass):
    """Upstream's branch bank with the global branch's `.expand()` removed.

    Byte-for-byte upstream's `forward` except for the final `use_global`
    branch, which is left at its natural `(B, C, 1, 1)` shape instead of being
    expanded to `(B, C, H, W)`. Every consumer of the list multiplies it by a
    weight and adds it to a full-resolution accumulator, so broadcasting does
    the expand for free and no `Expand`/`Equal`/`Where` reaches the graph.

    The identity branch (or, failing that, a fine-blur or a resized pooled
    branch) is always emitted before the global one, so the accumulator in
    `_mining_forward` is full-resolution by the time the global branch is
    added. That ordering is upstream's and is asserted in `PAFB.__init__`.
    """

    def forward(self, x: torch.Tensor) -> list:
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
            branches.append(
                F.interpolate(cur, size=(h, w), mode="bilinear",
                              align_corners=False))

        if self.use_global:
            # Upstream appends `.expand(-1, -1, h, w)` here. Deleted: the
            # expand is a no-op under broadcasting and lowers to three op types
            # this repo has already recorded as unsupported.
            branches.append(F.adaptive_avg_pool2d(x, 1))
        return branches


class _LegalSpatialGate(SpatialGate):
    """Upstream's H->L gate, channel MAX re-lowered off `ReduceMax`.

    `pafb_reduce="maxpool"` (default) is EXACT: max over C of a (B,C,H,W)
    tensor is a `(C, 1)`-window MaxPool of the same tensor viewed as
    (B, 1, C, H*W). `pafb_reduce="mean"` substitutes a second copy of the
    channel mean, which is the `separable_band_gate.py:49` precedent and is an
    approximation; the `Conv2d(2, 1, 7)` is untouched either way, so the
    parameter count is identical.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        if self.pafb_reduce == "maxpool":
            # int() on every extent, deliberately: under `torch.jit.trace` a raw
            # `x.shape[i]` stays a traced Long and the kernel size becomes a
            # dynamic `prim::ListConstruct`, which torch.onnx.export refuses
            # outright ("Please try to make things (e.g. kernel sizes) static").
            # Forcing a Python int bakes them in as constants, which is what a
            # static-shape NPU graph needs anyway.
            b, c, h, w = (int(v) for v in x.shape)
            mx = F.max_pool2d(x.reshape(b, 1, c, h * w),
                              kernel_size=(c, 1)).reshape(b, 1, h, w)
        else:
            mx = mean
        return torch.sigmoid(self.spatial(torch.cat([mx, mean], dim=1)))


class _LegalChannelGate(ChannelGate):
    """Upstream's L->H gate, spatial `amax` re-lowered off `ReduceMax`.

    `pafb_reduce="maxpool"` (default) is EXACT: `amax` over the two spatial
    dims is a full-extent `MaxPool`. Upstream's own comment says it deliberately
    avoided `adaptive_max_pool2d` because that exports as `GlobalMaxPool`; a
    static-kernel `max_pool2d` exports as `MaxPool`, which is both in the
    curated ALLOWED table and already in our baseline graph.
    `pafb_reduce="mean"` reuses the average branch, i.e. `sigmoid(2*mlp(avg))`.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        if self.pafb_reduce == "maxpool":
            mx = self.mlp(F.max_pool2d(
                x, kernel_size=(int(x.shape[-2]), int(x.shape[-1]))))
        else:
            mx = avg
        return torch.sigmoid(avg + mx)


def _mining_forward(self, x: torch.Tensor):
    """Upstream's stage-1 forward with TWO visible substitutions.

    Upstream (`PoolingBranchMining.forward`, `SpatialPyramidMining.forward`):

        weights = softmax(self.rate(F.adaptive_avg_pool2d(feat, 1)), dim=1)
        low     = sum_k weights[:, k:k+1] * branches[k]

    Here (a) the descriptor fed to `self.rate` is `feat` itself when
    `self.pafb_spatial` is True and `GAP(feat)` when it is False -- the
    scalar/spatial switch, unchanged from the original port -- and (b) the
    dim=1 normalisation is `self.pafb_weight_norm`, which defaults to the
    export-legal `"signorm"` rather than `softmax`. `self.proj`, `self.rate`,
    the branch bank and `high = feat - low` are untouched, which is what keeps
    the scalar/spatial pair a one-variable comparison: both modes use the same
    normalisation, so the substitution cancels out of that contrast.
    """
    feat = self.proj(x)
    descriptor = feat if self.pafb_spatial else F.adaptive_avg_pool2d(feat, 1)
    ws = blend_weight_list(self.rate(descriptor), self.pafb_weight_norm)
    branches = (self.branches(feat) if hasattr(self, "branches")
                else self.pyramid(feat))
    low = ws[0] * branches[0]
    for k in range(1, self.num_levels):
        low = low + ws[k] * branches[k]
    return low, feat - low, torch.cat(ws, dim=1)


class _PoolingMining(PoolingBranchMining):
    """`PoolingBranchMining`, weights optionally per-pixel. No new parameters."""

    forward = _mining_forward


class _PyramidMining(SpatialPyramidMining):
    """`SpatialPyramidMining`, weights optionally per-pixel. No new parameters."""

    forward = _mining_forward


class PAFB(nn.Module):
    """Pyramid Adaptive Frequency Block as a decoder-stage drop-in.

    Args:
        dim: channel count of the feature this block refines. `forward` returns
            a tensor of exactly this shape.
        mode: ``"scalar"`` for upstream's one-cutoff-per-image head,
            ``"spatial"`` for a per-pixel H x W cutoff map. See the module
            docstring -- this is the only property that differs.
        mining: ``"pooling"`` (upstream's default and measured best: identity +
            2 fine blurs + pooled ladder + global average) or ``"pyramid"``
            (the L blurred pyramid levels).
        num_levels: upstream's level count. With ``mining="pooling"`` the pooled
            ladder is one shorter, so 5 gives pool2/4/8/16 plus identity, two
            fine blurs and the global branch.
        in_dim: channels of the tensor the bands are mined FROM. Defaults to
            `dim`, i.e. the block mines from the feature it is refining, which
            is what a single-argument decoder drop-in requires. Pass `in_dim=3`
            and call `forward(feat, ref=degraded_rgb)` to reproduce AdaIR's
            "always re-mine from the raw input" behaviour instead.
        feat_size: spatial size of the feature at this decoder stage, as an int
            or an (H, W) pair (the smaller side is used). Supplying it drops
            pooled branches that would decimate to 1x1 and duplicate the global
            branch (upstream `pool_levels_for`).

            NOT OPTIONAL BELOW 16 PX, and this is a hard failure, not a
            degradation. With the default `num_levels=5` the pooled ladder is
            four deep, so a feature map whose shorter side is under 16 px
            decimates to 0 and `AvgPool2d` raises
            "Given input size: (Cx2x1). Calculated output size: (Cx1x0)".
            Measured: 16x16 is fine, 17x9 raises. Upstream never hit this
            because it only ever built the block at 16x16 and above. Pass
            `feat_size` and the ladder is capped for you.
        para1_init: the LayerScale residual gate. 0.0 is upstream's exact
            identity at init; a small nonzero value gives a near-identity whose
            upstream parameters have nonzero gradient at step 0. See the
            docstring note on the cutoff head underflowing at 1e-3.
        weight_norm: ``"signorm"`` (default, export-legal), ``"softmax"``
            (upstream's, FORBIDDEN) or ``"expdiv"`` (also illegal). See the
            module docstring.
        gate_reduce: ``"maxpool"`` (default, exact) or ``"mean"`` (an
            approximation). How stage 2's two MAX reductions avoid `ReduceMax`.

    Shape:
        ``forward(x)``            -> same shape as ``x``, (B, dim, H, W).
        ``forward(x, ref)``       -> same, with the bands mined from ``ref``
                                     (bilinearly resized to ``x``'s H, W by
                                     upstream's own forward).
    """

    def __init__(self, dim: int, mode: str = "spatial", mining: str = "pooling",
                 num_levels: int = 5, in_dim: int | None = None,
                 reduction: int = 8,
                 feat_size: int | tuple[int, int] | None = None,
                 para1_init: float = 0.0, weight_norm: str = "signorm",
                 gate_reduce: str = "maxpool") -> None:
        super().__init__()
        if mode not in ("scalar", "spatial"):
            raise ValueError(f"mode must be 'scalar' or 'spatial', got {mode!r}")
        if weight_norm not in ("signorm", "softmax", "expdiv"):
            raise ValueError("weight_norm must be 'signorm', 'softmax' or "
                             f"'expdiv', got {weight_norm!r}")
        if gate_reduce not in ("maxpool", "mean"):
            raise ValueError(
                f"gate_reduce must be 'maxpool' or 'mean', got {gate_reduce!r}")
        self.dim = dim
        self.mode = mode
        self.mining_kind = mining
        self.weight_norm = weight_norm
        self.gate_reduce = gate_reduce
        self.in_dim = dim if in_dim is None else in_dim
        # Upstream's `pool_levels_for` takes one int; a non-square feature map
        # is capped by its shorter side, which is the side that runs out first.
        if isinstance(feat_size, (tuple, list)):
            feat_size = int(min(feat_size))

        # Upstream's block, built exactly as upstream builds it. Constructing it
        # first and then retyping `.mining` keeps the parameter-creation order
        # -- and therefore the RNG draw -- identical between the two modes, so
        # scalar and spatial start from bitwise-identical weights. The same
        # trick carries the three export-legality substitutions: every one of
        # them replaces a `forward`, never a parameter, so the state_dict and
        # the parameter count are untouched by all of this.
        self.block = PyramidAdaptiveFrequencyBlock(
            dim=dim, num_levels=num_levels, in_dim=self.in_dim,
            reduction=reduction, mining=mining, feat_size=feat_size)

        m = self.block.mining
        m.__class__ = _PoolingMining if mining == "pooling" else _PyramidMining
        m.pafb_spatial = (mode == "spatial")
        m.pafb_weight_norm = weight_norm

        if hasattr(m, "branches"):
            bank = m.branches
            bank.__class__ = _LegalPoolingBank
            # `_LegalPoolingBank` relies on the global branch being LAST and on
            # at least one full-resolution branch preceding it, so that the
            # blend accumulator is (B, C, H, W) before the (B, C, 1, 1) global
            # branch broadcasts into it. Upstream always satisfies this; assert
            # it rather than assume it, because a future upstream re-vendor
            # that reorders the bank would otherwise silently produce a
            # (B, C, 1, 1) output.
            if bank.use_global and bank.num_branches < 2:
                raise ValueError(
                    "the expand-free global branch needs at least one "
                    "full-resolution branch ahead of it")

        # --- dead-ReLU fix on the cutoff head -------------------------------
        # `mining.rate` ships as Conv(bias=False) -> ReLU -> Conv(bias=False)
        # with hidden = max(1, dim // reduction). At dim 24 / reduction 8 that
        # is THREE unbiased units, and if all three start negative the ReLU is
        # identically zero: rate.2 gets no gradient, rate.0 is blocked by the
        # ReLU, and no bias exists to recover. Measured dead on 2/12 seeds at
        # dec3, with grad exactly 0.0 iff all units are dead. A dead head means
        # logits == 0, i.e. a FIXED UNIFORM blend -- the block still filters but
        # the adaptive cutoff, the point of the arm, is inert.
        #
        # Widen to at least 4 units AND add biases. No new op type (Conv with
        # bias is already everywhere); a few dozen parameters per site.
        _rate = self.block.mining.rate
        _old_in = _rate[0].in_channels
        _old_out = _rate[2].out_channels
        _hidden = max(4, _old_in // reduction)
        if _hidden != _rate[0].out_channels or _rate[0].bias is None:
            self.block.mining.rate = nn.Sequential(
                nn.Conv2d(_old_in, _hidden, 1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(_hidden, _old_out, 1, bias=True),
            )
            # Zero the output bias so a fresh head still starts at logits == 0,
            # i.e. a uniform blend -- the same starting point as upstream, but
            # now reachable back out of.
            nn.init.zeros_(self.block.mining.rate[2].bias)
            # A POSITIVE input bias, so every hidden unit starts on the live
            # side of the ReLU. Adding bias alone was not enough: when a unit
            # is dead the ReLU blocks rate[0].bias too, so it cannot lift
            # itself out -- only rate[2].bias stays live. Measured 2/12 seeds
            # still dead at step 0 with bias=0 init. The weights stay RANDOM so
            # the four units remain distinct; zero-initialising them would make
            # all four identical and collapse them to one, which is the failure
            # mode already recorded for the routing experts.
            nn.init.constant_(self.block.mining.rate[0].bias, 0.1)

        self.block.spatial_gate.__class__ = _LegalSpatialGate
        self.block.spatial_gate.pafb_reduce = gate_reduce
        self.block.channel_gate.__class__ = _LegalChannelGate
        self.block.channel_gate.pafb_reduce = gate_reduce

        if para1_init != 0.0:
            nn.init.constant_(self.block.para1, para1_init)

    @property
    def num_branches(self) -> int:
        return int(self.block.mining.num_levels)

    def forward(self, x: torch.Tensor, ref: torch.Tensor | None = None,
                return_bands: bool = False):
        return self.block(x if ref is None else ref, x, return_bands=return_bands)

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, mode={self.mode}, mining={self.mining_kind}, "
                f"branches={self.num_branches}, in_dim={self.in_dim}, "
                f"weight_norm={self.weight_norm}, gate_reduce={self.gate_reduce}")
