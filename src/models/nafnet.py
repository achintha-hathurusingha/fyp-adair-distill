"""Clean-room NAFNet (width-32) student.

Self-contained reimplementation of NAFNet (Chen et al., ECCV 2022) with no
basicsr dependency, so the graph exports cleanly. Block/width defaults follow
the official NAFNet-width32 configuration.

Export notes (relevant to Gate G1):
  * ``LayerNorm2d`` expands to ReduceMean/Sub/Pow/Sqrt/Div — watch on NPU INT8.
  * ``SimpleGate`` is a channel chunk + elementwise multiply (no nonlinearity).
  * Up-sampling uses PixelShuffle -> ONNX ``DepthToSpace``.
Optionally inserts a :class:`ChannelGate` after the stem to smoke-test the
export-critical gate op set (see gate.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.models.gate import ChannelGate
from src.models.norms import LayerNorm2d, build_norm

__all__ = ["LayerNorm2d", "NAFBlock", "NAFNet", "SimpleGate", "build_nafnet"]


class SimpleGate(nn.Module):
    """Split channels in half and multiply the halves (NAFNet's gating)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SigmoidGate(nn.Module):
    """Bounded GLU (Dauphin et al. 2017): a * sigmoid(b). Unlike SimpleGate (a * b) it grows
    only linearly with input scale -- the normalisation-free go/no-go baseline
    (reports/magnet/STATE_2026-09-29.md)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * torch.sigmoid(b)


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020) — student_arch
    experiment, drop-in replacement for NAFNet's SCA (see plan.md).

    Same interface as SCA's `nn.Sequential(AdaptiveAvgPool2d(1), Conv2d(...))`
    — takes the gated feature map, returns a (B,C,1,1) per-channel weight to
    multiply back in, so `NAFBlock.forward()`'s `x * self.sca(x)` line does
    not change at all regardless of which attention variant is selected.

    Differs from SCA in two ways, both deliberate per the literature this
    experiment is testing: a 1D conv across channels (not a 1x1 conv, which
    only reweights per-channel with no cross-channel interaction) and a
    sigmoid (NAFNet's SCA has none — "nonlinear activation free" is the
    point of NAFNet's own design; ECA reintroduces one, which is exactly
    what the ablation is checking the cost/benefit of).

    Kernel size follows ECA-Net's own adaptive formula (odd, near
    log2(channels)) rather than a fixed constant, so it scales sensibly
    across this project's channel range (16 at the shallowest encoder stage
    to 256 at the middle blocks, width=16 family).
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(k, 3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pool(x)                          # (B,C,1,1)
        y = y.squeeze(-1).transpose(-1, -2)        # (B,1,C)
        y = self.conv(y)
        y = self.sigmoid(y)
        return y.transpose(-1, -2).unsqueeze(-1)   # (B,C,1,1)


class NAFBlock(nn.Module):
    """NAFNet residual block: gated depthwise conv + simplified channel attn.

    Args:
        c: channel count.
        dw_expand: depthwise expansion factor.
        ffn_expand: feed-forward expansion factor.
        norm_type: normalisation variant (see :mod:`src.models.norms`).
        attn_type: channel-attention variant — ``"sca"`` (NAFNet's own,
            default, no activation) or ``"eca"`` (student_arch experiment,
            see :class:`ECA`).
    """

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2,
                 norm_type: str = "layernorm2d",
                 attn_type: str = "sca",
                 clamp_bound: float | None = None,
                 deep_clamp_bound: float | None = None,
                 gate_type: str = "simple") -> None:
        super().__init__()
        if gate_type not in ("simple", "sigmoid"):
            raise ValueError(f"Unknown gate_type {gate_type!r}. Supported: 'simple', 'sigmoid'")
        # "sigmoid": bounded GLU gates AND a sigmoid-bounded SCA, so no factor of the block
        # is unbounded (SimpleGate x SCA x SimpleGate is ~degree 8 without a norm).
        self._bounded = gate_type == "sigmoid"
        dw = c * dw_expand
        self.norm1 = build_norm(norm_type, c, clamp_bound=clamp_bound,
                                deep_clamp_bound=deep_clamp_bound)
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.sg = SigmoidGate() if self._bounded else SimpleGate()
        if attn_type == "sca":
            self.sca = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dw // 2, dw // 2, 1),
            )
        elif attn_type == "eca":
            self.sca = ECA(dw // 2)
        elif attn_type == "mdta":
            # MDTA TRANSFORMS rather than gating, so forward() applies it
            # directly instead of multiplying it back in. Not NPU-legal
            # (Softmax, MatMul) -- see src/models/mdta.py.
            from src.models.mdta import MDTA
            self.sca = MDTA(dw // 2)
        else:
            raise ValueError(
                f"Unknown attn_type {attn_type!r}. Supported: 'sca', 'eca', 'mdta'")
        self._attn_transforms = (attn_type == "mdta")
        self.conv3 = nn.Conv2d(dw // 2, c, 1)

        self.norm2 = build_norm(norm_type, c, clamp_bound=clamp_bound,
                                deep_clamp_bound=deep_clamp_bound)
        ffn = c * ffn_expand
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv2(self.conv1(x))
        x = self.sg(x)
        # SCA/ECA return a per-channel multiplier; MDTA returns the mixed
        # tensor itself. Multiplying an MDTA output back in would square it.
        if self._attn_transforms:
            x = self.sca(x)
        else:
            x = x * (torch.sigmoid(self.sca(x)) if self._bounded else self.sca(x))
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    """NAFNet U-shaped restoration network.

    Args:
        img_channels: Input/output channels (3 for RGB).
        width: Base feature width (32 for the width-32 student).
        enc_blk_nums: Number of NAFBlocks per encoder stage.
        middle_blk_num: Number of NAFBlocks in the bottleneck.
        dec_blk_nums: Number of NAFBlocks per decoder stage.
        use_gate: If True, insert a :class:`ChannelGate` after the stem conv
            (Gate G1 smoke-test hook; a placeholder for Phase-02 gating).
        gate_reduction: Reduction factor for the inserted gate.
        norm_type: Normalisation used in every block (see
            :mod:`src.models.norms`).
        full_res_norm_type: Optional override applied ONLY to the
            full-resolution stages (encoder level 0 and the matching decoder
            level). This is variant **N-F**: on-device profiling showed the
            four full-resolution norms alone account for ~40% of NPU cycles,
            because normalisation cost is per-element. Replacing just those
            with a cheap norm targets most of the cost while leaving deeper
            stages — where normalisation is nearly free — untouched.
    """

    def __init__(self, img_channels: int = 3, width: int = 32,
                 enc_blk_nums: list[int] | None = None, middle_blk_num: int = 12,
                 dec_blk_nums: list[int] | None = None, *, use_gate: bool = False,
                 gate_reduction: int = 4, norm_type: str = "layernorm2d",
                 attn_type: str = "sca",
                 use_degradation_head: bool = False,
                 use_decoder_degradation_head: bool = False,
                 use_freq_gate: bool = False,
                 use_dcp_prior: bool = False,
                 use_strip_pool: bool = False,
                 use_oriented_streak: bool = False,
                 full_res_norm_type: str | None = None,
                 clamp_bound: float | None = None,
                 enc_clamp_stages: list[int] | None = None,
                 deep_clamp_bound: float | None = None,
                 gate_type: str = "simple",
                 block_type: str = "naf") -> None:
        super().__init__()
        if block_type not in ("naf", "mag"):
            raise ValueError(f"Unknown block_type {block_type!r}. Supported: 'naf', 'mag'")

        def mk(ch: int, nt: str) -> nn.Module:
            if block_type == "mag":
                from src.models.mag import MAGBlock
                return MAGBlock(ch, norm_type=nt, clamp_bound=clamp_bound,
                                deep_clamp_bound=deep_clamp_bound)
            return NAFBlock(ch, norm_type=nt, attn_type=attn_type, clamp_bound=clamp_bound,
                            deep_clamp_bound=deep_clamp_bound, gate_type=gate_type)
        self.attn_type = attn_type
        self.use_degradation_head = use_degradation_head
        self.use_decoder_degradation_head = use_decoder_degradation_head
        self.use_freq_gate = use_freq_gate
        self.use_dcp_prior = use_dcp_prior
        self.use_strip_pool = use_strip_pool
        self.use_oriented_streak = use_oriented_streak
        self.last_degradation_logits: torch.Tensor | None = None
        enc_blk_nums = enc_blk_nums or [2, 2, 4, 8]
        dec_blk_nums = dec_blk_nums or [2, 2, 2, 2]
        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError("enc and dec must have equal stage counts, "
                             f"got {len(enc_blk_nums)} vs {len(dec_blk_nums)}")
        self.norm_type = norm_type
        self.full_res_norm_type = full_res_norm_type
        self.clamp_bound = clamp_bound
        self.enc_clamp_stages = tuple(enc_clamp_stages or ())
        self.deep_clamp_bound = deep_clamp_bound
        for s in self.enc_clamp_stages:
            if not 0 <= s < len(enc_blk_nums):
                raise ValueError(
                    f"enc_clamp_stages {list(self.enc_clamp_stages)} names stage "
                    f"{s}, but there are only {len(enc_blk_nums)} encoder stages")
            if s == 0 and full_res_norm_type is not None:
                raise ValueError(
                    "encoder stage 0 already uses full_res_norm_type "
                    f"({full_res_norm_type!r}); clamping it there too would "
                    "silently discard that override")

        def stage_norm(stage_idx: int, n_stages: int, *, decoder: bool) -> str:
            """Norm for a stage; level 0 is full resolution at both ends."""
            level = (n_stages - 1 - stage_idx) if decoder else stage_idx
            if level == 0 and full_res_norm_type is not None:
                return full_res_norm_type
            # Deep-stage clamp insurance (F10): applies to encoder stages only.
            # The decoder's exposure is dec3, which full_res_norm_type already
            # covers with affine_clamp.
            if not decoder and level in self.enc_clamp_stages:
                return "layernorm2d_clamp"
            return norm_type

        # reports/student_theory_review/lit_review.md: a zero-learned-param,
        # spatially-varying physical prior (Koschmieder atmospheric
        # scattering model / He-Sun-Tang dark channel prior) concatenated as
        # an extra input channel, targeting dehaze specifically -- the task
        # furthest behind the teacher on every measurement so far
        # (reports/kd_feature_multitask/cond_regression.md). AdaIR has no
        # equivalent: it learns haze removal purely from data.
        self.intro = nn.Conv2d(img_channels + (1 if use_dcp_prior else 0),
                               width, 3, padding=1)
        self.gate = ChannelGate(width, gate_reduction) if use_gate else None
        self.ending = nn.Conv2d(width, img_channels, 3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        n_stages = len(enc_blk_nums)
        for i, n in enumerate(enc_blk_nums):
            nt = stage_norm(i, n_stages, decoder=False)
            self.encoders.append(nn.Sequential(
                *[mk(chan, nt) for _ in range(n)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, stride=2))
            chan *= 2

        self.middle_blks = nn.Sequential(
            *[mk(chan, norm_type) for _ in range(middle_blk_num)])

        # reports/student_theory_review/lit_review.md section 5: a
        # controlled backbone comparison (arXiv:2310.11881) found NAFNet
        # loses to Restormer by 1.7-2.9dB specifically on derain/dehaze,
        # attributed to depthwise convolution's weak "large-range/global
        # information" capability -- placed at the bottleneck (lowest
        # resolution, most semantic representation, cheapest place to add
        # this) rather than per-decoder-stage. Zero-init inside the module:
        # identity at init.
        self.strip_pool = None
        if use_strip_pool:
            from src.models.theory_blocks import StripPoolingGate
            self.strip_pool = StripPoolingGate(chan)

        # kd_feature_multitask (see reports/kd_feature_multitask/plan.md):
        # opt-in auxiliary degradation classifier + FiLM conditioning on
        # middle_blks' output. `chan` here is exactly middle_blks' channel
        # count (the loop above doubles it per stage same as the encoders).
        #
        # RETIRED DESIGN, kept only so B0V2-KD-FEAT-COND's config stays
        # reproducible: modulating middle_blks itself made every task worse
        # and the gap widened over training (reports/kd_feature_multitask/
        # cond_regression.md) -- it fights the feature-KD loss, which reads
        # this exact tensor. Use use_decoder_degradation_head instead.
        if use_degradation_head and use_decoder_degradation_head:
            raise ValueError(
                "use_degradation_head and use_decoder_degradation_head are "
                "mutually exclusive -- the first is the retired, regressed "
                "design (cond_regression.md), the second replaces it.")
        self.degradation_head = None
        if use_degradation_head:
            from src.models.degradation_head import DegradationHead
            self.degradation_head = DegradationHead(chan)

        # v2 (see reports/kd_feature_multitask/plan_v2_decoder_film.md):
        # classifies off middle_blks read-only, FiLM-conditions each decoder
        # stage instead -- never writes to the tensor feature-KD reads.
        # `decoder_channels` mirrors the halving the decoder-building loop
        # below performs, computed here (before that loop mutates `chan`)
        # since the head needs the full list up front.
        self.decoder_degradation_head = None
        if use_decoder_degradation_head:
            from src.models.decoder_degradation_head import DecoderDegradationHead
            decoder_channels = []
            c = chan
            for _ in dec_blk_nums:
                c //= 2
                decoder_channels.append(c)
            self.decoder_degradation_head = DecoderDegradationHead(
                chan, decoder_channels)

        # reports/student_theory_review/lit_review.md: one LaplacianFrequencyGate
        # per decoder stage -- a spatially-localized, NPU-safe (no FFT)
        # substitute for AdaIR's own frequency modulation (FreModule), which
        # cannot be exported to any mobile NPU backend (torch.fft has no
        # QNN/TFLite op). Zero-init inside the module, so this is the
        # identity map until training moves it off that init, same
        # stabilization pattern as every other opt-in addition here.
        self.freq_gates = None
        if use_freq_gate:
            from src.models.theory_blocks import LaplacianFrequencyGate
            decoder_channels = []
            c = chan
            for _ in dec_blk_nums:
                c //= 2
                decoder_channels.append(c)
            self.freq_gates = nn.ModuleList(
                LaplacianFrequencyGate(c) for c in decoder_channels)

        # reports/student_theory_review/lit_review.md section 6: a
        # mathematically rain-specific block (Kang et al. 2012 / Li et al.
        # 2016 rain-layer decomposition + Freeman & Adelson 1991 steerable
        # filters), one per decoder stage -- streak texture reconstruction
        # is a progressive, resolution-dependent process, same placement
        # rationale as freq_gates. Zero-init inside the module.
        self.streak_gates = None
        if use_oriented_streak:
            from src.models.theory_blocks import OrientedStreakGate
            decoder_channels = []
            c = chan
            for _ in dec_blk_nums:
                c //= 2
                decoder_channels.append(c)
            self.streak_gates = nn.ModuleList(
                OrientedStreakGate(c) for c in decoder_channels)

        for i, n in enumerate(dec_blk_nums):
            nt = stage_norm(i, len(dec_blk_nums), decoder=True)
            self.ups.append(nn.Sequential(
                nn.Conv2d(chan, chan * 2, 1, bias=False),
                nn.PixelShuffle(2),
            ))
            chan //= 2
            self.decoders.append(nn.Sequential(
                *[mk(chan, nt) for _ in range(n)]))

        self.padder_size = 2 ** len(enc_blk_nums)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        """Restore ``inp`` of shape ``(N, C, H, W)``; global residual applied."""
        _, _, h, w = inp.shape
        inp = self._pad(inp)

        if self.use_dcp_prior:
            from src.models.theory_blocks import dark_channel_prior
            x = self.intro(torch.cat([inp, dark_channel_prior(inp)], dim=1))
        else:
            x = self.intro(inp)
        if self.gate is not None:
            x = self.gate(x)

        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)

        x = self.middle_blks(x)
        if self.strip_pool is not None:
            x = self.strip_pool(x)
        if self.degradation_head is not None:
            x, self.last_degradation_logits = self.degradation_head(x)

        decoder_probs = None
        if self.decoder_degradation_head is not None:
            self.last_degradation_logits, decoder_probs = \
                self.decoder_degradation_head.classify(x)

        for i, (dec, up, skip) in enumerate(zip(self.decoders, self.ups, reversed(skips))):
            x = up(x)
            x = x + skip
            x = dec(x)
            if self.freq_gates is not None:
                x = self.freq_gates[i](x)
            if self.streak_gates is not None:
                x = self.streak_gates[i](x)
            if self.decoder_degradation_head is not None:
                x = self.decoder_degradation_head.modulate(x, decoder_probs, i)

        x = self.ending(x)
        x = x + inp
        return x[:, :, :h, :w]

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-pad H,W up to a multiple of ``padder_size`` (no-op at 256)."""
        _, _, h, w = x.shape
        ph = (self.padder_size - h % self.padder_size) % self.padder_size
        pw = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, pw, 0, ph))


def build_nafnet(cfg: dict, *, use_gate: bool = False,
                 norm_type: str | None = None,
                 attn_type: str | None = None,
                 use_degradation_head: bool | None = None,
                 use_decoder_degradation_head: bool | None = None,
                 use_freq_gate: bool | None = None,
                 use_dcp_prior: bool | None = None,
                 use_strip_pool: bool | None = None,
                 use_oriented_streak: bool | None = None) -> NAFNet:
    """Construct a :class:`NAFNet` from a model-config dict (see configs/model).

    ``norm_type``/``attn_type`` override the config value, for sweeping
    variants (student_arch experiment — see reports/student_arch/).
    ``use_degradation_head``/``use_decoder_degradation_head`` likewise
    override the config value (see reports/kd_feature_multitask/plan.md and
    plan_v2_decoder_film.md — the latter replaces the former, which regressed).
    ``use_freq_gate``/``use_dcp_prior`` add the two theory-grounded, NPU-safe
    modules from reports/student_theory_review/lit_review.md.
    """
    gate_cfg = cfg.get("gate", {})
    return NAFNet(
        img_channels=cfg.get("img_channels", 3),
        width=cfg.get("width", 32),
        enc_blk_nums=cfg.get("enc_blk_nums"),
        middle_blk_num=cfg.get("middle_blk_num", 12),
        dec_blk_nums=cfg.get("dec_blk_nums"),
        use_gate=use_gate or gate_cfg.get("enabled", False),
        gate_reduction=gate_cfg.get("reduction", 4),
        norm_type=norm_type or cfg.get("norm_type", "layernorm2d"),
        attn_type=attn_type or cfg.get("attn_type", "sca"),
        full_res_norm_type=cfg.get("full_res_norm_type"),
        enc_clamp_stages=cfg.get("enc_clamp_stages"),
        deep_clamp_bound=cfg.get("deep_clamp_bound"),
        use_degradation_head=(
            use_degradation_head if use_degradation_head is not None
            else cfg.get("use_degradation_head", False)
        ),
        use_decoder_degradation_head=(
            use_decoder_degradation_head if use_decoder_degradation_head is not None
            else cfg.get("use_decoder_degradation_head", False)
        ),
        use_freq_gate=(
            use_freq_gate if use_freq_gate is not None
            else cfg.get("use_freq_gate", False)
        ),
        use_dcp_prior=(
            use_dcp_prior if use_dcp_prior is not None
            else cfg.get("use_dcp_prior", False)
        ),
        use_strip_pool=(
            use_strip_pool if use_strip_pool is not None
            else cfg.get("use_strip_pool", False)
        ),
        use_oriented_streak=(
            use_oriented_streak if use_oriented_streak is not None
            else cfg.get("use_oriented_streak", False)
        ),
    )
