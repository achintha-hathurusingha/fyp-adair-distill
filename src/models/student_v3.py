"""Student v3 -- an all-in-one restoration student designed from this
project's OWN measurements, not from a teacher's architecture diagram.

Every design decision below traces to a specific measured finding. Nothing
is included because a paper said it works; nothing is included where our
own baseline already ties.

-----------------------------------------------------------------------
WHY NOT v1/v2 (what changed and why)
-----------------------------------------------------------------------
v1/v2 added modules as opt-in flags on NAFNet to A/B them one at a time --
correct for testing, but it left no coherent architecture. v3 composes the
survivors into one model, and DELETES the one that didn't survive scrutiny.

DELETED: LaplacianFrequencyGate. Its sole justification was AdaIR's Table-7
claim that "frequency mining" is worth +1.58dB. We disproved that claim
directly (reports/student_theory_review/, teacher-experiments/test01,
test05_5): AdaIR's frequency mask is mathematically zero at the resolution
it trains at, so the ablation cannot have been measuring frequency
computation; and when we repaired the mask and retrained on real data with
a control arm, the mask fix was worth ~0.00dB. Two independent SOTA lines
(SFNet/FSNet ICLR'23+TPAMI, EvoIR) have since dropped forward-pass FFT
entirely. Keeping a module whose motivation we ourselves refuted would be
incoherent, so it is not in the default path. It remains importable from
theory_blocks for ablation.

-----------------------------------------------------------------------
DESIGN PRINCIPLE: match the operator to the degradation's structure,
and add NOTHING where the baseline already ties.
-----------------------------------------------------------------------
Measured per-task gap of the current student vs its own GT-only baseline
(reports/kd_feature_multitask/cond_regression.md, real 3-way eval):

    denoise   30.69 vs 30.69   TIE      -> add nothing
    derain    36.07 vs 36.83   -0.76dB  -> oriented operator
    dehaze    34.10 vs 34.65   -0.55dB  -> global operator + physical prior

This is corroborated by an independent controlled backbone study
(arXiv:2310.11881), which ran NAFNet / SwinIR / Restormer on identical
tasks and found NAFNet loses 1.7dB (derain) and 2.9dB (dehaze) to
Restormer while WINNING on deblurring -- attributing it to depthwise
convolution's "relatively weak spatial mapping capability" versus
attention's ability to "handle large-range or even global information."
Denoising it calls architecture-flexible. That is exactly our pattern,
independently reproduced, with a mechanism attached.

  1. DEHAZE -> global + physics.
     Koschmieder's atmospheric scattering model I = J*t + A*(1-t) makes
     haze a smooth, spatially-varying, LOW-frequency field. Two operators:
       - dark_channel_prior (He/Sun/Tang CVPR'09) concatenated as a 4th
         input channel: a zero-learned-parameter, per-pixel transmission
         estimate. The network does not have to discover from data
         something physics already gives in closed form.
       - StripPoolingGate (Hu et al. CVPR'20) at the bottleneck and the
         first decoder stage: pools along one FULL spatial axis at a time,
         which is genuinely global along that axis -- the "large-range
         information" capability the backbone study identifies as missing,
         obtained from AveragePool+Conv instead of attention.

  2. DERAIN -> orientation.
     Rain-layer decomposition (Kang et al. TIP'12; Li et al. CVPR'16)
     models rain as a sparse, directionally-ANISOTROPIC high-frequency
     layer. Every conv in NAFBlock is a square, 4-fold-symmetric kernel --
     structurally the wrong shape for a signal whose defining property is
     its orientation. Freeman & Adelson (TPAMI'91) give the theory: a small
     basis of oriented filters, combined with learned angle-dependent
     weights, synthesizes a response at any orientation. Placed at the two
     HIGHEST-resolution decoder stages, because streaks are 3-10px
     structures that do not survive to the bottleneck.

  3. DENOISE -> nothing.
     We tie the baseline. Adding capacity here would only risk the
     regression v1 already demonstrated (cond_regression.md) and confound
     any later ablation. Restraint is a design decision, recorded as one.

-----------------------------------------------------------------------
NPU CONSTRAINT (hard, empirically enforced -- not assumed)
-----------------------------------------------------------------------
Target backends are QNN (Hexagon), TFLite, TensorRT, checked by real ONNX
export through src/export/op_coverage.py -- this repo's own Gate-G1
methodology, which has already caught three real bugs that pure reasoning
missed (ReduceMin/Neg unsupported; a runtime-shape .expand() lowering to
Equal/Where/ConstantOfShape; adaptive_avg_pool2d with a traced dynamic
size failing export only once embedded in the full model).

BANNED, with evidence:
  * torch.fft  -- absent from every backend table; also now pointless (see
                  DELETED above).
  * attention  -- scripts/probe_mdta.py: MDTA lowers to MatMul/Softmax/
                  ReduceL2, none of which appear in ANY of the three
                  curated tables. Unverified, not proven-bad -- but not
                  worth betting the deployment target on.
  * ReduceMin / Neg / dynamic-shape Expand / adaptive-pool-with-traced-size.

Everything in v3 is built only from ops already SUPPORTED on all three
backends: Conv, AveragePool, MaxPool, Add, Sub, Mul, Sigmoid, ReLU,
GlobalAveragePool, Concat, Split, PixelShuffle(DepthToSpace), Clip.

KNOWN REMAINING RISK (documented, deliberately NOT changed here):
LayerNorm2d decomposes into ReduceMean/Pow/Sqrt/Div -- ~394 CAUTION-flagged
ops in the exported graph, by far the dominant NPU risk left, and this
project's own findings F1 record that normalization (not convolution)
dominates INT8 Hexagon latency. The locked config
(configs/model/nafnet_locked.yaml) already mitigates the worst of it with
affine_clamp at full resolution, a choice earned through documented
divergence debugging (F9). Replacing the remaining deep-stage LayerNorm2d
is the single largest NPU lever left, but it is a TRAINING-STABILITY
change (F6: affine-everywhere diverged in all four variants tried), so it
belongs in its own controlled experiment -- not silently bundled into an
architecture change about restoration quality.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.nafnet import NAFBlock
from src.models.norms import build_norm
from src.models.theory_blocks import (
    OrientedStreakGate,
    StripPoolingGate,
    dark_channel_prior,
)

__all__ = ["StudentV3", "build_student_v3"]


from src.models.decoder_freq_mining import DecoderFreqMiningGate  # noqa: E402
from src.models.separable_band_gate import SeparableBandGate  # noqa: E402
from src.models.task_film import TaskFiLM  # noqa: E402
from src.models.reparam_oriented import (  # noqa: E402
    PlainLargeKernelBlock, ReparamOrientedBlock,
)


class StudentV3(nn.Module):
    """U-shaped restoration network: NAFNet skeleton + degradation-matched
    operators placed only where the baseline measurably fails.

    Args mirror NAFNet's locked geometry so the two stay directly
    comparable (same width/blocks/norms => any delta is attributable to
    the added operators, not to a different backbone).

    Toggles exist for ablation, all default ON except the deliberately
    excluded frequency gate; turning all three off must reproduce plain
    NAFNet exactly, which the smoke test asserts.
    """

    def __init__(
        self,
        img_channels: int = 3,
        width: int = 16,
        enc_blk_nums: list[int] | None = None,
        middle_blk_num: int = 12,
        dec_blk_nums: list[int] | None = None,
        *,
        norm_type: str = "layernorm2d",
        full_res_norm_type: str | None = "affine_clamp",
        clamp_bound: float | None = 8.0,
        enc_clamp_stages: list[int] | None = None,
        deep_clamp_bound: float | None = 32.0,
        attn_type: str = "sca",
        # --- degradation-matched operators (see module docstring) ---
        use_dcp_prior: bool = True,
        use_strip_pool: bool = True,
        use_oriented_streak: bool = True,
        mid_strip_every: int | None = None,
        # --- S3.1 reparameterizable oriented block (plan Phase 3) ---
        # Default OFF so every pre-existing arm stays byte-identical; S3.3
        # turns it on and ablates placement one variable at a time.
        use_reparam_oriented: bool = False,
        use_task_film: bool = False,
        task_routing_sites: list[str] | None = None,
        mdta_stages: list[str] | None = None,
        pafb_stages: list[str] | None = None,
        pafb_spatial: bool = False,
        pafb_feat_sizes: dict | None = None,
        pafb_para1_init: float = 1.0e-3,
        pafb_v2: bool = False,
        pafb_v2_gain_init: float = 0.1,
        pafb_v2_padding: str = "zeros",
        use_separable_band_gate: bool = False,
        sbg_levels: int = 3,
        sbg_kernel: int = 5,
        sbg_tau: float = 0.15,
        sbg_spatial_high: bool = True,
        use_decoder_freq_mining: bool = False,
        # --- global context at the bottleneck (targets the low-frequency gap) ---
        use_global_context: bool = False,
        # --- progressive multi-stage unroll (S20). 1 = the single-stage control ---
        prog_stages: int = 1,
        gctx_scales: tuple = (1, 2, 4),
        dfmg_bands: int = 4,
        dfmg_kernel: int = 7,
        dfmg_basis_bank: bool = False,
        reparam_k: int = 11,          # fixed by S0.1's oracle ceiling
        reparam_stages: tuple[int, ...] | list[int] | None = None,
        reparam_middle: bool = False,
        # "oriented" = the S3.1 block; "plain" = matched large-kernel CONTROL
        # (same size, same fuse, same deployed cost, no oriented structure).
        # S3.3 needs both or a win cannot be attributed to orientation.
        reparam_variant: str = "oriented",
        # S50: InstructIR-style condition block after every encoder and decoder stage,
        # driven by a task predicted from the input (src/models/task_condition.py).
        # Default OFF -> no modules built, every existing arm is byte-identical.
        task_cond: bool = False,
        task_cond_emb: int = 64,
        global_dec_sca: bool = False,
        # Phase-Locked Decoder path (reports/decoder_block/DESIGN.md). Default OFF -> no modules
        # built, every existing arm is byte-identical. pldb_hidden: stage index -> path width.
        pldb_stages: list[int] | None = None,
        pldb_hidden: dict | None = None,
    ) -> None:
        super().__init__()
        enc_blk_nums = enc_blk_nums or [2, 2, 4, 8]
        dec_blk_nums = dec_blk_nums or [2, 2, 2, 2]
        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError("enc and dec must have equal stage counts, "
                             f"got {len(enc_blk_nums)} vs {len(dec_blk_nums)}")
        self.use_dcp_prior = use_dcp_prior
        self.use_strip_pool = use_strip_pool
        # Task-gated static channel mixing. Sites are named by position:
        # "enc<i>" after encoder stage i, "dec<i>" after decoder stage i.
        # Default None = absent, so every existing arm is byte-identical.
        # Accept a list OR a comma-separated string -- scripts/block_export_gate.py
        # passes --set values as strings, and a set() over a bare string would
        # iterate CHARACTERS.
        if isinstance(task_routing_sites, str):
            task_routing_sites = [s.strip() for s in task_routing_sites.split(",")
                                  if s.strip()]
        self._tr_sites = set(task_routing_sites or [])
        # Stages whose channel attention is MDTA instead of SCA. Named
        # "enc<i>" / "mid" / "dec<i>". Absent = every stage keeps SCA, so every
        # existing arm is byte-identical. NOT NPU-legal where enabled.
        if isinstance(mdta_stages, str):
            mdta_stages = [s.strip() for s in mdta_stages.split(",") if s.strip()]
        self._mdta_stages = set(mdta_stages or [])
        # Validate the names. Unknown names used to be SILENTLY IGNORED, so a typo
        # like "dec_1", "latent" or "enc4" left SCA in place and the arm quietly
        # tested nothing. pafb_stages and task_routing_sites already raise; this now
        # matches them. A named stage with zero blocks would be the same silent
        # no-op, so it is refused too.
        _stage_blocks = {**{f"enc{i}": n for i, n in enumerate(enc_blk_nums)},
                         "mid": middle_blk_num,
                         **{f"dec{i}": n for i, n in enumerate(dec_blk_nums)}}
        _unknown = sorted(self._mdta_stages - set(_stage_blocks))
        if _unknown:
            raise ValueError(f"mdta_stages has unknown stage(s) {_unknown}; "
                             f"valid names are {sorted(_stage_blocks)}")
        _empty = sorted(st for st in self._mdta_stages if _stage_blocks[st] == 0)
        if _empty:
            raise ValueError(f"mdta_stages names stage(s) with no blocks: {_empty}")
        self._mdta_expected = sum(_stage_blocks[st] for st in self._mdta_stages)
        if isinstance(pafb_stages, str):
            pafb_stages = [s.strip() for s in pafb_stages.split(",") if s.strip()]
        self._pafb_stages = list(pafb_stages or [])
        self._pafb_spatial = bool(pafb_spatial)
        self._pafb_feat_sizes = dict(pafb_feat_sizes or {})
        self._pafb_para1_init = float(pafb_para1_init)
        # PAFB-V2: signed oriented high-pass corrections on the low band. Output is
        # identical to V1 at initialisation, so V1-vs-V2 is a one-variable contrast.
        self._pafb_v2 = bool(pafb_v2)
        self._pafb_v2_gain_init = float(pafb_v2_gain_init)
        self._pafb_v2_padding = str(pafb_v2_padding)
        self.use_oriented_streak = use_oriented_streak
        self.use_reparam_oriented = use_reparam_oriented
        self.enc_clamp_stages = tuple(enc_clamp_stages or (3,))

        def stage_norm(stage_idx: int, n_stages: int, *, decoder: bool) -> str:
            """Identical policy to NAFNet's, so norms are not a confound."""
            level = (n_stages - 1 - stage_idx) if decoder else stage_idx
            if level == 0 and full_res_norm_type is not None:
                return full_res_norm_type
            if not decoder and level in self.enc_clamp_stages:
                return "layernorm2d_clamp"
            return norm_type

        def blk(c, nt, stage=None):
            # A stage listed in mdta_stages swaps its diagonal SCA gate for a
            # full C x C MDTA mix. Placement is from the teacher's own
            # stage-wise ablation: routing is load-bearing at full and half
            # resolution and measurably FREE at the bottleneck (-0.002 denoise,
            # -0.166 derain), which is also where a C x C mix costs most.
            at = "mdta" if (stage is not None and stage in self._mdta_stages) else attn_type
            return NAFBlock(c, norm_type=nt, attn_type=at,
                            clamp_bound=clamp_bound, deep_clamp_bound=deep_clamp_bound)

        # -- stem. +1 channel iff the physical haze prior is concatenated.
        self.intro = nn.Conv2d(img_channels + (1 if use_dcp_prior else 0),
                               width, 3, padding=1)
        self.ending = nn.Conv2d(width, img_channels, 3, padding=1)

        # -- encoder: plain NAFBlocks. Nothing added; denoise already ties.
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        n_stages = len(enc_blk_nums)
        for i, n in enumerate(enc_blk_nums):
            nt = stage_norm(i, n_stages, decoder=False)
            self.encoders.append(nn.Sequential(
                *[blk(chan, nt, "enc%d" % i) for _ in range(n)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, stride=2))
            chan *= 2

        # -- bottleneck: cheapest, most semantic place for a global operator.
        #
        # mid_strip_every controls HOW MANY global operators the bottleneck
        # gets, and it matters more than it looks:
        #   None (default) -- ONE StripPoolingGate after all middle blocks.
        #                     This is what B0V3 ran; kept as the default so
        #                     that run stays exactly reproducible from its
        #                     recorded commit.
        #   int N          -- interleave a gate after every Nth middle block,
        #                     INSIDE the Sequential. A single zero-init
        #                     residual applied once may simply be too weak to
        #                     move a 12-block bottleneck. Multi-level
        #                     injection is also what the literature does and
        #                     ablates in favour of: PromptIR reports 37.04dB
        #                     multi-level vs 36.76dB single-point on their own
        #                     Rain100L ablation, and AdaIR itself places three
        #                     FreModules rather than one.
        #
        # The gates go INSIDE middle_blks (not after it) deliberately: the
        # trainer attaches its feature-KD hook to model.middle_blks, so
        # keeping them inside preserves KD compatibility -- the hook still
        # sees the whole bottleneck's output either way.
        self.mid_strip_every = mid_strip_every
        if use_strip_pool and mid_strip_every:
            mid = []
            for i in range(middle_blk_num):
                mid.append(blk(chan, norm_type, "mid"))
                if (i + 1) % mid_strip_every == 0:
                    mid.append(StripPoolingGate(chan))
            self.middle_blks = nn.Sequential(*mid)
            self.mid_strip = None          # already interleaved; no trailing gate
        else:
            self.middle_blks = nn.Sequential(
                *[blk(chan, norm_type, "mid") for _ in range(middle_blk_num)])
            self.mid_strip = StripPoolingGate(chan) if use_strip_pool else None
        # Pyramid global context, after the bottleneck blocks and any strip gate.
        # Zero-initialised fuse, so an arm without it is byte-identical and an arm
        # with it starts as an exact no-op.
        if use_global_context:
            from src.models.global_context import GlobalContextGate
            self.mid_gctx = GlobalContextGate(chan, tuple(gctx_scales))
        else:
            self.mid_gctx = None

        # -- decoder. Channel widths mirror the encoder in reverse.
        decoder_channels = []
        c = chan
        for _ in dec_blk_nums:
            c //= 2
            decoder_channels.append(c)

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        chan_d = chan
        for i, n in enumerate(dec_blk_nums):
            nt = stage_norm(i, len(dec_blk_nums), decoder=True)
            self.ups.append(nn.Sequential(
                nn.Conv2d(chan_d, chan_d * 2, 1, bias=False),
                nn.PixelShuffle(2),
            ))
            chan_d //= 2
            self.decoders.append(nn.Sequential(
                *[blk(chan_d, nt, "dec%d" % i) for _ in range(n)]))

        # Phase-Locked Decoder path after the NAFBlock pair of the named stages. A separate
        # ModuleDict (not a wrapper) so decoders.<i>.0/.1 keep their names and an S48 checkpoint
        # loads unchanged; the zero-initialised projection makes it the identity at init.
        self.pldb = None
        if pldb_stages:
            from src.models.phase_locked_decoder import PhaseLockedPath
            hidden = {int(k): int(v) for k, v in (pldb_hidden or {2: 160, 3: 64}).items()}
            bad = [i for i in pldb_stages if not 0 <= int(i) < len(dec_blk_nums) or int(i) not in hidden]
            if bad:
                raise ValueError(f"pldb_stages {bad} out of range or without a pldb_hidden width")
            self.pldb = nn.ModuleDict({str(int(i)): PhaseLockedPath(decoder_channels[int(i)], hidden[int(i)])
                                       for i in pldb_stages})

        # Global context propagated once into the coarsest decoder stage --
        # haze is a whole-image phenomenon, so the estimate should reach the
        # decoder, not only live at the bottleneck.
        self.dec_strip = (StripPoolingGate(decoder_channels[0])
                          if use_strip_pool else None)

        # Oriented filters at the two HIGHEST-resolution decoder stages
        # (indices -2, -1). Rain streaks are 3-10px structures; at coarser
        # stages they are no longer resolvable, so placing the operator
        # there would cost parameters for nothing.
        self.streak_stages = (len(dec_blk_nums) - 2, len(dec_blk_nums) - 1)
        if use_oriented_streak:
            self.streak_gates = nn.ModuleDict({
                str(i): OrientedStreakGate(decoder_channels[i], reduction=4)
                for i in self.streak_stages
            })
        else:
            self.streak_gates = None

        # Decoder Frequency-Mining Gates (DFMG). FFT-free frequency mining +
        # modulation via the Plancherel band-power identity (conv->square->
        # pool). Placed at the two highest-resolution decoder stages, like the
        # streak gates. Default OFF so existing arms are unchanged.
        self.use_decoder_freq_mining = use_decoder_freq_mining
        if use_decoder_freq_mining:
            fstages = (len(dec_blk_nums) - 2, len(dec_blk_nums) - 1)
            self.freq_gates = nn.ModuleDict({
                str(i): DecoderFreqMiningGate(decoder_channels[i],
                                              bands=dfmg_bands, kernel=dfmg_kernel,
                                              basis_bank=dfmg_basis_bank)
                for i in fstages
            })
        else:
            self.freq_gates = None

        # Separable Band Gate (SBG). Replaces DFMG's Plancherel band-power mining
        # with an EXACT spatial equivalent of the teacher's repaired frequency mask:
        # that mask is separable (a product of two independent 1-D profiles), and a
        # separable frequency mask is a separable convolution -- verified to 5.6e-16.
        #
        # PLACEMENT DIFFERS FROM DFMG ON PURPOSE. DFMG sat at the two HIGHEST-resolution
        # decoder stages, chosen for rain streaks; it then measured null on derain and
        # +0.404 dB on dehaze. AdaIR puts its own frequency blocks at the COARSEST
        # decoder stages instead (bottleneck, then levels 3 and 2). Haze is a smooth
        # global field, so the coarse end is where a band split can act on it. SBG
        # therefore defaults to the two COARSEST stages (0, 1).
        self.use_separable_band_gate = use_separable_band_gate
        if use_separable_band_gate:
            sstages = (0, min(1, len(dec_blk_nums) - 1))
            self.band_gates = nn.ModuleDict({
                str(i): SeparableBandGate(decoder_channels[i], levels=sbg_levels,
                                          kernel=sbg_kernel, tau=sbg_tau,
                                          spatial_high=sbg_spatial_high)
                for i in sorted(set(sstages))
            })
        else:
            self.band_gates = None

        # Per-task FiLM. Our largest gap is deraining, and task interference costs
        # ~1.96 dB there at matched width -- more than doubling the model recovers.
        # A small set of degradation-specific parameters is the literature's answer
        # (DaAIR +0.55 dB from per-task experts; PromptIR shows decoder-side
        # multi-level injection beats bottleneck injection, 37.04 vs 36.76).
        # Classifies off middle_blks but NEVER writes to it -- writing to that tensor
        # is what made the earlier conditioning attempt regress on every task, because
        # it fought the feature-KD loss over the same representation.
        # Build the routing gates once the channel bookkeeping is known.
        self.task_routing = None
        if self._tr_sites:
            from src.models.task_routing_gate import TaskRoutingGate
            enc_ch, c = [], width
            for _ in enc_blk_nums:
                enc_ch.append(c)
                c *= 2
            gates = {}
            for s in sorted(self._tr_sites):
                if s.startswith("enc"):
                    gates[s] = TaskRoutingGate(enc_ch[int(s[3:])])
                elif s.startswith("dec"):
                    gates[s] = TaskRoutingGate(decoder_channels[int(s[3:])])
                else:
                    raise ValueError(
                        "task_routing_sites entries must be enc<i>/dec<i>, got %r" % s)
            self.task_routing = nn.ModuleDict(gates)

        # Pyramid Adaptive Frequency Block, ported from the collaborator repo
        # Minura/Spatial-Lowpass-Filter. NOT export-legal -- see the arm config.
        # feat_size is REQUIRED at every site: without it the pooled ladder
        # AvgPools a small decoder feature to 0x0 and raises.
        self.pafb = None
        if self._pafb_stages:
            from src.models.pafb import PAFB
            _g = {}
            for s in self._pafb_stages:
                if not s.startswith("dec"):
                    raise ValueError(
                        "pafb_stages entries must be dec<i>, got %r" % s)
                _i = int(s[3:])
                _fs = self._pafb_feat_sizes.get(s)
                if _fs is None:
                    raise ValueError(
                        "pafb_feat_sizes must give a size for %r -- the pooled "
                        "ladder is built at construction time and will raise on "
                        "a feature map smaller than it expects" % s)
                _g[s] = PAFB(decoder_channels[_i], feat_size=_fs,
                             mode="spatial" if self._pafb_spatial else "scalar",
                             para1_init=self._pafb_para1_init)
                if self._pafb_v2:
                    from src.models.pafb_v2 import upgrade_mining_to_v2
                    upgrade_mining_to_v2(_g[s].block.mining, decoder_channels[_i],
                                         gain_init=self._pafb_v2_gain_init,
                                         padding_mode=self._pafb_v2_padding)
            self.pafb = nn.ModuleDict(_g)

        self.use_task_film = use_task_film
        # always present: the trainer reads this attribute whenever
        # distill.aux_weight > 0, and an AttributeError there would be a
        # crash rather than a clean 'head never fired' error.
        self.last_degradation_logits = None
        if use_task_film:
            self.task_film = TaskFiLM(middle_channels=chan,
                                      decoder_channels=list(decoder_channels))
        else:
            self.task_film = None

        # S3.1 block. Placed by default at the same two highest-resolution
        # decoder stages as the streak gates: S0.1 measured orientation as
        # worth +0.385 dB on derain and ~0 on denoise/dehaze, and rain streaks
        # are 3-10 px structures that are not resolvable at coarser stages.
        if use_reparam_oriented:
            stages = (tuple(reparam_stages) if reparam_stages is not None
                      else (len(dec_blk_nums) - 2, len(dec_blk_nums) - 1))
            bad = [i for i in stages if not 0 <= i < len(dec_blk_nums)]
            if bad:
                raise ValueError(
                    f"reparam_stages {bad} out of range for "
                    f"{len(dec_blk_nums)} decoder stages")
            if reparam_variant not in ("oriented", "plain"):
                raise ValueError(
                    f"reparam_variant must be 'oriented' or 'plain', "
                    f"got {reparam_variant!r}")
            self.reparam_variant = reparam_variant
            mk = (ReparamOrientedBlock if reparam_variant == "oriented"
                  else PlainLargeKernelBlock)
            self.reparam_stages = tuple(stages)
            self.reparam_blocks = nn.ModuleDict({
                str(i): mk(decoder_channels[i], k=reparam_k)
                for i in self.reparam_stages})
            self.mid_reparam = mk(chan, k=reparam_k) if reparam_middle else None
        else:
            self.reparam_variant = None
            self.reparam_stages = ()
            self.reparam_blocks = None
            self.mid_reparam = None

        # S50 task conditioning. Built LAST so that every module above consumes the RNG
        # exactly as in the control arm: at a fixed seed the shared part of the network
        # starts identical to S48's, and the condition blocks start as the identity.
        self.task_encoder = None
        self.enc_cond = self.dec_cond = None
        if task_cond:
            from src.models.task_condition import TaskConditionBlock, TaskEncoder
            self.task_encoder = TaskEncoder(img_channels, n_tasks=3, emb_dim=task_cond_emb)
            self.enc_cond = nn.ModuleList(
                TaskConditionBlock(blk(width * 2 ** i, stage_norm(i, n_stages, decoder=False)),
                                   width * 2 ** i, task_cond_emb)
                for i in range(n_stages))
            self.dec_cond = nn.ModuleList(
                TaskConditionBlock(blk(c, stage_norm(i, len(dec_blk_nums), decoder=True)),
                                   c, task_cond_emb)
                for i, c in enumerate(decoder_channels))

        self.global_dec_sca = None
        if global_dec_sca:
            from src.models.global_dec_sca import GlobalDecoderSCA
            self.global_dec_sca = GlobalDecoderSCA(chan, decoder_channels)

        # Confirm the names actually took effect: every block in a named stage must
        # have been built as MDTA. A mismatch means a code path (e.g. a replaced
        # middle stack) bypassed `blk()` and the arm would not be testing MDTA.
        self.mdta_block_count = sum(
            1 for m in self.modules() if getattr(m, "_attn_transforms", False))
        if self.mdta_block_count != self._mdta_expected:
            raise RuntimeError(f"mdta_stages {sorted(self._mdta_stages)} should yield "
                               f"{self._mdta_expected} MDTA blocks, built "
                               f"{self.mdta_block_count}")

        self.padder_size = 2 ** len(enc_blk_nums)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        inp = self._pad(inp)

        if self.use_dcp_prior:
            x = self.intro(torch.cat([inp, dark_channel_prior(inp)], dim=1))
        else:
            x = self.intro(inp)

        task_e = None
        if self.task_encoder is not None:
            logits, task_e = self.task_encoder(inp)
            self.last_degradation_logits = logits

        skips = []
        for _ei, (enc, down) in enumerate(zip(self.encoders, self.downs)):
            x = enc(x)
            if task_e is not None:
                x = self.enc_cond[_ei](x, task_e)
            if self.task_routing is not None and ("enc%d" % _ei) in self.task_routing:
                x = self.task_routing["enc%d" % _ei](x)
            skips.append(x)
            x = down(x)

        x = self.middle_blks(x)
        if self.mid_strip is not None:
            x = self.mid_strip(x)
        if self.mid_gctx is not None:
            x = self.mid_gctx(x)
        if self.mid_reparam is not None:
            x = self.mid_reparam(x)

        global_v = None
        if self.global_dec_sca is not None:
            global_v = self.global_dec_sca.descriptor(x)

        film_cond = None
        if self.task_film is not None:
            logits, film_cond = self.task_film.classify(x)
            self.last_degradation_logits = logits

        for i, (dec, up, skip) in enumerate(zip(self.decoders, self.ups, reversed(skips))):
            x = up(x)
            x = x + skip
            x = dec(x)
            if self.pldb is not None and str(i) in self.pldb:
                x = self.pldb[str(i)](x)
            if i == 0 and self.dec_strip is not None:
                x = self.dec_strip(x)
            if self.streak_gates is not None and str(i) in self.streak_gates:
                x = self.streak_gates[str(i)](x)
            if self.freq_gates is not None and str(i) in self.freq_gates:
                x = self.freq_gates[str(i)](x)
            if self.band_gates is not None and str(i) in self.band_gates:
                x = self.band_gates[str(i)](x)
            if film_cond is not None:
                x = self.task_film.modulate(x, film_cond, i)
            if self.reparam_blocks is not None and str(i) in self.reparam_blocks:
                x = self.reparam_blocks[str(i)](x)
            if self.task_routing is not None and ("dec%d" % i) in self.task_routing:
                x = self.task_routing["dec%d" % i](x)
            if self.pafb is not None and ("dec%d" % i) in self.pafb:
                x = self.pafb["dec%d" % i](x)
            if self.global_dec_sca is not None:
                x = self.global_dec_sca(x, global_v, i)
            if task_e is not None:
                x = self.dec_cond[i](x, task_e)

        x = self.ending(x)
        x = x + inp
        return x[:, :, :h, :w]

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        ph = (self.padder_size - h % self.padder_size) % self.padder_size
        pw = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, pw, 0, ph))


def build_student_v3(cfg: dict, **overrides) -> StudentV3:
    """Construct from a model-config dict (see configs/model/), with the
    same key names NAFNet uses so a v3 config is a drop-in edit of a
    NAFNet one."""
    kwargs = dict(
        img_channels=cfg.get("img_channels", 3),
        width=cfg.get("width", 16),
        enc_blk_nums=cfg.get("enc_blk_nums"),
        middle_blk_num=cfg.get("middle_blk_num", 12),
        dec_blk_nums=cfg.get("dec_blk_nums"),
        norm_type=cfg.get("norm_type", "layernorm2d"),
        full_res_norm_type=cfg.get("full_res_norm_type", "affine_clamp"),
        clamp_bound=cfg.get("clamp_bound", 8.0),
        enc_clamp_stages=cfg.get("enc_clamp_stages"),
        deep_clamp_bound=cfg.get("deep_clamp_bound", 32.0),
        attn_type=cfg.get("attn_type", "sca"),
        use_dcp_prior=cfg.get("use_dcp_prior", True),
        use_strip_pool=cfg.get("use_strip_pool", True),
        use_oriented_streak=cfg.get("use_oriented_streak", True),
        use_task_film=cfg.get("use_task_film", False),
        task_routing_sites=cfg.get("task_routing_sites", None),
        mdta_stages=cfg.get("mdta_stages", None),
        pafb_stages=cfg.get("pafb_stages", None),
        pafb_spatial=cfg.get("pafb_spatial", False),
        pafb_feat_sizes=cfg.get("pafb_feat_sizes", None),
        pafb_para1_init=cfg.get("pafb_para1_init", 1.0e-3),
        use_separable_band_gate=cfg.get("use_separable_band_gate", False),
        sbg_levels=cfg.get("sbg_levels", 3),
        sbg_kernel=cfg.get("sbg_kernel", 5),
        sbg_tau=cfg.get("sbg_tau", 0.15),
        sbg_spatial_high=cfg.get("sbg_spatial_high", True),
        use_decoder_freq_mining=cfg.get("use_decoder_freq_mining", False),
        dfmg_bands=cfg.get("dfmg_bands", 4),
        dfmg_kernel=cfg.get("dfmg_kernel", 7),
        dfmg_basis_bank=cfg.get("dfmg_basis_bank", False),
        mid_strip_every=cfg.get("mid_strip_every"),
        use_global_context=cfg.get("use_global_context", False),

        gctx_scales=tuple(cfg.get("gctx_scales", (1, 2, 4))),
        task_cond=cfg.get("task_cond", False),
        task_cond_emb=cfg.get("task_cond_emb", 64),
        global_dec_sca=cfg.get("global_dec_sca", False),
        pldb_stages=cfg.get("pldb_stages"),
        pldb_hidden=cfg.get("pldb_hidden"),
    )
    kwargs.update(overrides)
    m = StudentV3(**kwargs)
    # Progressive unroll: shared weights, so the parameter count is identical
    # to the single-stage control and a paired comparison isolates the staging.
    n = int(cfg.get("prog_stages", 1))
    if n > 1:
        from src.models.progressive_student import ProgressiveStudent
        m = ProgressiveStudent(m, n,
                               state_ch=int(cfg.get("prog_state_ch", 16)),
                               recurrent=bool(cfg.get("prog_recurrent", True)))
    return m
