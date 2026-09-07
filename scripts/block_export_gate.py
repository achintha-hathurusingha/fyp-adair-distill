#!/usr/bin/env python
"""The deployability gate every candidate frequency-block design must clear.

WHY THIS EXISTS
---------------
Two of the ten audited published all-in-one methods (reports/export_audit_ten.json)
export to ONNX on the first try, compile FP32 on both QNN and TFLite, and then
FAIL the INT8 leg -- DFPIR with "Conversion to context binary failed with exit
code 15" (reproduced on two independent submissions) and HOGformer with "Time
limit exceeded in compilation step" at optimization level 3, whose own suggested
remedy flag AI Hub then rejects as unrecognized. So "it exported" is not
"it deploys", and a gate that stops at FP32 export would have passed both of
them. This gate therefore never returns PASS on the strength of a successful
FP32 export alone: it returns PASS only for a block that adds ZERO new op types
to a graph we have already profiled end-to-end on device, and CONDITIONAL --
never PASS -- for anything that changes the op set, with the real qai_hub
INT8 quantize -> compile -> profile submission named as the outstanding evidence
(reports/block_budget.md, section "The INT8 leg").

WHAT IT CHECKS  (five checks, run against the s11_w24_kd baseline arch)
-----------------------------------------------------------------------
C1  BUDGET       param and MAC delta vs the baseline arch, at 1x3x256x256.
C2  OP-TYPE DIFF ONNX export at (1,3,256,256), histogram DIFFED against the
                 baseline's own histogram. This is a DIFF, deliberately: an
                 earlier version of this check compared against an absolute
                 allowlist and flagged the BASELINE's own Div/Pow/Sqrt (from
                 LayerNorm2d) as failures. The baseline is the reference, so
                 the baseline scores a zero diff by construction.
C3  BACKEND      a verdict per NEW op type against the curated table, plus a
                 structural value-dependent-shape scan (the blocker class that
                 kills AdaIR at model.py:349 and MoCE-IR at moce_ir.py:459).
                 Anything in neither the ALLOWED nor the verified-historical
                 list is UNKNOWN and fails; it is never silently passed.
C4  LEAK         no training-only parameter may reach the exported graph.
                 DecoderFreqMiningGate.dfc_head runs only under self.training.
                 Detected generically (eval-mode gradient liveness), not by
                 name, then checked against ONNX initializer/node names, which
                 retain the torch parameter names.
C5  EXACT MERGE  the band bank must be reparameterisable: a multi-branch
                 separable bank merges into ONE k x k depthwise Conv with
                 max|diff| < 1e-5, and the exported merged graph shows exactly
                 one Conv where the branches were.

                 TWO TRAPS, both of which a merge can fail while still passing
                 an interior-only test, and both of which this check probes at
                 a 9x9 boundary-dominated input with k=7:
                   (a) conv2d is CROSS-CORRELATION, so the equivalent kernel of
                       "w1 then w2" is the FULL LINEAR CONVOLUTION of the two,
                       which means a correct merge flips one kernel;
                   (b) a separable branch must pad p1+p2 on its FIRST conv and
                       0 on its second. Padding "same" at each step truncates
                       the intermediate at the border, so the merged conv agrees
                       only in the interior.

USAGE
-----
    # the three pre-registered validation cases
    python scripts/block_export_gate.py --case all

    # one arch, verifying the cached baseline histogram against a fresh export
    python scripts/block_export_gate.py --case baseline --verify-baseline-hist

    # an arbitrary candidate block
    python scripts/block_export_gate.py --name my_block \
        --set use_separable_band_gate=True --set sbg_kernel=5

    # machine-readable, for the arms that follow
    python scripts/block_export_gate.py --case all --json reports/block_gate.json

Run it on CPU (the script forces CUDA_VISIBLE_DEVICES='' unless --allow-gpu):
training occupies the GPUs and this gate needs none.

PASS/FAIL CONTRACT -- one paragraph, binding on every candidate block
---------------------------------------------------------------------
A candidate block may be trained only if `block_export_gate.py` returns
verdict PASS for its arch dict: zero NEW ONNX op types versus the
s11_w24_kd baseline export at (1,3,256,256), zero value-dependent shape or
index inputs beyond the baseline's own, zero training-only parameters in the
exported graph, at least one live parameter per inserted block (a block whose
parameters are all eval-dead is not wired), an exact merge (max|diff| < 1e-5
at a boundary-dominated input AND exactly one Conv in the merged export) for
any bank that claims reparameterisability, and param/MAC growth inside the
budget (<= +2.00% params, <= +8.00% MACs). A candidate that introduces new op
types which are ALL in the ALLOWED or verified-historical lists, or that grows
any INT8-caution op count, or that exceeds the budget, returns CONDITIONAL:
it is NOT cleared to train until a real Qualcomm AI Hub INT8
quantize -> compile -> profile job on Samsung Galaxy S24 (Family) with
`--target_runtime qnn_context_binary` comes back with a latency and a
layers-on-NPU count, because FP32 export success is not deployability. Any new
op type that is FORBIDDEN or UNKNOWN, any new value-dependent shape input, any
leaked training-only parameter, any unwired block, any inexact merge, or an
export that does not load and pass onnx.checker returns FAIL, and a FAIL is
terminal for that design -- redesign the block, do not waive the gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

if "--allow-gpu" not in sys.argv:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.export.op_coverage import op_histogram  # noqa: E402
from src.export.to_onnx import export_onnx  # noqa: E402
from src.models.complexity import count_params, measure  # noqa: E402
from src.models.decoder_freq_mining import (  # noqa: E402
    DecoderFreqMiningGate,
    OrientedBasisBank,
    fuse_freq_gates,
)
from src.models.student_v3 import build_student_v3  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402

# ---------------------------------------------------------------------------
# reference points
# ---------------------------------------------------------------------------
BASELINE_CFG = REPO / "configs" / "train" / "s11_w24_kd.yaml"
BASELINE_HIST_CACHE = Path("/tmp/base_w24_hist.json")
EXPORT_SHAPE = (1, 3, 256, 256)
OPSET = 17
WORK = Path(os.environ.get("BLOCK_GATE_WORKDIR", "/tmp/block_export_gate"))

# audited device numbers, from reports/export_audit_ten.json (_carried_forward).
OURS_PARAMS = 16_632_387
OURS_LATENCY_MS = 4.835
OURS_LAYERS = 1347
PROMPTIR_LATENCY_MS = 471.018

# budget, derived in reports/block_budget.md.
PARAM_BUDGET_PCT = 2.00
MAC_BUDGET_PCT = 8.00          # the ">= 90x faster than PromptIR" latency tier
CLAIM_97X_HEADROOM_PCT = 0.43  # the ">= 97x" tier; effectively zero headroom

# ---------------------------------------------------------------------------
# the curated backend table
# ---------------------------------------------------------------------------
ALLOWED = {
    "Conv", "ReduceMean", "Add", "Mul", "Sub", "Relu", "Sigmoid", "Clip",
    "MaxPool", "AveragePool", "Split", "Concat", "Resize", "GlobalAveragePool",
}
# verified-supported historically: these appear in graphs this project has
# actually compiled and profiled INT8 on a Galaxy S24.
HISTORICAL = {"Reshape", "Transpose", "DepthToSpace"}

# FORBIDDEN maps an ONNX op to the category it belongs to. torch.fft has no
# ONNX operator at any opset, so an FFT block does not reach this table at all
# -- it shows up as an export failure (AdaIR: aten::fft_fft2; MoCE-IR:
# aten::fft_rfft2), which the gate reports as FAIL/EXPORT.
FORBIDDEN = {
    "DFT": "complex FFT", "STFT": "complex FFT", "MelWeightMatrix": "complex FFT",
    "MatMul": "MatMul-attention", "MatMulInteger": "MatMul-attention",
    "Gemm": "MatMul-attention", "Einsum": "MatMul-attention",
    "QLinearMatMul": "MatMul-attention",
    "Softmax": "Softmax", "LogSoftmax": "Softmax", "Hardmax": "Softmax",
    "Erf": "Erf",
    "ReduceL2": "ReduceL2", "LpNormalization": "ReduceL2",
    "DeformConv": "deformable/dynamic gather",
    "GridSample": "deformable/dynamic gather",
    "GatherND": "deformable/dynamic gather",
    "GatherElements": "deformable/dynamic gather",
    "ScatterND": "deformable/dynamic gather",
    "ScatterElements": "deformable/dynamic gather",
    "TopK": "deformable/dynamic gather",
    "NonZero": "value-dependent slicing",
    "Compress": "value-dependent slicing",
}

# INT8-caution ops, from src/export/op_coverage.py's QNN table. These are the
# ops the real INT8 leg actually stumbles on, so ANY growth escalates.
INT8_CAUTION = {"ReduceMean", "Sqrt", "Pow", "Div", "DepthToSpace", "Slice"}

MERGE_TOL = 1e-5

# ---------------------------------------------------------------------------
# pre-registered validation cases
# ---------------------------------------------------------------------------
CASES: dict[str, dict] = {
    "baseline": {},
    "dfmg_k7": {"use_decoder_freq_mining": True, "dfmg_bands": 4, "dfmg_kernel": 7},
    "dfmg_k11": {"use_decoder_freq_mining": True, "dfmg_bands": 4, "dfmg_kernel": 11},
}


# the "Nx faster than PromptIR" claim tiers and the MAC growth each survives,
# on the deliberately naive assumption that latency tracks MACs. It does not
# exactly -- our own graph is normalisation-heavy and bandwidth-bound, which is
# why MACs UNDERSTATE cost (src/models/complexity.py) -- so this is a triage
# signal only. The AI Hub INT8 profile job is the arbiter.
CLAIM_TIERS = ((97, 0.4313), (95, 2.5457), (90, 8.2427), (75, 29.891), (50, 94.837))


def claim_impact(d_macs_pct: float) -> str:
    """Which 'Nx faster than PromptIR' tier a MAC delta is still compatible with."""
    if d_macs_pct <= 0:
        return ("no MAC growth: the 97.4x claim and the 4.835 ms number stand "
                "as measured")
    for x, head in CLAIM_TIERS:
        if d_macs_pct <= head:
            return (f">= {x}x survives ({d_macs_pct:+.2f}% MACs vs {head:.2f}% "
                    f"headroom); tiers above {x}x are NOT safe -- re-profile "
                    f"before quoting any Nx or ms figure")
    return (f"{d_macs_pct:+.2f}% MACs exceeds even the >= 50x tier "
            f"({CLAIM_TIERS[-1][1]:.2f}%): the speed claim is at risk")


def classify(op: str) -> tuple[str, str]:
    """SUPPORTED / VERIFIED-HISTORICAL / FORBIDDEN / UNKNOWN for one op type."""
    if op in FORBIDDEN:
        return "FORBIDDEN", FORBIDDEN[op]
    if op in ALLOWED:
        return "SUPPORTED", "curated backend table"
    if op in HISTORICAL:
        return "VERIFIED-HISTORICAL", "present in a graph we profiled INT8 on device"
    return "UNKNOWN", "in neither list -- needs a real AI Hub INT8 job to resolve"


# ---------------------------------------------------------------------------
# build / export
# ---------------------------------------------------------------------------
def baseline_arch() -> dict:
    """The `arch` block of configs/train/s11_w24_kd.yaml, verbatim."""
    cfg = load_yaml(str(BASELINE_CFG))
    arch = cfg.get("arch")
    if not isinstance(arch, dict):
        raise SystemExit(f"no `arch` dict in {BASELINE_CFG}")
    return dict(arch)


def build(overrides: dict | None = None) -> nn.Module:
    arch = baseline_arch()
    arch.update(overrides or {})
    return build_student_v3(arch).eval()


def has_fusable_bank(model: nn.Module) -> bool:
    return any(isinstance(m, OrientedBasisBank) for m in model.modules())


def export(model: nn.Module, path: Path) -> Path:
    """Export at the fixed protocol shape, exactly the way deploy does:
    fuse_freq_gates() first (a no-op for a free-weight bank), then eval-mode
    torch.onnx.export at opset 17 with constant folding and no dynamic axes."""
    fuse_freq_gates(model)
    return export_onnx(model, path, EXPORT_SHAPE, opset=OPSET)


# ---------------------------------------------------------------------------
# C2 -- op-type diff
# ---------------------------------------------------------------------------
def hist_diff(base: dict[str, int], cand: dict[str, int]) -> dict:
    keys = sorted(set(base) | set(cand))
    deltas = {k: cand.get(k, 0) - base.get(k, 0) for k in keys}
    return {
        "new_types": sorted(k for k in keys if k not in base and cand.get(k, 0)),
        "removed_types": sorted(k for k in keys if k not in cand and base.get(k, 0)),
        "count_deltas": {k: d for k, d in deltas.items() if d},
        "n_nodes_base": sum(base.values()),
        "n_nodes_cand": sum(cand.values()),
    }


COUNT_GROWTH_ABS = 8
COUNT_GROWTH_REL = 0.20


def large_count_changes(base: dict[str, int], deltas: dict[str, int]) -> dict[str, str]:
    out = {}
    for op, d in deltas.items():
        b = base.get(op, 0)
        rel = abs(d) / b if b else float("inf")
        if abs(d) >= COUNT_GROWTH_ABS and rel >= COUNT_GROWTH_REL:
            pct = "new" if not b else f"{100 * d / b:+.1f}%"
            out[op] = f"{b} -> {b + d} ({d:+d}, {pct})"
    return out


# ---------------------------------------------------------------------------
# C3 -- value-dependent shape / index scan
# ---------------------------------------------------------------------------
# Ops whose output value is fully determined once the INPUT SHAPE is fixed.
# Propagation requires ALL inputs already constant, so a Mul or Add on the data
# path is never mistaken for shape arithmetic.
#
# Shape and Size are SEEDED as constant rather than propagated, because their
# input is a data tensor: the protocol is fixed-resolution (1,3,256,256), so a
# Shape output is a compile-time constant even though what it measures is not.
# That is the one assumption this scan rests on, and it is stated here so a
# reader can see it. Its only escape hatch is a tensor whose shape is itself
# data-dependent (the output of NonZero/Compress), and those two ops are flagged
# unconditionally by _ALWAYS_DYNAMIC below.
_SHAPE_SEED = {"Shape", "Size"}
_SHAPE_PURE = {
    "Constant", "ConstantOfShape", "Gather", "Unsqueeze",
    "Squeeze", "Concat", "Slice", "Add", "Sub", "Mul", "Div", "Mod", "Cast",
    "Range", "Min", "Max", "Floor", "Ceil", "Neg", "Abs", "Reshape",
    "Transpose", "Identity", "Expand", "Tile", "Where", "Equal", "Greater",
    "Less", "Not", "And", "Or", "Xor", "ReduceProd", "ReduceMin", "ReduceMax",
    "ReduceSum", "CumSum", "Clip", "Round", "Pow", "Sqrt", "Split", "Pad",
    "Flatten", "Ceil", "Sign",
}
# node input positions that must be graph-constant, per op type.
_SHAPE_INPUTS = {
    "Slice": (1, 2, 3, 4), "Reshape": (1,), "Resize": (1, 2, 3),
    "Upsample": (1,), "Expand": (1,), "Tile": (1,), "ConstantOfShape": (0,),
    "Gather": (1,), "GatherElements": (1,), "GatherND": (1,),
    "ScatterND": (1,), "ScatterElements": (1,), "TopK": (1,),
    "Split": (1,), "Pad": (1, 3), "OneHot": (0, 1, 2), "Range": (0, 1, 2),
}
_ALWAYS_DYNAMIC = {"NonZero", "Compress"}


def value_dependent_ops(onnx_path: Path) -> list[dict]:
    """Slice/Gather/Reshape/... whose shape or index input is computed from DATA.

    This is the blocker class, not an op-name class: AdaIR dies because the
    slice extent in FreModule.fft comes from `self.rate_conv(x).sigmoid()`, and
    MoCE-IR because which expert submodule runs is chosen by a tensor. Plain
    Slice and plain Gather are fine and appear 147 and 73 times in our own
    baseline (SimpleGate's chunk(2, dim=1), whose bounds are Shape arithmetic);
    a Slice fed by a Sigmoid is not.

    Each finding carries a `signature` naming the consuming op, the input
    position and the PRODUCER's op type -- deliberately free of tensor names, so
    a candidate can be diffed against the baseline without every renumbered
    node reading as new.
    """
    import onnx

    m = onnx.load(str(onnx_path))
    g = m.graph
    const = {i.name for i in g.initializer}
    if g.sparse_initializer:
        const |= {si.values.name for si in g.sparse_initializer}
    nodes = list(g.node)
    producer = {o: n for n in nodes for o in n.output if o}
    # a fixed input shape makes every Shape/Size output a compile-time constant
    for n in nodes:
        if n.op_type in _SHAPE_SEED:
            const.update(o for o in n.output if o)
    # fixed-point propagation over the shape-pure closure
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if n.op_type not in _SHAPE_PURE:
                continue
            if any(o in const for o in n.output if o):
                continue
            if all((not i) or i in const for i in n.input):
                const.update(o for o in n.output if o)
                changed = True
    findings: dict[str, dict] = {}

    def add(sig: str, detail: str) -> None:
        findings.setdefault(sig, {"signature": sig, "n": 0, "examples": []})
        f = findings[sig]
        f["n"] += 1
        if len(f["examples"]) < 3:
            f["examples"].append(detail)

    for n in nodes:
        if n.op_type in _ALWAYS_DYNAMIC:
            add(f"{n.op_type} is inherently value-dependent", n.name or "<unnamed>")
            continue
        for pos in _SHAPE_INPUTS.get(n.op_type, ()):
            if pos < len(n.input) and n.input[pos] and n.input[pos] not in const:
                src = producer.get(n.input[pos])
                src_op = src.op_type if src is not None else "graph-input"
                add(f"{n.op_type}.input[{pos}] <- {src_op}",
                    f"{n.name or '<unnamed>'} <- '{n.input[pos]}'")
    return sorted(findings.values(), key=lambda f: f["signature"])


# ---------------------------------------------------------------------------
# C4 -- training-only branch leak
# ---------------------------------------------------------------------------
def eval_dead_params(model: nn.Module, res: int = 64) -> set[str]:
    """Parameters that receive NO gradient from an eval-mode forward.

    Generic: it discovers `dfc_head` rather than being told about it, and it
    equally catches any future training-only head. An eval-dead parameter must
    not appear in the exported graph; a block whose parameters are ALL eval-dead
    is not wired into the network at all.
    """
    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
        p.grad = None
    x = torch.randn(1, 3, res, res)
    y = model(x)
    y.float().sum().backward()
    dead = {n for n, p in model.named_parameters() if p.grad is None}
    for p in model.parameters():
        p.grad = None
    return dead


def leak_check(model: nn.Module, onnx_path: Path, dead: set[str]) -> dict:
    """No eval-dead parameter name may appear in the ONNX graph.

    ONNX initializer names retain torch parameter names, and the TorchScript
    exporter also names nodes after their module path, so both are scanned.
    """
    import onnx

    m = onnx.load(str(onnx_path))
    init_names = {i.name for i in m.graph.initializer}
    node_names = {n.name for n in m.graph.node if n.name}
    leaks = []
    for name in sorted(dead):
        if name in init_names:
            leaks.append(f"{name}: exact ONNX initializer")
            continue
        hit = [i for i in init_names if name in i]
        if hit:
            leaks.append(f"{name}: initializer substring {hit[:3]}")
            continue
        mod = name.rsplit(".", 1)[0].replace(".", "/")
        hit = [n for n in node_names if mod and mod in n]
        if hit:
            leaks.append(f"{name}: node-name substring {sorted(hit)[:3]}")
    return {
        "eval_dead_params": sorted(dead),
        "n_eval_dead": len(dead),
        "n_initializers": len(init_names),
        "leaks": leaks,
    }


def known_training_only(model: nn.Module) -> set[str]:
    """The training-only parameters we KNOW about, for a known-answer check on
    the detector: DecoderFreqMiningGate.dfc_head runs only under self.training.
    If the detector misses these, the detector is broken and the gate says so.
    """
    out = set()
    for mod_name, m in model.named_modules():
        if isinstance(m, DecoderFreqMiningGate) and m.dfc_head is not None:
            for p_name, _ in m.dfc_head.named_parameters():
                out.add(f"{mod_name}.dfc_head.{p_name}" if mod_name else f"dfc_head.{p_name}")
    return out


def block_liveness(model: nn.Module, dead: set[str], prefixes: tuple[str, ...]) -> dict:
    """For each inserted block, how many of its parameters are eval-live."""
    out = {}
    for pre in prefixes:
        names = [n for n, _ in model.named_parameters() if n.startswith(pre)]
        if not names:
            continue
        live = [n for n in names if n not in dead]
        out[pre] = {"n_params": len(names), "n_live": len(live),
                    "n_dead": len(names) - len(live)}
    return out


# ---------------------------------------------------------------------------
# C5 -- exact merge
# ---------------------------------------------------------------------------
def equiv_kernel_fullconv(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Equivalent single kernel of depthwise w1 THEN depthwise w2.

    conv2d is CROSS-CORRELATION: (x * w)[n] = sum_m x[n+m] w[m]. Composing two,
        ((x * w1) * w2)[n] = sum_q x[n+q] * (w1 FULLCONV w2)[q],
    so the equivalent kernel is the FULL LINEAR CONVOLUTION of w1 and w2 -- which
    is why one kernel is flipped below. Getting this wrong yields the kernel with
    one factor reversed, which an interior-only test on a symmetric kernel does
    not notice.

    w1: (C,1,h1,s1), w2: (C,1,h2,s2)  ->  (C,1,h1+h2-1,s1+s2-1)
    """
    c, _, h1, s1 = w1.shape
    _, _, h2, s2 = w2.shape
    w1p = F.pad(w1, (s2 - 1, s2 - 1, h2 - 1, h2 - 1))
    w1p = w1p.view(1, c, h1 + 2 * (h2 - 1), s1 + 2 * (s2 - 1))
    out = F.conv2d(w1p, torch.flip(w2, dims=(-2, -1)), groups=c)
    return out.view(c, 1, h1 + h2 - 1, s1 + s2 - 1)


def equiv_kernel_corr(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """The WRONG convention (cross-correlation, no flip), kept as a live
    regression probe so the trap stays measured instead of remembered."""
    c, _, h1, s1 = w1.shape
    _, _, h2, s2 = w2.shape
    w1p = F.pad(w1, (s2 - 1, s2 - 1, h2 - 1, h2 - 1))
    w1p = w1p.view(1, c, h1 + 2 * (h2 - 1), s1 + 2 * (s2 - 1))
    out = F.conv2d(w1p, w2, groups=c)
    return out.view(c, 1, h1 + h2 - 1, s1 + s2 - 1)


def pad_to(w: torch.Tensor, k: int) -> torch.Tensor:
    """Centre zero-pad a (C,1,h,s) kernel to (C,1,k,k). Exact for odd k/h/s:
    padding the kernel and widening the input padding to match is an identity."""
    h, s = w.shape[-2:]
    assert h <= k and s <= k, f"kernel {h}x{s} exceeds target {k}x{k}"
    return F.pad(w, ((k - s) // 2, (k - s + 1) // 2, (k - h) // 2, (k - h + 1) // 2))


class SeparableBandBankStub(nn.Module):
    """Reference multi-branch separable band bank -- the merge contract, executable.

    Five depthwise branches, per-channel coefficients, NO nonlinearity between
    the branches and the sum, so the whole bank is a linear map of x and
    collapses to one k x k depthwise conv:
      B0  (1,k) then (k,1)          -- horizontal-long, vertical-short
      B1  (k,1) then (1,k)          -- the other composition order
      B2  (3,k-2) then (k-2,3)      -- factors OVERLAP in both axes
      B3  (kp,kp) isotropic
      B4  (1,1) pointwise
    Every branch's merged support is exactly k x k: h1+h2-1 = k and s1+s2-1 = k,
    which is itself a design constraint -- a branch whose factors compose to more
    than k x k cannot be folded into a k x k conv at all.

    PADDING IS PART OF THE CONTRACT. A two-conv branch pads p1+p2 on the FIRST
    conv and 0 on the second, so the intermediate feature map is never truncated
    at the border. `naive_padding=True` uses same-padding at each step instead --
    the second trap: it agrees with the merged conv in the interior and diverges
    at the boundary, so an interior-only test passes a broken merge.

    B2 is why the bank has five branches and not four. The trap bites only when
    the two factors have extent > 1 in the SAME axis: for a purely axis-separable
    pair like B0, the intermediate outside the image is x zero-extended through a
    filter of height 1, which is exactly zero, so same-padding happens to be
    exact and the trap stays invisible. B2's factors overlap in both axes, so the
    truncated intermediate is non-zero and the boundary error is real.
    """

    def __init__(self, C: int = 8, k: int = 7, kp: int = 3,
                 naive_padding: bool = False, seed: int = 0) -> None:
        super().__init__()
        assert k % 2 == 1 and kp % 2 == 1, "odd kernels only (centred padding)"
        assert k >= 5, "k >= 5 needed for the overlapping-factor branch B2"
        self.C, self.k, self.kp, self.naive = C, k, kp, naive_padding
        g = torch.Generator().manual_seed(seed)

        def w(h, s):
            return nn.Parameter(torch.randn(C, 1, h, s, generator=g) * 0.3)

        self.b0a, self.b0b = w(1, k), w(k, 1)
        self.b1a, self.b1b = w(k, 1), w(1, k)
        self.b2a, self.b2b = w(3, k - 2), w(k - 2, 3)
        self.iso = w(kp, kp)
        self.pt = w(1, 1)
        self.coef = nn.Parameter(torch.randn(5, C, generator=g) * 0.5 + 1.0)

    def _two(self, x, w1, w2):
        C = self.C
        p1 = ((w1.shape[-2] - 1) // 2, (w1.shape[-1] - 1) // 2)
        p2 = ((w2.shape[-2] - 1) // 2, (w2.shape[-1] - 1) // 2)
        if self.naive:
            z = F.conv2d(x, w1, padding=p1, groups=C)
            return F.conv2d(z, w2, padding=p2, groups=C)
        z = F.conv2d(x, w1, padding=(p1[0] + p2[0], p1[1] + p2[1]), groups=C)
        return F.conv2d(z, w2, padding=0, groups=C)

    def _one(self, x, w):
        p = ((w.shape[-2] - 1) // 2, (w.shape[-1] - 1) // 2)
        return F.conv2d(x, w, padding=p, groups=self.C)

    def forward(self, x):
        c = self.coef.view(5, 1, self.C, 1, 1)
        return (c[0] * self._two(x, self.b0a, self.b0b)
                + c[1] * self._two(x, self.b1a, self.b1b)
                + c[2] * self._two(x, self.b2a, self.b2b)
                + c[3] * self._one(x, self.iso)
                + c[4] * self._one(x, self.pt))

    def merged_weight(self, equiv=equiv_kernel_fullconv) -> torch.Tensor:
        k, C = self.k, self.C
        c = self.coef.view(5, C, 1, 1, 1)
        w = (c[0] * pad_to(equiv(self.b0a, self.b0b), k)
             + c[1] * pad_to(equiv(self.b1a, self.b1b), k)
             + c[2] * pad_to(equiv(self.b2a, self.b2b), k)
             + c[3] * pad_to(self.iso, k)
             + c[4] * pad_to(self.pt, k))
        return w

    def merge(self, equiv=equiv_kernel_fullconv) -> nn.Conv2d:
        conv = nn.Conv2d(self.C, self.C, self.k, padding=self.k // 2,
                         groups=self.C, bias=False)
        with torch.no_grad():
            conv.weight.copy_(self.merged_weight(equiv))
        return conv.eval()


def merge_selftest(C: int = 8, k: int = 7, kp: int = 3,
                   boundary_res: int = 9, interior_res: int = 33) -> dict:
    """C5. Always runs: the merge identity is a hard project requirement and the
    algebra is the same for every candidate bank.

    Reports a 2x3 table -- {correct, no-flip, naive-padding} x {boundary-inclusive
    9x9, interior-only crop of 33x33} -- so the two traps are visible as numbers
    rather than as a warning in a docstring.
    """
    torch.manual_seed(0)
    res: dict = {"C": C, "k": k, "kp": kp, "tol": MERGE_TOL,
                 "boundary_res": boundary_res, "interior_res": interior_res}

    def err(stub: SeparableBandBankStub, equiv, size, interior: bool) -> float:
        x = torch.randn(2, C, size, size)
        with torch.no_grad():
            a = stub(x)
            b = stub.merge(equiv)(x)
        if interior:
            m = k // 2 + kp // 2 + 1        # strictly beyond every kernel reach
            a, b = a[..., m:-m, m:-m], b[..., m:-m, m:-m]
        return float((a - b).abs().max())

    exact = SeparableBandBankStub(C, k, kp, naive_padding=False).eval()
    naive = SeparableBandBankStub(C, k, kp, naive_padding=True).eval()

    res["variants"] = {
        "correct (full-conv + p1+p2 padding)": {
            "boundary": err(exact, equiv_kernel_fullconv, boundary_res, False),
            "interior": err(exact, equiv_kernel_fullconv, interior_res, True),
        },
        "TRAP a: cross-correlation, no kernel flip": {
            "boundary": err(exact, equiv_kernel_corr, boundary_res, False),
            "interior": err(exact, equiv_kernel_corr, interior_res, True),
        },
        "TRAP b: same-padding at each branch step": {
            "boundary": err(naive, equiv_kernel_fullconv, boundary_res, False),
            "interior": err(naive, equiv_kernel_fullconv, interior_res, True),
        },
    }
    good = res["variants"]["correct (full-conv + p1+p2 padding)"]
    res["max_abs_diff"] = max(good["boundary"], good["interior"])
    res["numeric_ok"] = res["max_abs_diff"] < MERGE_TOL

    # the traps must actually be caught by the boundary test, or the test is
    # not testing anything.
    res["traps_caught_at_boundary"] = {
        n: v["boundary"] >= MERGE_TOL
        for n, v in res["variants"].items() if n.startswith("TRAP")
    }
    res["trap_b_hidden_in_interior"] = (
        res["variants"]["TRAP b: same-padding at each branch step"]["interior"]
        < MERGE_TOL)
    res["branches"] = ["(1,k)->(k,1)", "(k,1)->(1,k)", "(3,k-2)->(k-2,3) OVERLAPPING",
                       "(kp,kp) iso", "(1,1) pointwise"]

    # exactly ONE Conv in the merged export, vs the branch count unmerged.
    WORK.mkdir(parents=True, exist_ok=True)
    x_shape = (1, C, boundary_res, boundary_res)
    merged_path = WORK / "merge_stub_merged.onnx"
    unmerged_path = WORK / "merge_stub_unmerged.onnx"
    export_onnx(exact.merge(), merged_path, x_shape, opset=OPSET)
    hm = dict(op_histogram(merged_path))
    try:
        export_onnx(exact, unmerged_path, x_shape, opset=OPSET)
        hu = dict(op_histogram(unmerged_path))
    except Exception as exc:  # noqa: BLE001
        hu = {"_export_error": str(exc)}
    res["merged_conv_nodes"] = hm.get("Conv", 0)
    res["merged_op_histogram"] = hm
    res["unmerged_conv_nodes"] = hu.get("Conv", 0) if "Conv" in hu else hu
    res["single_conv_ok"] = res["merged_conv_nodes"] == 1
    res["ok"] = bool(res["numeric_ok"] and res["single_conv_ok"]
                     and all(res["traps_caught_at_boundary"].values()))
    return res


def model_fuse_check(overrides: dict) -> dict:
    """C5, applied to the actual arch: if it carries a reparameterisable bank
    (dfmg_basis_bank=True -> OrientedBasisBank), fuse_freq_gates() must not move
    the numbers and must not change the op histogram."""
    m = build(overrides)
    if not has_fusable_bank(m):
        return {"applicable": False,
                "note": "no reparameterisable bank in this arch "
                        "(the free-weight bank is already a single Conv); "
                        "the algebra is still gated by merge_selftest"}
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        before = m(x)
    n = fuse_freq_gates(m)
    with torch.no_grad():
        after = m(x)
    d = float((before - after).abs().max())
    return {"applicable": True, "n_gates_fused": n, "max_abs_diff": d,
            "ok": d < MERGE_TOL}


# ---------------------------------------------------------------------------
# negative control -- the gate must reject what it is supposed to reject
# ---------------------------------------------------------------------------
class _NegAttention(nn.Module):
    """MDTA-style attention: the thing AdaIR modulates with and we cannot ship.
    Must trip C3 on MatMul / Softmax / Erf."""

    def __init__(self, C: int = 8) -> None:
        super().__init__()
        self.qkv = nn.Conv2d(C, 3 * C, 1)
        self.proj = nn.Conv2d(C, C, 1)
        self.C = C

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = q.reshape(n, c, h * w)
        k = k.reshape(n, c, h * w)
        v = v.reshape(n, c, h * w)
        a = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        y = (a @ v).reshape(n, c, h, w)
        return self.proj(F.gelu(y))


class _NegDynIndex(nn.Module):
    """A channel gather whose INDICES are computed from the input -- the
    deformable / value-dependent-index blocker class. Must trip C3 twice: on the
    op name (GatherElements) and on the value-dependence scan."""

    def __init__(self, C: int = 8) -> None:
        super().__init__()
        self.pre = nn.Conv2d(C, C, 1)

    def forward(self, x):
        y = self.pre(x)
        idx = (y.abs() * 0.0).long()          # data-derived, still a legal index
        return torch.gather(y, 1, idx)


class _NegLeakHead(nn.Module):
    """A block whose auxiliary head is MEANT to be training-only but whose guard
    is missing, so the head reaches the output -- and therefore the graph.

    `guard=True` is the intended code (`if self.training`); `guard=False` is the
    bug. Both instances have identical parameter names, so the detector can
    declare the training-only set from the correct variant and the export can be
    taken from the buggy one. That is the pathology C4 exists to catch, and it is
    the one shape of leak that is actually reachable: see the N3a note below.
    """

    def __init__(self, C: int = 8, guard: bool = True) -> None:
        super().__init__()
        self.body = nn.Conv2d(C, C, 3, padding=1)
        self.aux_head = nn.Conv2d(C, 1, 1)
        self.guard = guard

    def forward(self, x):
        y = self.body(x)
        if self.training if self.guard else True:
            y = y + self.aux_head(y)
        return y


def negative_control() -> dict:
    """Prove the gate rejects what it must. A gate that has only ever been run
    on things that pass has not been tested.

    N1  forbidden ops        MDTA attention -> MatMul / Softmax / Erf
    N2  value-dependent idx  data-computed gather indices
    N3  training-only leak   an auxiliary head whose `self.training` guard is
                             missing, so it reaches the output and the graph
    N3a informational        the REAL DecoderFreqMiningGate exported in TRAIN
                             mode. dfc_head does NOT appear, because its output
                             is stored on the module (`self._last_dfc`) instead
                             of being returned, so the tracer prunes it. That
                             makes DFMG's head structurally unleakable -- but it
                             is a property of THIS block, not a general one: a
                             candidate that RETURNS its auxiliary output (most
                             aux-loss designs do) is exposed, which is why C4
                             scans the graph rather than trusting the pattern.
    C5's two traps are the negative control for the merge check and are measured
    in merge_selftest() above.
    """
    WORK.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    C, res = 8, 16

    # ---- N1 / N2 ---------------------------------------------------------
    for tag, mod, want in (("N1_forbidden_ops", _NegAttention(C),
                            {"MatMul", "Softmax", "Erf"}),
                           ("N2_value_dependent_index", _NegDynIndex(C),
                            {"GatherElements"})):
        p = WORK / f"neg_{tag}.onnx"
        try:
            export_onnx(mod.eval(), p, (1, C, res, res), opset=OPSET)
            hist = dict(op_histogram(p))
            verdicts = {op: classify(op)[0] for op in hist}
            forbidden = sorted(o for o, v in verdicts.items() if v == "FORBIDDEN")
            vdep = [f["signature"] for f in value_dependent_ops(p)]
            rec = {"exported": True, "op_types": sorted(hist),
                   "forbidden_flagged": forbidden,
                   "value_dependent_flagged": vdep,
                   "expected_forbidden": sorted(want)}
            rec["caught"] = bool(want & set(forbidden)) or bool(vdep)
        except Exception as exc:  # noqa: BLE001
            # an export failure is also a rejection -- FAIL/EXPORT
            rec = {"exported": False, "error": f"{type(exc).__name__}: {exc}",
                   "caught": True}
        out[tag] = rec

    # ---- N3: a guard that is missing -------------------------------------
    correct = _NegLeakHead(C, guard=True)
    buggy = _NegLeakHead(C, guard=False)
    buggy.load_state_dict(correct.state_dict())
    dead = eval_dead_params_on(correct, (1, C, res, res))
    known = {f"aux_head.{n}" for n, _ in correct.aux_head.named_parameters()}
    p = WORK / "neg_N3_unguarded_head.onnx"
    export_onnx(buggy.eval(), p, (1, C, res, res), opset=OPSET)
    lk = leak_check(correct.eval(), p, dead)
    out["N3_training_only_leak"] = {
        "eval_dead_params": sorted(dead),
        "known_training_only": sorted(known),
        "detector_found_known": known <= dead,
        "leaks": lk["leaks"],
        "caught": bool(lk["leaks"]) and known <= dead,
    }

    # ---- N3a: informational, on the real block ---------------------------
    gate = DecoderFreqMiningGate(16, bands=4, kernel=7, dfc_head=True)
    gdead = eval_dead_params_on(gate, (1, 16, res, res))
    gknown = {f"dfc_head.{n}" for n, _ in gate.dfc_head.named_parameters()}
    gp = WORK / "neg_N3a_dfmg_train_mode.onnx"
    gate.train()
    torch.onnx.export(gate, torch.randn(1, 16, res, res), str(gp),
                      input_names=["input"], output_names=["output"],
                      opset_version=OPSET, do_constant_folding=True,
                      dynamic_axes=None,
                      training=torch.onnx.TrainingMode.TRAINING)
    glk = leak_check(gate.eval(), gp, gdead)
    out["N3a_dfmg_train_mode_note"] = {
        "known_training_only": sorted(gknown),
        "detector_found_known": gknown <= gdead,
        "leaks_when_exported_in_train_mode": glk["leaks"],
        "finding": "dfc_head does not reach the graph even in TRAIN mode: its "
                   "output goes to self._last_dfc, never to a forward() return "
                   "value, so the tracer prunes it. DFMG's head is therefore "
                   "structurally unleakable -- but a candidate block that "
                   "RETURNS its auxiliary output is not, which is why C4 scans "
                   "initializer and node names instead of trusting the idiom.",
    }

    out["all_caught"] = all(v.get("caught") for k, v in out.items()
                            if k.startswith("N") and "caught" in v)
    return out


def eval_dead_params_on(model: nn.Module, shape: tuple[int, ...]) -> set[str]:
    """eval_dead_params for a module that is not a 3-channel image model."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
        p.grad = None
    model(torch.randn(*shape)).float().sum().backward()
    dead = {n for n, p in model.named_parameters() if p.grad is None}
    for p in model.parameters():
        p.grad = None
    return dead


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------
def baseline_reference(verify: bool, want_flops: bool) -> dict:
    """Baseline params/MACs and op histogram.

    The histogram is cached at /tmp/base_w24_hist.json (28 op types, Conv 250,
    Mul 398, Add 291, ...). --verify-baseline-hist re-exports and asserts the
    cache still matches, so the cache is a saved measurement, not a belief.
    """
    WORK.mkdir(parents=True, exist_ok=True)
    m = build({})
    params = count_params(m)
    macs = measure(m, EXPORT_SHAPE).macs if want_flops else None

    cached = None
    if BASELINE_HIST_CACHE.exists():
        cached = {k: int(v) for k, v in
                  json.loads(BASELINE_HIST_CACHE.read_text()).items()}

    fresh = None
    if verify or cached is None:
        path = export(build({}), WORK / "baseline_w24.onnx")
        fresh = dict(op_histogram(path))

    if cached is not None and fresh is not None:
        match = cached == fresh
        only_c = {k: cached[k] for k in set(cached) - set(fresh)}
        only_f = {k: fresh[k] for k in set(fresh) - set(cached)}
        diff = {k: (cached[k], fresh[k]) for k in set(cached) & set(fresh)
                if cached[k] != fresh[k]}
        verification = {"checked": True, "match": match,
                        "only_in_cache": only_c, "only_in_fresh": only_f,
                        "count_mismatches": diff}
    elif cached is not None:
        verification = {"checked": False,
                        "note": "cache reused unverified; pass --verify-baseline-hist"}
    else:
        verification = {"checked": False, "note": "no cache; used a fresh export"}

    hist = fresh if fresh is not None else cached
    return {"params": params, "macs": macs, "hist": hist,
            "n_op_types": len(hist), "n_nodes": sum(hist.values()),
            "hist_verification": verification}


def run_case(name: str, overrides: dict, base: dict, want_flops: bool) -> dict:
    r: dict = {"name": name, "overrides": overrides,
               "verdict": "FAIL", "fails": [], "conditionals": []}
    WORK.mkdir(parents=True, exist_ok=True)

    # ---- C4a eval-liveness (needed by C1 and C4; cheap, at 64x64) --------
    dead = eval_dead_params(build(overrides))
    known = known_training_only(build(overrides))

    # ---- C1 budget -------------------------------------------------------
    m = build(overrides)
    params = count_params(m)
    dp = params - base["params"]
    # a training-only parameter costs training memory but never ships, so the
    # deployed delta is the one an on-device budget has to accommodate.
    dead_n = sum(p.numel() for n, p in m.named_parameters() if n in dead)
    dep = params - dead_n
    ddep = dep - base["params"]
    r["C1_budget"] = {
        "params": params, "d_params": dp,
        "d_params_pct": 100.0 * dp / base["params"],
        "training_only_params": dead_n,
        "deployed_params": dep, "d_deployed_params": ddep,
        "d_deployed_params_pct": 100.0 * ddep / base["params"],
    }
    if want_flops:
        macs = measure(build(overrides), EXPORT_SHAPE).macs
        dm = macs - base["macs"]
        pct = 100.0 * dm / base["macs"]
        r["C1_budget"].update({
            "macs": macs, "gmacs": macs / 1e9, "d_macs": dm,
            "d_macs_pct": pct, "claim_impact": claim_impact(pct),
        })
    detector_ok = known <= dead
    prefixes = tuple(sorted({n.split(".")[0] for n in
                             (set(dead) | known)} - {""})) or ()
    blocks = block_liveness(build(overrides), dead,
                            ("freq_gates", "band_gates", "streak_gates",
                             "strip_gates", "task_film") + prefixes)

    # ---- C2 export + diff ------------------------------------------------
    onnx_path = WORK / f"{name}.onnx"
    try:
        export(build(overrides), onnx_path)
        r["onnx"] = str(onnx_path)
    except Exception as exc:  # noqa: BLE001
        r["C2_op_diff"] = {"export_ok": False, "error": f"{type(exc).__name__}: {exc}"}
        r["fails"].append("EXPORT")
        r["C5_merge_model"] = model_fuse_check(overrides)
        return r

    hist = dict(op_histogram(onnx_path))
    d = hist_diff(base["hist"], hist)
    d["export_ok"] = True
    d["n_op_types"] = len(hist)
    d["large_count_changes"] = large_count_changes(base["hist"], d["count_deltas"])
    d["int8_caution_growth"] = {k: v for k, v in d["count_deltas"].items()
                                if k in INT8_CAUTION and v > 0}
    d["histogram"] = hist
    r["C2_op_diff"] = d

    # ---- C3 backend verdict per NEW op type + value-dependence -----------
    verdicts = {op: dict(zip(("verdict", "reason"), classify(op)))
                for op in d["new_types"]}
    vdep = value_dependent_ops(onnx_path)
    base_vdep_path = WORK / "baseline_w24.onnx"
    if not base_vdep_path.exists():
        export(build({}), base_vdep_path)
    base_vdep = value_dependent_ops(base_vdep_path)
    base_sigs = {f["signature"] for f in base_vdep}
    new_vdep = [f for f in vdep if f["signature"] not in base_sigs]
    r["C3_backend"] = {
        "new_op_verdicts": verdicts,
        "forbidden": sorted(o for o, v in verdicts.items() if v["verdict"] == "FORBIDDEN"),
        "unknown": sorted(o for o, v in verdicts.items() if v["verdict"] == "UNKNOWN"),
        "value_dependent_baseline": base_vdep,
        "value_dependent_candidate": vdep,
        "new_value_dependent": new_vdep,
    }

    # ---- C4 leak ---------------------------------------------------------
    lk = leak_check(build(overrides), onnx_path, dead)
    lk["known_training_only"] = sorted(known)
    lk["detector_found_known_training_only"] = detector_ok
    lk["block_liveness"] = blocks
    r["C4_leak"] = lk

    # ---- C5 merge --------------------------------------------------------
    r["C5_merge_model"] = model_fuse_check(overrides)

    # ---- verdict ---------------------------------------------------------
    f, c = r["fails"], r["conditionals"]
    if r["C3_backend"]["forbidden"]:
        f.append("FORBIDDEN_OP")
    if r["C3_backend"]["unknown"]:
        f.append("UNKNOWN_OP")
    if new_vdep:
        f.append("VALUE_DEPENDENT_SHAPE")
    if lk["leaks"]:
        f.append("TRAINING_ONLY_LEAK")
    if not detector_ok:
        f.append("LEAK_DETECTOR_BROKEN")
    dead_blocks = [k for k, v in blocks.items() if v["n_live"] == 0]
    if dead_blocks:
        f.append(f"BLOCK_NOT_WIRED:{','.join(dead_blocks)}")
    if r["C5_merge_model"].get("applicable") and not r["C5_merge_model"].get("ok"):
        f.append("EXACT_MERGE")
    if d["new_types"]:
        c.append("NEW_OP_TYPES:" + ",".join(d["new_types"]))
    if d["int8_caution_growth"]:
        c.append("INT8_CAUTION_GROWTH:" +
                 ",".join(f"{k}{v:+d}" for k, v in d["int8_caution_growth"].items()))
    if r["C1_budget"]["d_params_pct"] > PARAM_BUDGET_PCT:
        c.append(f"PARAM_BUDGET>{PARAM_BUDGET_PCT}%")
    if want_flops and r["C1_budget"]["d_macs_pct"] > MAC_BUDGET_PCT:
        c.append(f"MAC_BUDGET>{MAC_BUDGET_PCT}%")
    if d["removed_types"]:
        c.append("REMOVED_OP_TYPES:" + ",".join(d["removed_types"]))
    r["verdict"] = "FAIL" if f else ("CONDITIONAL" if c else "PASS")
    return r


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_case(r: dict, base: dict, want_flops: bool) -> None:
    print("=" * 78)
    print(f"CASE  {r['name']}    overrides: {r['overrides'] or '{} (baseline)'}")
    print("=" * 78)

    b = r["C1_budget"]
    print(f"  C1 BUDGET   params {b['params']:,}  "
          f"({b['d_params']:+,} = {b['d_params_pct']:+.4f}% vs baseline "
          f"{base['params']:,})")
    if b["training_only_params"]:
        print(f"              of which training-only (never ships): "
              f"{b['training_only_params']:,}  ->  deployed "
              f"{b['deployed_params']:,} ({b['d_deployed_params']:+,} = "
              f"{b['d_deployed_params_pct']:+.4f}%)")
    if want_flops and "macs" in b:
        print(f"              MACs   {b['gmacs']:.4f} G "
              f"({b['d_macs']:+,} = {b['d_macs_pct']:+.4f}% vs "
              f"{base['macs'] / 1e9:.4f} G)   @{EXPORT_SHAPE[2]}x{EXPORT_SHAPE[3]}")
        print(f"              claim impact: {b['claim_impact']}")

    d = r["C2_op_diff"]
    if not d.get("export_ok"):
        print(f"  C2 OP DIFF  EXPORT FAILED: {d['error']}")
    else:
        print(f"  C2 OP DIFF  {d['n_op_types']} op types "
              f"(baseline {base['n_op_types']}), "
              f"{d['n_nodes_cand']} nodes (baseline {d['n_nodes_base']})")
        print(f"              NEW op types    : {d['new_types'] or 'NONE  <- zero diff'}")
        if d["removed_types"]:
            print(f"              REMOVED op types: {d['removed_types']}")
        if d["large_count_changes"]:
            print("              large count changes:")
            for op, s in sorted(d["large_count_changes"].items()):
                print(f"                  {op:<20} {s}")
        elif d["count_deltas"]:
            print("              count deltas (all small): " +
                  ", ".join(f"{k}{v:+d}" for k, v in sorted(d["count_deltas"].items())))
        else:
            print("              count deltas    : NONE")
        if d["int8_caution_growth"]:
            print("              INT8-caution ops GREW: " +
                  ", ".join(f"{k}{v:+d}" for k, v in
                            sorted(d["int8_caution_growth"].items())))

        c3 = r["C3_backend"]
        print("  C3 BACKEND  verdict per NEW op type:")
        if not c3["new_op_verdicts"]:
            print("                  (none -- nothing to adjudicate)")
        for op, v in sorted(c3["new_op_verdicts"].items()):
            print(f"                  {op:<20} {v['verdict']:<20} {v['reason']}")
        print(f"              value-dependent shape/index signatures: candidate "
              f"{len(c3['value_dependent_candidate'])}, baseline "
              f"{len(c3['value_dependent_baseline'])}, NEW "
              f"{[f['signature'] for f in c3['new_value_dependent']] or 'NONE'}")
        for f in c3["value_dependent_candidate"]:
            print(f"                  ({f['n']}x) {f['signature']}")

        lk = r["C4_leak"]
        print(f"  C4 LEAK     eval-dead params {lk['n_eval_dead']} "
              f"(known training-only: {len(lk['known_training_only'])}, "
              f"detector found them: {lk['detector_found_known_training_only']})")
        for n in lk["known_training_only"][:4]:
            print(f"                  training-only: {n}")
        if len(lk["known_training_only"]) > 4:
            print(f"                  ... +{len(lk['known_training_only']) - 4} more")
        print(f"              leaks into exported graph: "
              f"{lk['leaks'] or 'NONE  <- clean'}  "
              f"({lk['n_initializers']} initializers scanned)")
        for k, v in sorted(lk["block_liveness"].items()):
            print(f"              block '{k}': {v['n_live']}/{v['n_params']} "
                  f"params eval-live, {v['n_dead']} eval-dead")

    mm = r["C5_merge_model"]
    if mm.get("applicable"):
        print(f"  C5 MERGE    fused {mm['n_gates_fused']} gate(s), "
              f"max|diff| {mm['max_abs_diff']:.3e} -> "
              f"{'OK' if mm['ok'] else 'INEXACT'}")
    else:
        print(f"  C5 MERGE    n/a for this arch -- {mm['note']}")

    print(f"\n  VERDICT: {r['verdict']}")
    for x in r["fails"]:
        print(f"      FAIL        {x}")
    for x in r["conditionals"]:
        print(f"      CONDITIONAL {x}")
    if r["verdict"] == "CONDITIONAL":
        print("      -> NOT cleared to train. Submit the real AI Hub INT8 job "
              "(reports/block_budget.md) and record latency + layers-on-NPU.")
    if r["verdict"] == "PASS":
        print("      -> zero new op types, no leak, budget clean: cleared to TRAIN.")
        print("         COMPILE risk is unchanged -- the INT8 compiler has already "
              "accepted this exact")
        print("         op set at 1347/1347 layers on NPU. LATENCY is not: a "
              "PASS is not a")
        print("         millisecond. Re-profile on AI Hub before quoting any ms "
              "or Nx figure.")
    print()


def print_merge(ms: dict) -> None:
    print("=" * 78)
    print("C5  EXACT-MERGE SELF-TEST  (hard project requirement, arch-independent)")
    print("=" * 78)
    print(f"  bank: C={ms['C']}, k={ms['k']}, kp={ms['kp']}; "
          f"boundary test {ms['boundary_res']}x{ms['boundary_res']}, "
          f"interior test {ms['interior_res']}x{ms['interior_res']} centre crop; "
          f"tol {ms['tol']:.0e}")
    print(f"  branches: {', '.join(ms['branches'])}")
    print(f"  {'merge convention':<44}{'boundary':>12}{'interior':>12}")
    print("  " + "-" * 68)
    for n, v in ms["variants"].items():
        print(f"  {n:<44}{v['boundary']:>12.3e}{v['interior']:>12.3e}")
    print(f"\n  correct convention max|diff| {ms['max_abs_diff']:.3e} "
          f"< {ms['tol']:.0e}: {ms['numeric_ok']}")
    print(f"  merged export Conv nodes = {ms['merged_conv_nodes']} "
          f"(unmerged: {ms['unmerged_conv_nodes']}) -> "
          f"exactly one: {ms['single_conv_ok']}")
    print(f"  both traps caught by the boundary test: "
          f"{ms['traps_caught_at_boundary']}")
    print(f"  trap (b) invisible to an interior-only test: "
          f"{ms['trap_b_hidden_in_interior']}  "
          f"<- why the boundary test is the one that counts")
    print(f"  C5 SELF-TEST: {'PASS' if ms['ok'] else 'FAIL'}\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Deployability pass/fail gate for candidate frequency blocks.")
    ap.add_argument("--case", default="all",
                    help="baseline | dfmg_k7 | dfmg_k11 | all | custom")
    ap.add_argument("--name", default="custom", help="label for a --set arch")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="arch override, repeatable (YAML-coerced value)")
    ap.add_argument("--verify-baseline-hist", action="store_true",
                    help="re-export the baseline and assert /tmp/base_w24_hist.json matches")
    ap.add_argument("--no-flops", action="store_true",
                    help="skip MAC counting (saves a 256x256 CPU forward per case)")
    ap.add_argument("--no-merge-selftest", action="store_true")
    ap.add_argument("--negative-control", action="store_true",
                    help="prove the gate rejects forbidden ops, value-dependent "
                         "indices and a training-only leak")
    ap.add_argument("--json", default=None, help="write the full result dict here")
    ap.add_argument("--allow-gpu", action="store_true",
                    help="do not force CUDA_VISIBLE_DEVICES='' (default: force it)")
    args = ap.parse_args()

    import yaml
    overrides = {}
    for kv in args.set:
        if "=" not in kv:
            ap.error(f"--set expects KEY=VAL, got {kv!r}")
        k, v = kv.split("=", 1)
        overrides[k.strip()] = yaml.safe_load(v)

    if overrides:
        cases = [(args.name, overrides)]
    elif args.case == "all":
        cases = list(CASES.items())
    elif args.case in CASES:
        cases = [(args.case, CASES[args.case])]
    else:
        ap.error(f"unknown --case {args.case!r}; pick from {list(CASES)} or use --set")

    want_flops = not args.no_flops
    torch.manual_seed(0)

    print(f"\nblock_export_gate  |  baseline arch: {BASELINE_CFG.relative_to(REPO)}")
    print(f"                   |  export {EXPORT_SHAPE} opset {OPSET}, "
          f"torch {torch.__version__}")
    print(f"                   |  device numbers: ours {OURS_LATENCY_MS} ms INT8, "
          f"{OURS_LAYERS}/{OURS_LAYERS} on NPU; PromptIR {PROMPTIR_LATENCY_MS} ms\n")

    base = baseline_reference(args.verify_baseline_hist, want_flops)
    hv = base["hist_verification"]
    print(f"BASELINE   params {base['params']:,}"
          + (f", MACs {base['macs'] / 1e9:.4f} G" if want_flops else "")
          + f", {base['n_op_types']} op types, {base['n_nodes']} nodes")
    if hv.get("checked"):
        print(f"           /tmp/base_w24_hist.json vs fresh export: "
              f"{'MATCH -- cache reused' if hv['match'] else 'MISMATCH'}")
        if not hv["match"]:
            print(f"           only_in_cache={hv['only_in_cache']} "
                  f"only_in_fresh={hv['only_in_fresh']} "
                  f"count_mismatches={hv['count_mismatches']}")
    else:
        print(f"           baseline histogram: {hv['note']}")
    print()

    out = {"baseline": {k: v for k, v in base.items()},
           "export_shape": list(EXPORT_SHAPE), "opset": OPSET,
           "torch": torch.__version__, "cases": {}}

    ms = None
    if not args.no_merge_selftest:
        ms = merge_selftest()
        out["C5_merge_selftest"] = ms
        print_merge(ms)

    nc = None
    if args.negative_control:
        nc = negative_control()
        out["negative_control"] = nc
        print("=" * 78)
        print("NEGATIVE CONTROL  (the gate must reject these)")
        print("=" * 78)
        for k, v in nc.items():
            if not k.startswith("N") or "caught" not in v:
                continue
            print(f"  {k:<26} caught: {v['caught']}")
            if not v.get("exported", True):
                print(f"      export rejected: {v['error'][:110]}")
            else:
                if "forbidden_flagged" in v:
                    print(f"      op types        : {v['op_types']}")
                    print(f"      FORBIDDEN       : {v['forbidden_flagged']}")
                    print(f"      value-dependent : {v['value_dependent_flagged']}")
                if "leaks" in v:
                    print(f"      declared training-only : {v['known_training_only']}")
                    print(f"      detector agreed        : {v['detector_found_known']}")
                    print(f"      leaks                  : {v['leaks']}")
        n3a = nc.get("N3a_dfmg_train_mode_note")
        if n3a:
            print(f"  N3a (informational, real DFMG in TRAIN mode)")
            print(f"      leaks: {n3a['leaks_when_exported_in_train_mode'] or 'NONE'}"
                  f"  -- {n3a['finding'][:96]}...")
        print(f"\n  NEGATIVE CONTROL: "
              f"{'PASS -- all rejected' if nc['all_caught'] else 'FAIL -- something slipped through'}\n")

    for name, ov in cases:
        r = run_case(name, ov, base, want_flops)
        out["cases"][name] = r
        print_case(r, base, want_flops)

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    if ms is not None:
        print(f"  {'C5 merge self-test':<24} {'PASS' if ms['ok'] else 'FAIL'}")
    if nc is not None:
        print(f"  {'negative control':<24} "
              f"{'PASS' if nc['all_caught'] else 'FAIL'}")
    for name, r in out["cases"].items():
        extra = ", ".join(r["fails"] + r["conditionals"])
        print(f"  {name:<24} {r['verdict']:<12} {extra}")
    print()

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1, default=str))
        print(f"  wrote {p}")

    bad = [n for n, r in out["cases"].items() if r["verdict"] == "FAIL"]
    if ms is not None and not ms["ok"]:
        bad.append("C5_merge_selftest")
    if nc is not None and not nc["all_caught"]:
        bad.append("negative_control")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
