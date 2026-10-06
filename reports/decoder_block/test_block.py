"""Run from the repo root with pytest reports/decoder_block/test_block.py."""

from __future__ import annotations

from collections import Counter
from io import BytesIO

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from reports.decoder_block.block import PhaseLockedDecoderBlock


@pytest.mark.parametrize(
    "channels,hidden,size",
    [(48, 160, 128), (24, 64, 256), (96, 64, 64), (192, 64, 32)],
)
def test_shape_and_exact_identity_at_initialization(channels, hidden, size):
    block = PhaseLockedDecoderBlock(channels, hidden).eval()
    x = torch.randn(1, channels, size, size)
    with torch.no_grad():
        output = block(x)
    assert output.shape == x.shape
    assert torch.equal(output, x)


def test_warm_started_core_function_is_exact():
    first = nn.Conv2d(24, 24, 3, padding=1)
    second = nn.Conv2d(24, 24, 1)
    x = torch.randn(1, 24, 32, 32)
    reference = second(first(x))
    block = PhaseLockedDecoderBlock(24, 64, first, second)
    assert torch.equal(block(x), reference)


def test_new_path_preserves_within_cell_detail():
    block = PhaseLockedDecoderBlock(24, 64).eval()
    with torch.no_grad():
        nn.init.normal_(block.project.weight, std=0.01)
        nn.init.normal_(block.project.bias, std=0.01)
        x = torch.randn(1, 24, 32, 32)
        y = block(x)

        def detail(t):
            return t - F.interpolate(
                F.avg_pool2d(t, 2, 2), scale_factor=2, mode="nearest"
            )

        torch.testing.assert_close(detail(y), detail(x), atol=1e-5, rtol=1e-5)


def test_parameter_and_mac_counts():
    d2 = PhaseLockedDecoderBlock(48, 160)
    d1 = PhaseLockedDecoderBlock(24, 64)
    assert sum(p.numel() for p in d2.parameters()) == 42_928
    assert sum(p.numel() for p in d1.parameters()) == 7_960
    assert d2.extra_macs(128, 128) == 173_670_400
    assert d1.extra_macs(256, 256) == 126_877_696
    assert d2.extra_macs(128, 128) + d1.extra_macs(256, 256) < 350_000_000

    # S48's two NAFBlocks: spatial convs plus 1×1 SCA on its pooled tensor.
    def pair_macs(c, side):
        return 2 * ((6 * c * c + 18 * c) * side * side + c * c)

    assert pair_macs(48, 128) == 481_300_992
    assert pair_macs(24, 256) == 509_609_088


def test_onnx_opset17_new_path_uses_allowed_compute_ops():
    onnx = pytest.importorskip("onnx")
    block = PhaseLockedDecoderBlock(24, 64).eval()
    x = torch.randn(1, 24, 256, 256)
    stream = BytesIO()
    torch.onnx.export(
        block,
        x,
        stream,
        opset_version=17,
        input_names=["x"],
        output_names=["y"],
        do_constant_folding=True,
    )
    graph = onnx.load_from_string(stream.getvalue()).graph
    histogram = Counter(node.op_type for node in graph.node)

    # Constant supplies static split and resize attributes, not runtime data.
    compute = set(histogram) - {"Constant", "Identity"}
    allowed = {
        "Conv",
        "AveragePool",
        "Add",
        "Sub",
        "Mul",
        "Sigmoid",
        "Relu",
        "Clip",
        "Concat",
        "Split",
        "Slice",
        "MaxPool",
        "GlobalAveragePool",
        "DepthToSpace",
        "SpaceToDepth",
        "Resize",
    }
    assert compute <= allowed, histogram
    assert {"Conv", "AveragePool", "Add", "Resize"} <= compute

