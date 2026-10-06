"""Run from repo root: pytest -q reports/decoder_block/test_block.py

Writes a small reports/decoder_block/test_results.json on success or failure.
Requires torch and onnx in the director's environment.
"""
from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path

import onnx
import torch
from torch import nn

from block import MeanOrthogonalCorrectionEscrow


RESULT = Path(__file__).with_name("test_results.json")
ALLOWED_COMPUTE_OPS = {
    "Conv", "GlobalAveragePool", "Add", "Sub", "Mul", "Sigmoid", "Resize",
}
# ONNX Constant stores the static resize scale; it is graph metadata, not a
# runtime compute operator.
ALLOWED_GRAPH_OPS = ALLOWED_COMPUTE_OPS | {"Constant"}


def conv_macs(model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> int:
    total = 0
    hooks = []

    def count(module: nn.Conv2d, args, output):
        nonlocal total
        batch, out_channels, height, width = output.shape
        kh, kw = module.kernel_size
        total += (
            batch * out_channels * height * width
            * (module.in_channels // module.groups) * kh * kw
        )

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(count))
    try:
        with torch.no_grad():
            model(*inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return total


def test_block() -> None:
    result = {"status": "running"}
    try:
        torch.manual_seed(0)

        # S48 channel widths; full-resolution sizes 256 and 192.
        for full_size in (256, 192):
            model = MeanOrthogonalCorrectionEscrow().eval()
            d2 = torch.randn(1, 48, full_size // 2, full_size // 2)
            d1 = torch.randn(1, 24, full_size, full_size)
            base = torch.randn(1, 3, full_size, full_size)
            with torch.no_grad():
                output = model(d2, d1, base)
            assert output.shape == base.shape
            assert torch.equal(output, base), "block must be exactly identity"

        # Generic adjacent-stage widths 192/96 also preserve shape and identity.
        model_wide = MeanOrthogonalCorrectionEscrow(192, 96).eval()
        d2_wide = torch.randn(1, 192, 96, 96)
        d1_wide = torch.randn(1, 96, 192, 192)
        base_wide = torch.randn(1, 3, 192, 192)
        with torch.no_grad():
            output_wide = model_wide(d2_wide, d1_wide, base_wide)
        assert output_wide.shape == base_wide.shape
        assert torch.equal(output_wide, base_wide)

        model = MeanOrthogonalCorrectionEscrow().eval()
        assert sum(p.numel() for p in model.parameters()) == 2239
        d2 = torch.randn(1, 48, 128, 128)
        d1 = torch.randn(1, 24, 256, 256)
        base = torch.randn(1, 3, 256, 256)
        measured_macs = conv_macs(model, (d2, d1, base))
        assert measured_macs == 44_040_336

        # Test the defining constraint after the heads cease to be zero.
        with torch.no_grad():
            model.to_rgb.weight.normal_(0, 0.01)
            model.rgb_offset.weight.normal_(0, 0.01)
            output = model(d2, d1, base)
            expected_mean = model.rgb_offset(
                torch.nn.functional.adaptive_avg_pool2d(d2, 1)
            )
            actual_mean = torch.nn.functional.adaptive_avg_pool2d(
                output - base, 1
            )
        assert torch.allclose(actual_mean, expected_mean, atol=2e-6, rtol=1e-5)

        # Export the zero-initialized deployment graph with fixed shapes.
        export_model = MeanOrthogonalCorrectionEscrow().eval()
        buffer = io.BytesIO()
        torch.onnx.export(
            export_model,
            (d2, d1, base),
            buffer,
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            input_names=["d2", "d1", "base_rgb"],
            output_names=["restored_rgb"],
        )
        graph = onnx.load_model_from_string(buffer.getvalue()).graph
        histogram = dict(sorted(Counter(node.op_type for node in graph.node).items()))
        assert set(histogram) <= ALLOWED_GRAPH_OPS, histogram
        assert "Conv" in histogram
        assert "GlobalAveragePool" in histogram
        assert "Resize" in histogram

        result = {
            "status": "passed",
            "tested_full_sizes": [192, 256],
            "tested_channel_pairs": [[48, 24], [192, 96]],
            "identity_at_init": True,
            "post_gate_mean_constraint": True,
            "parameters": 2239,
            "conv_macs_at_256": measured_macs,
            "onnx_opset": 17,
            "onnx_op_histogram": histogram,
        }
    except BaseException as exc:
        result = {
            "status": "failed",
            "exception": type(exc).__name__,
            "message": str(exc),
        }
        raise
    finally:
        RESULT.write_text(json.dumps(result, indent=2) + "\n")
