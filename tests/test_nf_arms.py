"""Normalisation-free go/no-go arms (NF-*): defaults untouched, variants build, stay bounded,
MAG starts as identity, and the NPU-relevant graphs carry no LayerNorm ops."""
import pytest
import torch

from src.models.nafnet import NAFBlock, NAFNet
from src.train.train import build_config, build_model

ARMS = ["Q-A", "NF-SGLU", "NF-DYT", "NF-FIXC", "NF-MAG"]


def test_default_nafblock_is_unchanged():
    torch.manual_seed(0); a = NAFBlock(8)
    torch.manual_seed(0); b = NAFBlock(8, gate_type="simple")
    x = torch.randn(2, 8, 16, 16)
    with torch.no_grad():
        for m in (a, b):
            m.beta.fill_(0.5); m.gamma.fill_(0.5)
        assert torch.equal(a(x), b(x))


@pytest.mark.parametrize("arm", ARMS)
def test_arm_builds_with_matched_params(arm):
    ref = sum(p.numel() for p in build_model(build_config("Q-A", 10, 2, 1e-3)).parameters())
    m = build_model(build_config(arm, 10, 2, 1e-3))
    n = sum(p.numel() for p in m.parameters())
    assert abs(n - ref) / ref < 0.05, (arm, n, ref)
    y = m(torch.rand(1, 3, 64, 64))
    assert y.shape == (1, 3, 64, 64) and torch.isfinite(y).all()


def test_mag_block_is_identity_at_init():
    from src.models.mag import MAGBlock
    b = MAGBlock(8)
    x = torch.randn(1, 8, 16, 16)
    assert torch.allclose(b(x), x)


def test_bounded_variants_grow_linearly():
    """Residual-branch gain at input scale 100 stays O(1) for the bounded blocks; the
    unbounded NAFBlock (affine norm) explodes -- the algebra the go/no-go test builds on."""
    from src.models.mag import MAGBlock
    torch.manual_seed(0)
    blocks = {"simple": NAFBlock(16, norm_type="affine"),
              "sigmoid": NAFBlock(16, norm_type="affine", gate_type="sigmoid"),
              "mag": MAGBlock(16)}
    x = torch.randn(1, 16, 32, 32)
    gain = {}
    with torch.no_grad():
        for k, b in blocks.items():
            for n, p in b.named_parameters():
                if "beta" in n or "gamma" in n:
                    p.fill_(1.0)
                elif p.abs().sum() == 0:
                    p.copy_(0.1 * torch.randn_like(p))
            xs = 100 * x
            gain[k] = float((b(xs) - xs).norm() / xs.norm())
    assert gain["simple"] > 1e3
    assert gain["sigmoid"] < 10 and gain["mag"] < 10


@pytest.mark.parametrize("arm", ["NF-SGLU", "NF-DYT", "NF-FIXC", "NF-MAG"])
def test_norm_free_graph_has_no_layernorm_ops(arm, tmp_path):
    onnx = pytest.importorskip("onnx")
    m = build_model(build_config(arm, 10, 2, 1e-3)).eval()
    for blk in m.modules():                 # MAG folds its zero-mean constraint for export
        if hasattr(blk, "to_deploy"):
            blk.to_deploy()
    p = tmp_path / "m.onnx"
    torch.onnx.export(m, torch.rand(1, 3, 64, 64), str(p), opset_version=17)
    ops = {n.op_type for n in onnx.load(str(p)).graph.node}
    assert not ops & {"ReduceMean", "Pow", "Sqrt"}, ops
