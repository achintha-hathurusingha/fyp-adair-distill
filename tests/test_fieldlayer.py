"""FL-V0 (src/models/fieldlayer.py): identity at init, bounded fields, static NPU-legal graph."""
import pytest
import torch

from src.models.fieldlayer import FieldLayerNet
from src.train.train import build_config, build_model


def small():
    return FieldLayerNet(width=8, enc_blk_nums=[1, 1, 1, 1], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1])


def test_identity_at_init_and_padding():
    m = small().eval()
    for hw in [(64, 64), (50, 77)]:                      # 50x77 exercises the reflect pad + crop
        x = torch.rand(2, 3, *hw)
        assert torch.allclose(m(x), x, atol=1e-5), hw


def test_fields_are_bounded_and_layer_is_high_pass():
    m = small()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.5 * torch.randn_like(p))
    m.eval(); m(torch.rand(1, 3, 64, 64))
    f = m.last_fields
    assert f["a"].min() >= m.a_min - 1e-4 and f["a"].max() <= m.a_max + 1e-4
    assert f["d"].abs().max() <= m.d_max + 1e-5
    # exact projector: the layer's 1/16 block means are ~0 (THEORY.md L2; interior blocks)
    bm = torch.nn.functional.avg_pool2d(f["L"], 16)[:, :, 1:-1, 1:-1]
    assert bm.abs().max() < 0.02 * max(float(f["L"].abs().max()), 1e-6) + 1e-5


def test_arm_builds_through_the_cli_path():
    m = build_model(build_config("FL-V1", 10, 2, 1e-3))
    assert isinstance(m, FieldLayerNet)
    y = m(torch.rand(1, 3, 128, 128))
    assert y.shape == (1, 3, 128, 128) and torch.isfinite(y).all()
    assert hasattr(m, "encoders") and hasattr(m, "middle_blks")   # trainer activation hooks


def test_static_graph_ops(tmp_path):
    onnx = pytest.importorskip("onnx")
    m = small().eval(); p = tmp_path / "fl.onnx"
    torch.onnx.export(m, torch.rand(1, 3, 64, 64), str(p), opset_version=17)
    ops = {n.op_type for n in onnx.load(str(p)).graph.node}
    banned = {"ReduceMean", "Pow", "Sqrt", "Div", "MatMul", "Softmax", "DFT", "Gather", "GatherND",
              "GridSample", "TopK", "NonZero", "If", "Loop", "Where", "Erf", "Exp"}
    assert not ops & banned, ops & banned


def test_arm_b_student_v3_fl_identity_and_hooks():
    m = build_model(build_config("S11-FL", 10, 2, 1e-3)).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), x, atol=1e-5)            # FL head zero-init -> identity
    assert hasattr(m, "encoders") and hasattr(m, "middle_blks")
