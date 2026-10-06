"""CPU checks for FOLD-Net (reports/field_layer/v3/arch.py). Run: pytest -q reports/field_layer/v3/test_arch.py"""
import os, sys
REPO = "/home/minura/fyp-adair-distill"; sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/reports/field_layer/v3")
import pytest, torch
from arch import FOLDNet, param_breakdown
torch.set_num_threads(4)
S11_PARAMS = 16_632_387


def _rand(m, s=0.05):
    torch.manual_seed(1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.abs().sum() == 0 or n.endswith(("beta", "gamma")):
                p.copy_(s * torch.randn_like(p))
    return m


@pytest.mark.parametrize("block", ["haar", "naf", "bg"])
@pytest.mark.parametrize("bank", [1, 2])
def test_identity_at_init(block, bank):
    m = FOLDNet(block=block, bank=bank, width=8, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1),
                dec_blk_nums=(1, 1, 1, 1), field_width=16, field_blocks=1).eval()
    x = torch.rand(2, 3, 64, 80)
    with torch.no_grad():
        assert (m(x) - x).abs().max() < 1e-5


@pytest.mark.parametrize("hw", [(37, 53), (64, 64), (100, 132), (17, 16)])
def test_shapes_odd_sizes(hw):
    m = _rand(FOLDNet(block="haar", width=8, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1), dec_blk_nums=(1, 1, 1, 1),
                      field_width=16, field_blocks=1)).eval()
    x = torch.rand(1, 3, *hw)
    with torch.no_grad():
        y = m(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_bounds():
    m = _rand(FOLDNet(block="haar", width=8, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1), dec_blk_nums=(1, 1, 1, 1),
                      field_width=16, field_blocks=1), s=2.0).eval()   # large weights push every head to its bound
    with torch.no_grad():
        m(torch.rand(1, 3, 96, 96))
    f = m.last_fields
    assert f["a"].min() >= m.a_min - 1e-5 and f["a"].max() <= m.a_max + 1e-4
    assert f["d"].abs().max() <= m.d_max + 1e-5
    # L_hat is the high-pass projection of a Clip(-l_max, l_max) map; its block means are ~0 (exact projector, 0.19 % taps)
    blk = torch.nn.functional.avg_pool2d(f["L"], 16)
    assert blk.abs().max() <= 0.02 * m.l_max + 1e-4


def test_pivot_compose_matches_reference():
    """packed compose == mu + d + a * (I - L_hp - mu) with the separately upsampled terms"""
    m = _rand(FOLDNet(block="haar", width=8, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1), dec_blk_nums=(1, 1, 1, 1),
                      field_width=16, field_blocks=1)).eval()
    x = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        y = m(x)
    p = m.paths
    ref = p["mu"] + p["d"] + p["a"] * (p["x"] - p["L"] - p["mu"])
    assert (ref - y).abs().max() < 1e-5


def test_band_limited_gain_gradient_forward_identical():
    m = _rand(FOLDNet(block="haar", width=8, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1), dec_blk_nums=(1, 1, 1, 1),
                      field_width=16, field_blocks=1))
    x = torch.rand(1, 3, 64, 64)
    m.eval()
    with torch.no_grad():
        y_eval = m(x)
    m.train()
    for mod in m.modules():          # no dropout/BN in the model; train() only switches the BLG path on
        pass
    y_train = m(x)
    assert (y_train - y_eval).abs().max() < 1e-5
    y_train.square().mean().backward()
    assert m.f_z.weight.grad is not None and torch.isfinite(m.f_z.weight.grad).all()


def test_params_within_s11_budget():
    for block in ("haar", "naf"):
        pb = param_breakdown(FOLDNet(block=block))
        assert pb["total"] <= S11_PARAMS, (block, pb)


def test_static_onnx_no_forbidden_ops_in_macro(tmp_path):
    import collections, onnx
    m = _rand(FOLDNet(block="haar", width=8, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1), dec_blk_nums=(1, 1, 1, 1),
                      field_width=16, field_blocks=1)).eval()
    p = tmp_path / "m.onnx"
    torch.onnx.export(m, torch.rand(1, 3, 96, 128), str(p), opset_version=17)
    g = onnx.load(str(p)).graph
    blocks = ("/encoders", "/middle_blks", "/decoders", "/f_blocks")   # Agent A's block internals checked by Agent A
    ops = collections.Counter(n.op_type for n in g.node if not n.name.startswith(blocks))
    bad = {"MatMul", "Softmax", "Gather", "If", "Loop", "Where", "DFT", "Div", "Sqrt", "Pow", "GridSample",
           "TopK", "ArgMax", "ReduceMin", "Neg", "Shape", "ConstantOfShape", "Expand", "NonZero"}
    assert not (set(ops) & bad), ops
