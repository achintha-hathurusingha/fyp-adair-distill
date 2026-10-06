"""S51 global decoder SCA against its S48 control."""

import pytest
import torch

from src.models.student_v3 import build_student_v3
from src.train.train import ARMS


def _pair():
    torch.manual_seed(0)
    base = build_student_v3(ARMS["S48-ENCKD"]["norm"])
    torch.manual_seed(0)
    gsca = build_student_v3(ARMS["S51-GSCA"]["norm"])
    return base, gsca


def test_identity_and_shared_initialisation():
    base, gsca = _pair()
    base.eval(); gsca.eval()
    sb, sg = base.state_dict(), gsca.state_dict()
    assert set(sb) < set(sg)
    for key, value in sb.items():
        assert torch.equal(value, sg[key]), key
    with torch.no_grad():
        for shape in ((1, 3, 64, 64), (1, 3, 128, 96)):
            x = torch.rand(shape)
            assert torch.equal(base(x), gsca(x)), shape


def test_parameter_delta_and_decoder_channels():
    base, gsca = _pair()
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(gsca) - count(base) == 138600
    assert [head.out_channels for head in gsca.global_dec_sca.heads] == [192, 96, 48, 24]
    assert all(head.in_channels == 384 for head in gsca.global_dec_sca.heads)


def test_heads_learn_at_init_and_middle_receives_gradient_through_descriptor():
    _, gsca = _pair()
    gsca.eval()
    x = torch.rand(1, 3, 32, 32)
    original = gsca(x).detach()
    gsca(x).square().mean().backward()
    assert all(head.weight.grad is not None and head.weight.grad.abs().sum() > 0
               for head in gsca.global_dec_sca.heads)

    gsca.zero_grad(set_to_none=True)
    with torch.no_grad():
        for head in gsca.global_dec_sca.heads:
            head.weight.normal_(0, 0.01)
    changed = gsca(x)
    assert not torch.equal(original, changed)
    changed.square().mean().backward()
    assert all(head.weight.grad is not None and head.weight.grad.abs().sum() > 0
               for head in gsca.global_dec_sca.heads)

    # Detach the decoder feature so this backward path can reach the middle
    # only through the pooled descriptor and a nonzero head.
    gsca.zero_grad(set_to_none=True)
    middle = torch.rand(1, 384, 2, 2, requires_grad=True)
    dec = torch.rand(1, 192, 4, 4)
    gsca.global_dec_sca(dec, gsca.global_dec_sca.descriptor(middle), 0).square().mean().backward()
    assert middle.grad is not None and middle.grad.abs().sum() > 0

    # The same path must reach actual middle_blks parameters.
    gsca.zero_grad(set_to_none=True)
    captured = []
    hook = gsca.middle_blks.register_forward_hook(lambda _m, _inp, out: captured.append(out))
    try:
        gsca(x)
    finally:
        hook.remove()
    v = gsca.global_dec_sca.descriptor(captured[0])
    gsca.global_dec_sca(dec, v, 0).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in gsca.middle_blks.parameters())


def test_onnx_op_types_match_control(tmp_path):
    onnx = pytest.importorskip("onnx")
    sets = []
    for name, model in zip(("s48", "s51"), _pair()):
        model.eval()
        path = tmp_path / f"{name}.onnx"
        torch.onnx.export(model, torch.rand(1, 3, 64, 64), path,
                          opset_version=17, dynamo=False)
        sets.append({node.op_type for node in onnx.load(path).graph.node})
    assert sets[0] == sets[1], (sorted(sets[1] - sets[0]), sorted(sets[0] - sets[1]))
