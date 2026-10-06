"""S50 task conditioning: identity at init, control-identical initialisation, NPU-legal ops."""
import pytest
import torch

from src.models.student_v3 import StudentV3

GEOM = dict(width=8, enc_blk_nums=[1, 1, 1, 1], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1])


def _pair():
    torch.manual_seed(0)
    base = StudentV3(**GEOM)
    torch.manual_seed(0)
    cond = StudentV3(**GEOM, task_cond=True)
    return base, cond


def test_shared_modules_initialise_exactly_like_the_control():
    base, cond = _pair()
    sb, sc = base.state_dict(), cond.state_dict()
    assert set(sb) < set(sc)
    for k, v in sb.items():
        assert torch.equal(v, sc[k]), k


def test_identity_at_init_and_logits_are_produced():
    base, cond = _pair()
    base.eval(); cond.eval()
    x = torch.rand(2, 3, 48, 40)
    with torch.no_grad():
        yb, yc = base(x), cond(x)
    assert torch.equal(yb, yc)
    assert cond.last_degradation_logits.shape == (2, 3)


def test_condition_blocks_receive_gradient_and_change_the_output_once_trained():
    _, cond = _pair()
    x = torch.rand(2, 3, 32, 32)
    cond(x).mean().backward()
    for i, blk in enumerate(list(cond.enc_cond) + list(cond.dec_cond)):
        assert blk.gamma.grad is not None and blk.gamma.grad.abs().sum() > 0, i
    with torch.no_grad():
        for blk in list(cond.enc_cond) + list(cond.dec_cond):
            blk.gamma.fill_(0.5); blk.beta.fill_(0.1)
            blk.block.beta.fill_(0.1); blk.block.gamma.fill_(0.1)
    cond.eval()
    with torch.no_grad():
        a = cond(x)
        cond.task_encoder.head.bias.zero_()
        cond.task_encoder.embed[0].bias.add_(1.0)       # a different task embedding
        b = cond(x)
    assert not torch.allclose(a, b), "the embedding must actually steer the output"


def test_export_adds_no_op_types_over_the_control(tmp_path):
    """Same op-type set as the deployed S48 graph: nothing new for the NPU to support."""
    onnx = pytest.importorskip("onnx")
    sets = []
    for name, m in zip(("base", "cond"), _pair()):
        m.eval()
        p = tmp_path / f"{name}.onnx"
        torch.onnx.export(m, torch.rand(1, 3, 64, 64), p, opset_version=17, dynamo=False)
        sets.append({n.op_type for n in onnx.load(p).graph.node})
    assert sets[1] - sets[0] == set(), sorted(sets[1] - sets[0])
    assert not sets[1] & {"Softmax", "GlobalMaxPool", "MatMul", "DFT"}


def test_aux_weight_accepted_with_task_cond(tmp_path):
    from src.train.trainer import Trainer
    _, cond = _pair()
    t = Trainer(cond, [], {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 1},
                           "loss": {"name": "charbonnier"},
                           "distill": {"aux_weight": 0.1}}, tmp_path, device="cpu")
    assert t.aux_weight == 0.1
