"""Audit integrity tests: capture neutrality, gradient semantics and evidence gates."""
import numpy as np
import pytest
import torch

from scripts.adair_audit.hub import placement
from scripts.adair_audit.trace import Capture, load_tensor
from src.models.adair_freq_fix import _soft_mask, _hard_mask_upstream, apply_freq_fix
from src.models.teacher_wrapper import _load_adair_class


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    return _load_adair_class()(dim=16, num_blocks=[1, 1, 1, 1],
                              heads=[1, 1, 1, 1], num_refinement_blocks=1).eval()


@pytest.mark.parametrize("soft", [False, True])
def test_capture_is_neutral_and_cleans_up(model, tmp_path, soft):
    if soft:
        apply_freq_fix(model)
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        expected = model(x)
        with Capture(model, tmp_path) as cap:
            actual = model(x)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(expected, model(x), rtol=0, atol=0)
    assert all(not m._forward_hooks for m in model.modules())
    assert len(cap.frequency) == 3
    assert (tmp_path / "index.json").exists()
    assert any(r["name"] == "fre1.fft_low" for r in cap.records)
    for row in cap.records:
        for key, filename in row.get("files", {}).items():
            assert (tmp_path / filename).exists()
            assert list(load_tensor(tmp_path / filename).shape) == row["outputs"][key]["shape"]
    root = next(row for row in cap.records if row["name"] == "model")
    np.testing.assert_array_equal(load_tensor(tmp_path / root["files"]["output"]), actual.numpy())


def test_cleanup_after_exception(model, tmp_path):
    before = model.fre1.fft.__func__
    with pytest.raises(RuntimeError):
        with Capture(model, tmp_path):
            raise RuntimeError("interrupted")
    assert model.fre1.fft.__func__ is before
    assert all(not m._forward_hooks for m in model.modules())


def test_mask_boundary_and_gradient():
    a = torch.tensor([[[[.5]]]], requires_grad=True)
    assert _hard_mask_upstream((255, 255), a, a).sum() == 0
    assert _hard_mask_upstream((256, 256), a, a).sum() == 4
    soft = _soft_mask((64, 64), a, a, .05, a.device, a.dtype)
    soft.mean().backward()
    assert a.grad is not None and a.grad.abs().item() > 0


@pytest.mark.parametrize("details,verified", [([], False), ([{}], False),
    ([{"compute_unit": "DSP"}], False), ([{"compute_unit": "NPU"}], True),
    ([{"compute_unit": "NPU"}, {"compute_unit": "CPU"}], False)])
def test_placement_requires_positive_evidence(details, verified):
    assert placement({"execution_detail": details})["placement_verified"] is verified


# --- PAFB-V2: oriented high-frequency corrections -------------------------------

def test_oriented_kernels_are_zero_mean():
    """Every correction kernel must sum to zero, or DC gain stops being 1."""
    from src.models.pafb_v2 import oriented_kernels
    k = oriented_kernels()
    assert k.shape[0] == 5
    assert float(k.sum(dim=(-2, -1)).abs().max()) == 0.0


def test_oriented_bank_is_orientation_selective():
    """Vertical structure must excite the d/dx branch, not d/dy, and vice versa."""
    from src.models.pafb_v2 import OrientedHighPass
    bank = OrientedHighPass(1)
    vertical = torch.zeros(1, 1, 32, 32)
    vertical[..., ::4] = 1.0
    energy = [float(o.abs().mean()) for o in bank(vertical)]
    assert energy[0] > 10 * energy[1]
    energy_t = [float(o.abs().mean()) for o in bank(vertical.transpose(-1, -2))]
    assert energy_t[1] > 10 * energy_t[0]


def test_oriented_bank_ignores_dc_in_the_interior():
    """A constant input may only excite the 1px border ring under zero padding."""
    from src.models.pafb_v2 import OrientedHighPass
    out = OrientedHighPass(4)(torch.full((1, 4, 24, 24), 3.7))
    assert max(float(o[..., 1:-1, 1:-1].abs().max()) for o in out) < 1e-6
    exact = OrientedHighPass(4, padding_mode="replicate")(torch.full((1, 4, 24, 24), 3.7))
    assert max(float(o.abs().max()) for o in exact) < 1e-5


def test_v2_is_identical_to_v1_at_init_and_reconstructs_exactly():
    from src.models.pafb import PAFB
    from src.models.pafb_v2 import upgrade_mining_to_v2
    import copy
    torch.manual_seed(0)
    v1 = PAFB(32, mode="scalar", feat_size=32, para1_init=1e-3).eval()
    v2 = copy.deepcopy(v1)
    upgrade_mining_to_v2(v2.block.mining, 32)
    v2.eval()
    x = torch.randn(1, 32, 32, 32)
    with torch.no_grad():
        assert float((v1(x) - v2(x)).abs().max()) == 0.0
        mining = v2.block.mining
        mining.oriented_gain.fill_(0.5)
        low, high, weights = mining(x)
        feat = mining.proj(x)
    assert float((feat - (low + high)).abs().max()) < 1e-5     # exact reconstruction
    assert float((weights.sum(1) - 1).abs().max()) < 1e-6      # low weights sum to 1


def test_v2_zero_gain_is_rejected_because_it_is_unlearnable():
    """gain_init=0 zeroes the gradient to the correction head; refuse it loudly."""
    from src.models.pafb import PAFB
    from src.models.pafb_v2 import upgrade_mining_to_v2
    block = PAFB(16, mode="scalar", feat_size=32, para1_init=1e-3)
    with pytest.raises(ValueError, match="unreachable"):
        upgrade_mining_to_v2(block.block.mining, 16, gain_init=0.0)


def test_v2_corrections_receive_gradient():
    from src.models.pafb import PAFB
    from src.models.pafb_v2 import upgrade_mining_to_v2
    torch.manual_seed(0)
    block = PAFB(32, mode="scalar", feat_size=32, para1_init=1e-3)
    upgrade_mining_to_v2(block.block.mining, 32, gain_init=0.1)
    block(torch.randn(1, 32, 32, 32)).square().mean().backward()
    head = block.block.mining.rate[-1]
    assert float(head.weight.grad[-5:].abs().sum()) > 0.0
