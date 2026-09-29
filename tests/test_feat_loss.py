"""Feature-KD distance: `distill.feat_loss` selects L1 (every arm through S47) or
Charbonnier for mean d(A(h_S), z_T). The L1 default must stay byte-identical."""
import math

import pytest
import torch
from torch import nn

from src.losses.reconstruction import CharbonnierLoss


class _FakeTeacher(nn.Module):
    """Returns the input as the response and a fixed latent at 1/2 resolution,
    sized to NAFNet(width=4, enc_blk_nums=[1])'s middle_blks (8ch @ 1/2)."""

    latent_channels, latent_downsamples = 8, 1

    def forward(self, x):
        return x

    def forward_with_latent(self, x):
        g = torch.Generator().manual_seed(1)
        z = 1.4 * torch.randn(x.shape[0], 8, x.shape[2] // 2, x.shape[3] // 2, generator=g)
        return x, z


@pytest.fixture
def fake_teacher(monkeypatch, tmp_path):
    monkeypatch.setattr("src.utils.config.teacher_checkpoint",
                        lambda key: tmp_path / f"{key}.ckpt")
    monkeypatch.setattr("src.models.teacher_wrapper.load_teacher",
                        lambda path, device="cpu": _FakeTeacher())


def _trainer(tmp_path, distill, batches=(), steps=1):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    torch.manual_seed(0)
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": steps, "warmup_iters": 1},
           "train": {"accum_steps": 1, "amp": False, "val_every": 2, "ckpt_every": 10**9},
           "loss": {"name": "charbonnier"},
           "model": {"width": 4, "enc_blk_nums": [1]},
           "distill": {"teacher_task": "all_in_one", "weight": 1.0, **distill}}
    return Trainer(model, list(batches), cfg, tmp_path, device="cpu")


def test_default_is_l1_and_bit_identical_to_the_old_expression(tmp_path, fake_teacher):
    t = _trainer(tmp_path, {"feat_weight": 0.01})
    assert t.feat_loss == "l1"
    a, z = torch.randn(2, 8, 4, 4), torch.randn(2, 8, 4, 4)
    assert torch.equal(t._feat_distance(a, z), torch.abs(a - z))


@pytest.mark.parametrize("eps", [1e-3, 1.0])
def test_charbonnier_matches_the_reconstruction_criterion(tmp_path, fake_teacher, eps):
    t = _trainer(tmp_path, {"feat_weight": 0.01, "feat_loss": "charbonnier", "feat_eps": eps})
    a, z = 3 * torch.randn(2, 8, 4, 4), 3 * torch.randn(2, 8, 4, 4)
    d = t._feat_distance(a, z)
    assert torch.equal(d.mean(), CharbonnierLoss(eps=eps)(a, z))
    l1 = torch.abs(a - z)
    assert bool((d >= l1).all()) and bool((d <= l1 + eps + 1e-6).all())


def test_charbonnier_default_eps_is_the_pixel_criterions(tmp_path, fake_teacher):
    t = _trainer(tmp_path, {"feat_weight": 0.01, "feat_loss": "charbonnier"})
    assert t.feat_eps == 1e-3


def _batches(steps):
    torch.manual_seed(0)
    return [(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32), 15) for _ in range(steps)]


def test_training_loop_uses_the_configured_distance(tmp_path, fake_teacher):
    """One identical step under each distance. With eps far above the residuals,
    Charbonnier ~ eps + d^2 / (2 eps), so the logged term must be ~eps, not ~mean|d|."""
    logged = {}
    for name, distill in [("l1", {}),
                          ("charb", {"feat_loss": "charbonnier", "feat_eps": 100.0})]:
        (tmp_path / name).mkdir()
        state = _trainer(tmp_path / name, {"feat_weight": 0.01, **distill},
                         batches=_batches(2), steps=2).train()
        rows = [r["feat_last"] for r in state.history if "feat_last" in r]
        assert rows and all(math.isfinite(v) for v in rows)
        logged[name] = rows[0]
    assert 0.5 < logged["l1"] < 5.0
    assert 100.0 < logged["charb"] < 100.1


@pytest.mark.parametrize("distill,match", [
    ({"feat_weight": 0.01, "feat_loss": "huber"}, "must be 'l1' or 'charbonnier'"),
    ({"feat_weight": 0.01, "feat_loss": "charbonnier", "feat_eps": 0.0}, "must be > 0"),
    ({"feat_weight": 0.01, "feat_eps": 0.5}, "only applies to feat_loss: charbonnier"),
    ({"feat_loss": "charbonnier"}, "feat_weight is 0"),
])
def test_bad_feature_distance_config_is_rejected(tmp_path, fake_teacher, distill, match):
    with pytest.raises(ValueError, match=match):
        _trainer(tmp_path, distill)
