"""Encoder/skip feature KD (distill.enc_feat, S48 / E1): default-off, adapters sized from
the real module outputs, optimised, checkpointed, and the term reaches the encoder."""
import pytest
import torch
from torch import nn


class _Net(nn.Module):
    """Stands in for AdaIR's net: an 'encoder_level1' at full resolution, 6 channels."""

    def __init__(self):
        super().__init__()
        self.encoder_level1 = nn.Conv2d(3, 6, 3, padding=1)

    def forward(self, x):
        self.encoder_level1(x)
        return x


class _FakeTeacher(nn.Module):
    latent_channels, latent_downsamples = 8, 1

    def __init__(self):
        super().__init__()
        self.net = _Net()

    def forward(self, x):
        return self.net(x)


@pytest.fixture
def fake_teacher(monkeypatch, tmp_path):
    monkeypatch.setattr("src.utils.config.teacher_checkpoint", lambda key: tmp_path / f"{key}.ckpt")
    monkeypatch.setattr("src.models.teacher_wrapper.load_teacher",
                        lambda path, device="cpu": _FakeTeacher())


def _trainer(tmp_path, distill, batches=(), steps=1):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    torch.manual_seed(0)
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": steps, "warmup_iters": 1},
           "train": {"accum_steps": 1, "amp": False, "val_every": 10**9, "ckpt_every": 10**9},
           "loss": {"name": "charbonnier"},
           "model": {"width": 4, "enc_blk_nums": [1]},
           "distill": {"teacher_task": "all_in_one", "weight": 1.0, **distill}}
    return Trainer(model, list(batches), cfg, tmp_path, device="cpu")


EF = {"enc_feat": {"weight": 0.5, "pairs": [{"student": "enc0", "teacher": "encoder_level1"}]}}


def test_absent_means_nothing_registered(tmp_path, fake_teacher):
    t = _trainer(tmp_path, {})
    assert t.enc_adapters is None and t.enc_feat_pairs == []
    assert not any("enc_adapters" in str(g) for g in t.optimizer.param_groups)


def test_adapter_sized_from_real_outputs_and_optimised(tmp_path, fake_teacher):
    t = _trainer(tmp_path, EF)
    a = t.enc_adapters["enc0__encoder_level1"]
    assert (a.in_channels, a.out_channels, a.scale_factor) == (4, 6, 1.0)
    opt_params = {id(p) for g in t.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in opt_params for p in t.enc_adapters.parameters())


@pytest.mark.parametrize("bad", [{"student": "enc5", "teacher": "encoder_level1"},
                                 {"student": "enc0", "teacher": "no_such_module"}])
def test_bad_pairs_raise(tmp_path, fake_teacher, bad):
    with pytest.raises(ValueError):
        _trainer(tmp_path, {"enc_feat": {"weight": 0.5, "pairs": [bad]}})


def test_zero_weight_raises(tmp_path, fake_teacher):
    with pytest.raises(ValueError):
        _trainer(tmp_path, {"enc_feat": {"weight": 0.0, "pairs": EF["enc_feat"]["pairs"]}})


def test_term_trains_the_encoder_and_checkpoints(tmp_path, fake_teacher):
    x = torch.rand(2, 3, 16, 16)
    t = _trainer(tmp_path, EF, batches=[(x, x.clone(), None)], steps=1)
    before = t.model.encoders[0][0].conv1.weight.detach().clone()
    t.train()
    assert t._encfeat_last > 0
    assert not torch.equal(before, t.model.encoders[0][0].conv1.weight)
    t.save_checkpoint(tmp_path / "ck.pth")
    ck = torch.load(tmp_path / "ck.pth", weights_only=False)
    assert "enc_adapters" in ck
    t2 = _trainer(tmp_path, EF)
    t2.load_checkpoint(tmp_path / "ck.pth")
    for k, v in t.enc_adapters.state_dict().items():
        assert torch.equal(v, t2.enc_adapters.state_dict()[k])
