"""FOLD-Net (src/models/fold.py, reports/field_layer/v3/ARCH_DESIGN.md): identity at init, the band-limited gain
gradient leaves the forward value unchanged, the per-path targets recompose the teacher, the arms build through the
CLI path, and loss.fold_path_weight is default-off and validated in the trainer."""
import pytest
import torch
from torch import nn

from src.models.fold import FOLDNet, fl_targets, per_path_losses
from src.train.train import build_config, build_model


def small(block="naf", **kw):
    return FOLDNet(width=4, enc_blk_nums=(1, 1, 1, 1), middle_blk_num=1, dec_blk_nums=(1, 1, 1, 1),
                   field_width=8, field_blocks=1, block=block, **kw)


@pytest.mark.parametrize("block", ["naf", "haar", "bg"])
def test_identity_at_init_and_odd_sizes(block):
    m = small(block, **({"alternate_shift": True} if block == "haar" else {})).eval()
    for hw in [(32, 32), (37, 50)]:
        x = torch.rand(2, 3, *hw)
        with torch.no_grad():
            assert torch.allclose(m(x), x, atol=1e-5), (block, hw)


def test_blg_changes_gradient_not_value():
    torch.manual_seed(0)
    m = small()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = torch.rand(1, 3, 32, 32)
    m.train(); y_train = m(x)
    m.eval()
    with torch.no_grad():
        y_eval = m(x)
    assert torch.allclose(y_train.detach(), y_eval, atol=1e-5)


def test_targets_recompose_the_teacher():
    torch.manual_seed(0)
    I = torch.rand(2, 3, 64, 64)
    JT = (0.7 * I + 0.2 + 0.02 * torch.randn_like(I)).clamp(0, 1)
    t = fl_targets(I, JT)
    rec = t["mu"] + t["d"] + t["a"] * (I - t["L"] - t["mu"])
    assert float(((rec - JT) ** 2).mean()) < 1e-4
    assert t["a"].min() >= 0.25 - 1e-6 and t["a"].max() <= 8.0 + 1e-6
    paths = {"a": t["a"], "d": t["d"], "L": t["L"], "mu": t["mu"], "x": I}
    lf, ll = per_path_losses(paths, JT, t)                      # student == target -> both terms ~ eps
    assert float(lf) < 0.02 and float(ll) < 0.02


@pytest.mark.parametrize("arm,block", [("FOLD-NAF", "naf"), ("FOLD-HSB", "haar")])
def test_arms_build_through_the_cli_path(arm, block):
    m = build_model(build_config(arm, 10, 2, 1e-3)).eval()
    assert isinstance(m, FOLDNet)
    n = sum(p.numel() for p in m.parameters())
    assert n < 16.7e6                                            # within S11-W24-KD's 16.63M (+ rounding)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), x, atol=1e-5)
    assert hasattr(m, "encoders") and hasattr(m, "middle_blks")   # trainer activation + feature-KD hooks


# ------------------------------------------------------------------------------------------ trainer integration
class _AffineTeacher(nn.Module):
    latent_channels, latent_downsamples = 8, 1

    def __init__(self):
        super().__init__()
        self.net = nn.Identity()

    def forward(self, x):
        return 0.8 * x + 0.1                                     # a global haze-like affine target


@pytest.fixture
def fake_teacher(monkeypatch, tmp_path):
    monkeypatch.setattr("src.utils.config.teacher_checkpoint", lambda key: tmp_path / f"{key}.ckpt")
    monkeypatch.setattr("src.models.teacher_wrapper.load_teacher",
                        lambda path, device="cpu": _AffineTeacher())


def _trainer(tmp_path, loss, model=None, steps=1, batches=(), weight=1.0):
    from src.train.trainer import Trainer
    torch.manual_seed(0)
    model = model or small()
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": steps, "warmup_iters": 1},
           "train": {"accum_steps": 1, "amp": False, "val_every": 10**9, "ckpt_every": 10**9},
           "loss": {"name": "charbonnier", **loss}, "model": {"width": 4},
           "distill": {"teacher_task": "all_in_one", "weight": weight}}
    return Trainer(model, list(batches), cfg, tmp_path, device="cpu")


def test_absent_is_off(tmp_path, fake_teacher):
    t = _trainer(tmp_path, {})
    assert t.fold_path_weight == 0.0


def test_term_runs_and_is_logged(tmp_path, fake_teacher):
    x = torch.rand(2, 3, 32, 32)
    t = _trainer(tmp_path, {"fold_path_weight": 0.5, "fold_path_anneal": 100}, batches=[(x, x.clone(), None)])
    t.train()
    assert t._foldpath_last > 0 and torch.isfinite(torch.tensor(t._foldpath_last))


@pytest.mark.parametrize("loss,model,weight", [
    ({"fold_path_weight": -1.0}, None, 1.0),
    ({"fold_path_weight": 0.5, "fold_path_anneal": 0}, None, 1.0),
    ({"fold_path_weight": 0.5}, "nafnet", 1.0),                 # not a FOLD-Net
    ({"fold_path_weight": 0.5}, None, 0.0),                     # no teacher to build targets from
])
def test_bad_configs_raise(tmp_path, fake_teacher, loss, model, weight):
    if model == "nafnet":
        from src.models.nafnet import NAFNet
        model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    with pytest.raises(ValueError):
        _trainer(tmp_path, loss, model=model, weight=weight)
