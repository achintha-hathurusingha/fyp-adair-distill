"""Objective / KD continuation study (S43-S46): MSE on the GT term only,
init-from-weights with a fresh schedule, and a KD weight schedule."""
import pytest
import torch

from src.losses.reconstruction import CharbonnierLoss, MSELoss, build_loss


def test_mse_is_mean_squared_error():
    a, b = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    assert float(build_loss({"name": "mse"})(a, b)) == pytest.approx(float(((a - b) ** 2).mean()))


def test_unknown_loss_is_rejected():
    with pytest.raises(ValueError, match="Supported"):
        build_loss({"name": "huber"})


def _trainer(tmp_path, loss_cfg):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    return Trainer(model, [], {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 1},
                               "loss": {"name": "charbonnier", **loss_cfg}},
                   tmp_path, device="cpu")


def test_gt_criterion_is_the_shared_object_when_unset(tmp_path):
    """Absent gt_name must be byte-identical: literally the same criterion."""
    t = _trainer(tmp_path, {})
    assert t.gt_criterion is t.criterion


def test_gt_name_changes_only_the_gt_term(tmp_path):
    """S44's one variable: GT term MSE, KD/low-pass criterion still Charbonnier."""
    t = _trainer(tmp_path, {"gt_name": "mse"})
    assert isinstance(t.gt_criterion, MSELoss)
    assert isinstance(t.criterion, CharbonnierLoss)


def test_gt_loss_uses_the_gt_criterion(tmp_path):
    t = _trainer(tmp_path, {"gt_name": "mse"})
    pred, clean = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    assert float(t._gt_loss(pred, clean, None)) == pytest.approx(float(((pred - clean) ** 2).mean()))


# --- init_from: trained weights, fresh optimizer and schedule ----------------

def _tiny():
    from src.models.nafnet import NAFNet
    return NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])


def _ckpt(tmp_path, *, with_ema=True):
    """A checkpoint whose 'model' and 'ema' weight sets are deliberately different."""
    torch.manual_seed(7)
    m = _tiny()
    ema = {k: v.detach().clone().float() + 0.5 for k, v in m.state_dict().items()
           if v.is_floating_point()}
    ck = {"model": m.state_dict(), "iteration": 90000}
    if with_ema:
        ck["ema"] = ema
    path = tmp_path / "trained.pth"
    torch.save(ck, path)
    return path, m.state_dict(), ema


def _cont(tmp_path, path, which="ema", model=None):
    from src.train.trainer import Trainer
    torch.manual_seed(0)
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 5, "warmup_iters": 1},
           "train": {"init_from": str(path), "init_weights": which, "amp": False},
           "loss": {"name": "charbonnier"}}
    return Trainer(model or _tiny(), [], cfg, tmp_path, device="cpu")


def test_init_from_loads_the_chosen_weight_set_exactly(tmp_path):
    path, raw, ema = _ckpt(tmp_path)
    t = _cont(tmp_path, path, "ema")
    for k, v in t.model.state_dict().items():
        if v.is_floating_point():
            assert torch.equal(v, ema[k]), k
    t2 = _cont(tmp_path, path, "model")
    for k, v in t2.model.state_dict().items():
        if v.is_floating_point():
            assert torch.equal(v, raw[k].float()), k


def test_init_from_restarts_ema_from_the_loaded_model(tmp_path):
    path, _, ema = _ckpt(tmp_path)
    t = _cont(tmp_path, path, "ema")
    for k, v in t.ema.shadow.items():
        assert torch.equal(v, ema[k]), k


def test_init_from_starts_a_fresh_schedule_and_optimizer(tmp_path):
    """Iteration 0 (so the continuation's own warmup+cosine runs), no momentum.
    This is exactly what separates it from --resume."""
    path, _, _ = _ckpt(tmp_path)
    t = _cont(tmp_path, path, "ema")
    assert t.state.iteration == 0
    assert len(t.optimizer.state) == 0


def test_init_from_rejects_a_mismatched_checkpoint(tmp_path):
    from src.models.nafnet import NAFNet
    path, _, _ = _ckpt(tmp_path)
    wider = NAFNet(width=8, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    with pytest.raises((RuntimeError, ValueError)):
        _cont(tmp_path, path, "ema", model=wider)


def test_init_from_refuses_a_missing_weight_set(tmp_path):
    path, _, _ = _ckpt(tmp_path, with_ema=False)
    with pytest.raises(KeyError, match="ema"):
        _cont(tmp_path, path, "ema")


# --- KD weight schedule --------------------------------------------------------

def test_linear_schedule_ramps_to_target(tmp_path):
    t = _trainer(tmp_path, {})
    t.total_iters, t.kd_schedule = 100, ("linear", 0.0)
    assert t._kd_scale(0) == pytest.approx(1.0)
    assert t._kd_scale(50) == pytest.approx(0.5)
    assert t._kd_scale(100) == pytest.approx(0.0)
    assert t._kd_scale(250) == pytest.approx(0.0)       # clamped past the end
    t.kd_schedule = ("linear", 0.25)
    assert t._kd_scale(100) == pytest.approx(0.25)


def test_no_schedule_is_constant(tmp_path):
    t = _trainer(tmp_path, {})
    assert t.kd_schedule is None and t._kd_scale(12345) == 1.0


@pytest.mark.parametrize("ws", [{"kind": "cosine"}, {"kind": "linear", "to": 1.5}])
def test_bad_schedule_is_rejected(tmp_path, ws):
    from src.train.trainer import Trainer
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 1},
           "loss": {"name": "charbonnier"}, "distill": {"weight_schedule": ws}}
    with pytest.raises(ValueError):
        Trainer(_tiny(), [], cfg, tmp_path, device="cpu")


def test_init_from_missing_checkpoint_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="init_from"):
        _cont(tmp_path, "weights_stable/students/does_not_exist.pth", "ema")
