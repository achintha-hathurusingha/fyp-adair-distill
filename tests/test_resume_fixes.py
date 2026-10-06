"""Pipeline-review fixes (reports/pipeline_review/PIPELINE_REVIEW.md, 2026-10-06): resume
data position, bottleneck-adapter checkpointing, separate adapter clipping and non-finite
check, window-averaged loss terms."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.sampler import BalancedTaskBatchSampler


# --------------------------------------------------------------------------- fakes
class _FakeTeacher(torch.nn.Module):
    """Response = input; latent sized to NAFNet(width=4, enc_blk_nums=[1])'s middle."""

    latent_channels, latent_downsamples = 8, 1

    def forward(self, x):
        return x

    def forward_with_latent(self, x):
        g = torch.Generator().manual_seed(1)
        return x, 1.4 * torch.randn(x.shape[0], 8, x.shape[2] // 2, x.shape[3] // 2,
                                    generator=g)


@pytest.fixture
def fake_teacher(monkeypatch, tmp_path):
    monkeypatch.setattr("src.utils.config.teacher_checkpoint",
                        lambda key: tmp_path / f"{key}.ckpt")
    monkeypatch.setattr("src.models.teacher_wrapper.load_teacher",
                        lambda path, device="cpu": _FakeTeacher())


def _trainer(tmp_path, loader=(), distill=None, steps=1, accum=1, extra_eval=None):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    torch.manual_seed(0)
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    cfg = {"optim": {"lr": 1e-3, "grad_clip": 1.0},
           "schedule": {"total_iters": steps, "warmup_iters": 1},
           "train": {"accum_steps": accum, "amp": False, "val_every": steps,
                     "ckpt_every": 10**9},
           "loss": {"name": "charbonnier"},
           "model": {"width": 4, "enc_blk_nums": [1]},
           "eval": dict(extra_eval or {})}
    if distill is not None:
        cfg["distill"] = {"teacher_task": "all_in_one", "weight": 1.0, **distill}
    return Trainer(model, loader if not isinstance(loader, tuple) else list(loader),
                   cfg, tmp_path, device="cpu")


def _batches(n):
    torch.manual_seed(0)
    return [(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32), 15) for _ in range(n)]


# --------------------------------------------------------------- 1. data position
@pytest.mark.parametrize("bs,ranges", [
    (16, {"a": range(0, 7), "b": range(7, 57), "c": range(57, 60)}),   # tiny task: many reshuffles
    (5, {"a": range(0, 11), "b": range(11, 12), "c": range(12, 40)}),  # uneven batch size
])
@pytest.mark.parametrize("k", [0, 1, 7, 52, 299, 300])
def test_sampler_start_batch_equals_the_continuous_stream(bs, ranges, k):
    full = list(BalancedTaskBatchSampler(ranges, bs, num_batches=300, base_seed=3))
    s = BalancedTaskBatchSampler(ranges, bs, num_batches=300, base_seed=3)
    s.set_start_batch(k)
    assert list(s) == full[k:]
    assert list(s) == full          # one-shot: the next pass is the full stream again


def test_sampler_rejects_an_offset_past_the_end():
    s = BalancedTaskBatchSampler({"a": range(4), "b": range(4, 8)}, 2, num_batches=5)
    with pytest.raises(ValueError):
        s.set_start_batch(6)


class _IndexDataset(Dataset):
    def __len__(self):
        return 60

    def __getitem__(self, i):
        return torch.tensor(i)


def test_resume_points_the_loader_at_the_first_unseen_micro_batch(tmp_path):
    ranges = {"a": range(0, 20), "b": range(20, 40), "c": range(40, 60)}

    def loader():
        return DataLoader(_IndexDataset(), batch_sampler=BalancedTaskBatchSampler(
            ranges, 6, num_batches=100, base_seed=1))

    continuous = [b.tolist() for b in loader()]
    t = _trainer(tmp_path, loader=loader(), accum=2)
    t.state.iteration = 7
    t.save_checkpoint(tmp_path / "last.pth")
    fresh = _trainer(tmp_path, loader=loader(), accum=2)
    fresh.load_checkpoint(tmp_path / "last.pth")
    assert fresh.data_offset == 14                      # 7 optimizer steps x 2 micro-batches
    assert next(iter(fresh.loader)).tolist() == continuous[14]


# ------------------------------------------------------- 2. bottleneck adapter state
def _step_all(trainer):
    """Populate Adam state for every parameter (student + adapters)."""
    for g in trainer.optimizer.param_groups:
        for p in g["params"]:
            p.grad = torch.randn_like(p)
    trainer.optimizer.step()
    trainer.optimizer.zero_grad(set_to_none=True)


def test_bottleneck_adapter_is_saved_and_restored(tmp_path, fake_teacher):
    t = _trainer(tmp_path, distill={"feat_weight": 0.01})
    assert t.adapter is not None
    _step_all(t)
    t.save_checkpoint(tmp_path / "last.pth")
    assert "adapter" in torch.load(tmp_path / "last.pth", weights_only=False)
    fresh = _trainer(tmp_path, distill={"feat_weight": 0.01})
    with torch.no_grad():
        for p in fresh.adapter.parameters():
            p.add_(1.0)                                 # make sure it is overwritten
    fresh.load_checkpoint(tmp_path / "last.pth")
    for a, b in zip(t.adapter.state_dict().values(), fresh.adapter.state_dict().values()):
        assert torch.equal(a, b)


def test_old_checkpoint_without_adapter_resets_only_the_adapter_optimizer_state(
        tmp_path, fake_teacher):
    t = _trainer(tmp_path, distill={"feat_weight": 0.01})
    _step_all(t)
    t.save_checkpoint(tmp_path / "last.pth")
    ck = torch.load(tmp_path / "last.pth", weights_only=False)
    del ck["adapter"]                                   # the pre-2026-10-06 format
    torch.save(ck, tmp_path / "old.pth")
    fresh = _trainer(tmp_path, distill={"feat_weight": 0.01})
    fresh.load_checkpoint(tmp_path / "old.pth")
    assert all(p not in fresh.optimizer.state for p in fresh.adapter.parameters())
    assert all(p in fresh.optimizer.state for p in fresh.model.parameters()
               if p.requires_grad)


# ------------------------------------------------- 3. separate adapter clip / guard
def test_adapters_are_clipped_separately_from_the_student(tmp_path, fake_teacher,
                                                          monkeypatch):
    calls = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        params = list(params)
        calls.append({id(p) for p in params})
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    t = _trainer(tmp_path, loader=_batches(1), distill={"feat_weight": 0.01})
    t.train()
    student = {id(p) for p in t.model.parameters()}
    adapter = {id(p) for p in t.adapter.parameters()}
    assert student in calls and adapter in calls        # two separate clips
    assert "adapter_max_grad_norm" in t.state.history[-1]
    assert t.state.history[-1]["max_grad_norm"] >= 0    # student norm still logged


def test_a_non_finite_adapter_gradient_skips_the_step(tmp_path, fake_teacher):
    t = _trainer(tmp_path, loader=_batches(1), distill={"feat_weight": 0.01})
    for p in t.adapter.parameters():
        p.register_hook(lambda g: g * float("nan"))
    before = [p.detach().clone() for p in t.model.parameters()]
    t.train()
    assert t.state.history[-1]["nonfinite_skips"] == 1
    assert all(torch.equal(a, p) for a, p in zip(before, t.model.parameters()))


# ------------------------------------------------------ 4. window-averaged terms
def test_loss_terms_are_logged_as_window_averages_too(tmp_path, fake_teacher):
    t = _trainer(tmp_path, loader=_batches(3), distill={"feat_weight": 0.01}, steps=3)
    t.train()
    row = t.state.history[-1]
    assert "feat_last" in row and "feat_avg" in row
    assert row["feat_avg"] > 0 and t._win == {}          # reset after logging


