"""Per-task teacher routing (S41): dehaze samples take their RESPONSE target from a
specialist; the primary keeps unrouted tasks and the feature target."""
from pathlib import Path

import pytest
import torch
from torch import nn


class _Const(nn.Module):
    """A fake teacher returning a constant image, and counting the samples it saw."""

    def __init__(self, value):
        super().__init__()
        self.value, self.seen = value, []

    def forward(self, x):
        self.seen.append(x.shape[0])
        return torch.full_like(x, self.value)


def _bare_trainer(tmp_path):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    return Trainer(model, [], {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 1},
                               "loss": {"name": "charbonnier"}}, tmp_path, device="cpu")


def test_routed_rows_come_from_the_specialist_and_only_those(tmp_path):
    t = _bare_trainer(tmp_path)
    spec = _Const(1.0)
    t.task_teachers = {2: spec}                                   # dehaze = task id 2
    tids = torch.tensor([0] * 5 + [1] * 5 + [2] * 6)
    degraded = torch.rand(16, 3, 8, 8)
    soft = torch.zeros(16, 3, 8, 8)                               # the primary's target
    out = t._route_teacher_targets(soft, degraded, {"task": tids})
    assert torch.equal(out[tids == 2], torch.ones(6, 3, 8, 8))
    assert torch.equal(out[tids != 2], torch.zeros(10, 3, 8, 8))
    assert spec.seen == [6], "the specialist must run on exactly the dehaze samples"
    assert torch.equal(soft, torch.zeros(16, 3, 8, 8)), "primary target must not be mutated"
    assert t._route_gap_last == {2: pytest.approx(1.0)}


def test_a_batch_without_the_routed_task_is_left_alone(tmp_path):
    t = _bare_trainer(tmp_path)
    spec = _Const(1.0)
    t.task_teachers = {2: spec}
    soft = torch.zeros(4, 3, 8, 8)
    out = t._route_teacher_targets(soft, torch.rand(4, 3, 8, 8), {"task": torch.tensor([0, 0, 1, 1])})
    assert torch.equal(out, soft) and spec.seen == []


def test_routing_requires_task_provenance(tmp_path):
    t = _bare_trainer(tmp_path)
    t.task_teachers = {2: _Const(1.0)}
    with pytest.raises(RuntimeError, match="provenance"):
        t._route_teacher_targets(torch.zeros(2, 3, 8, 8), torch.rand(2, 3, 8, 8), 15)


def test_no_routing_configured_means_no_teachers(tmp_path):
    t = _bare_trainer(tmp_path)
    assert t.task_teachers == {}


# --- construction-time rejections ------------------------------------------------

@pytest.fixture
def fake_teachers(monkeypatch, tmp_path):
    """Resolve teacher keys to fake paths and load fake teachers, no checkpoints."""
    paths = {k: tmp_path / f"{k}.ckpt" for k in ("all_in_one", "dehaze", "derain")}
    monkeypatch.setattr("src.utils.config.teacher_checkpoint", lambda key: paths[key])
    monkeypatch.setattr("src.models.teacher_wrapper.load_teacher",
                        lambda path, device="cpu": _Const(0.0))
    return paths


def _routed(tmp_path, distill, data=None):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 1},
           "loss": {"name": "charbonnier"},
           "data": {"mixed_task": True} if data is None else data,
           "distill": {"teacher_task": "all_in_one", "weight": 1.0, **distill}}
    return Trainer(model, [], cfg, tmp_path, device="cpu")


def test_valid_routing_loads_one_extra_teacher(tmp_path, fake_teachers):
    t = _routed(tmp_path, {"teacher_by_task": {"dehaze": "dehaze"}})
    assert set(t.task_teachers) == {2}


@pytest.mark.parametrize("distill,data,match", [
    ({"teacher_by_task": {"fog": "dehaze"}}, None, "unknown task"),
    ({"teacher_by_task": {"dehaze": "all_in_one"}}, None, "resolves to the primary"),
    ({"teacher_by_task": {"dehaze": "dehaze"}, "kd_tasks": ["denoise"]}, None, "kd_tasks excludes"),
    ({"teacher_by_task": {"dehaze": "dehaze"}}, {"mixed_task": False}, "mixed_task"),
    ({"teacher_by_task": {"dehaze": "dehaze"}, "teacher_kind": "student"}, None, "AdaIR"),
])
def test_bad_routing_is_rejected(tmp_path, fake_teachers, distill, data, match, monkeypatch):
    if distill.get("teacher_kind") == "student":
        monkeypatch.setattr("src.models.student_teacher.load_student_teacher",
                            lambda path, device="cpu": _Const(0.0))
    with pytest.raises(ValueError, match=match):
        _routed(tmp_path, distill, data)


def test_routing_rejects_the_cached_teacher(tmp_path, fake_teachers):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": 1}, "loss": {"name": "charbonnier"},
           "data": {"mixed_task": True},
           "distill": {"use_cached_teacher": True, "weight": 1.0,
                       "teacher_by_task": {"dehaze": "dehaze"}}}
    with pytest.raises(ValueError, match="cached"):
        Trainer(NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1]),
                [], cfg, tmp_path, device="cpu")
