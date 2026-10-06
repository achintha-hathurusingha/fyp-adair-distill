"""Validation subset lists (eval.val_lists) and the Rain100L no-leak metric
(reports/pipeline_review/PIPELINE_REVIEW.md, fixes 6-7, 2026-10-06)."""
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


# -------------------------------------------- 5. validation lists and no-leak metric
def test_name_list_matching(tmp_path):
    from src.train.trainer import _in_name_list, read_name_list
    f = tmp_path / "l.txt"
    f.write_text("# header\n0001\nrain-003 123.jpg  # comment\n\n", encoding="utf-8")
    names = read_name_list(f)
    assert names == {"0001", "rain-003"}
    assert _in_name_list("0001_0.8_0.2", names) and _in_name_list("rain-003", names)
    assert not _in_name_list("0002_0.8_0.2", names)


def test_validation_subset_and_rain100l_noleak(tmp_path, monkeypatch):
    lst = tmp_path / "clear.txt"
    lst.write_text("0001\n0003\n", encoding="utf-8")
    t = _trainer(tmp_path, extra_eval={"val_lists": {"dehaze": str(lst)}})
    t.val_tasks = {"derain": tmp_path / "rain100L", "dehaze": tmp_path / "sots_clean"}
    t._rain_overlap = {"rain-001", "rain-002"}
    rows = {
        "derain": [{"name": f"rain-00{i}", "psnr": p, "ssim": 0.9}
                   for i, p in ((1, 30.0), (2, 32.0), (3, 40.0))],
        "dehaze": [{"name": n, "psnr": p, "ssim": 0.8}
                   for n, p in (("0001_0.8_0.2", 20.0), ("0002_0.9_0.1", 30.0),
                                ("0003_1_0.2", 26.0))],
    }

    def fake_eval(model, it, name, **k):
        r = rows[name]
        return SimpleNamespace(psnr=sum(x["psnr"] for x in r) / len(r),
                               ssim=sum(x["ssim"] for x in r) / len(r),
                               per_image=r if k.get("keep_per_image") else [])

    monkeypatch.setattr("src.train.trainer.build_dataset", lambda task, root, **k: [])
    monkeypatch.setattr("src.train.trainer.evaluate", fake_eval)
    m = t._validate_multitask()
    assert m["psnr_derain"] == pytest.approx(34.0)           # full set, unchanged
    assert m["psnr_derain_noleak"] == pytest.approx(40.0)    # rain-003 only
    assert m["psnr_dehaze"] == pytest.approx(76.0 / 3)       # full set, unchanged
    assert m["psnr_dehaze_val"] == pytest.approx(23.0)       # scenes 0001 + 0003
    assert m["psnr"] == pytest.approx((34.0 + 23.0) / 2)     # mean uses the subset


def test_a_validation_list_that_matches_nothing_is_an_error(tmp_path, monkeypatch):
    lst = tmp_path / "clear.txt"
    lst.write_text("9999\n", encoding="utf-8")
    t = _trainer(tmp_path, extra_eval={"val_lists": {"dehaze": str(lst)}})
    t.val_tasks = {"dehaze": tmp_path / "sots_clean"}
    monkeypatch.setattr("src.train.trainer.build_dataset", lambda task, root, **k: [])
    monkeypatch.setattr("src.train.trainer.evaluate", lambda *a, **k: SimpleNamespace(
        psnr=1.0, ssim=1.0, per_image=[{"name": "0001_1_0.1", "psnr": 1.0, "ssim": 1.0}]))
    with pytest.raises(ValueError, match="matches no image"):
        t._validate_multitask()


def test_the_rain100l_overlap_list_ships_with_75_names():
    from src.train.trainer import read_name_list
    p = Path(__file__).resolve().parents[1] / "src/eval/lists/rain100L_bsd400_overlap.txt"
    assert len(read_name_list(p)) == 75
