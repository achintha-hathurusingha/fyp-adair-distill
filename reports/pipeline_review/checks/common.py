"""Rebuild the S48-ENCKD training dataset + sampler exactly as src/train/train.py does.

Read-only helper for the data-pipeline review. Mirrors train.py:1369-1461:
build_config(arm) -> length = total_iters * accum * micro_bs -> build_multitask_loader.
Run from the repo root.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.data.build import (MultiTaskTrainDataset, resolve_task_sources,  # noqa: E402
                            build_multitask_loader)
from src.data.sampler import BalancedTaskBatchSampler  # noqa: E402
from src.train.train import build_config  # noqa: E402
from src.utils.config import REPO_ROOT, load_paths  # noqa: E402

ARM = "S48-ENCKD"


def s48_cfg() -> dict:
    # train.py main(): build_config(args.arm, args.iters, args.batch_size, args.lr, args.patch_size)
    # CLI defaults are irrelevant for a YAML arm (YAML overrides data/schedule/train).
    return build_config(ARM, 50_000, 32, 1e-3, 128)


def data_root() -> Path:
    dr = Path(load_paths()["data_root"])
    return dr if dr.is_absolute() else REPO_ROOT / dr


def s48_dataset(cache_images: bool = False, seed: int = 0) -> tuple[MultiTaskTrainDataset, dict]:
    cfg = s48_cfg()
    micro_bs = cfg["data"]["batch_size"]
    accum = cfg["train"]["accum_steps"]
    length = cfg["schedule"]["total_iters"] * accum * micro_bs          # train.py:1416
    sr = cfg["data"].get("sigma_range")
    ds = MultiTaskTrainDataset(
        resolve_task_sources(cfg["data"]["tasks"], data_root()),
        sigmas=tuple(cfg["data"]["sigmas"]),
        sigma_range=tuple(sr) if sr else None,
        clean_prob=cfg["data"].get("clean_prob", 0.0),
        patch_size=cfg["data"]["patch_size"], base_seed=seed, length=length,
        cache_images=cache_images, cache_budget_gb=cfg["data"]["cache_budget_gb"])
    return ds, cfg


def s48_sampler(ds: MultiTaskTrainDataset, cfg: dict, seed: int = 0) -> BalancedTaskBatchSampler:
    micro_bs = cfg["data"]["batch_size"]
    num_batches = max(1, len(ds) // micro_bs)                            # build.py:506
    return BalancedTaskBatchSampler(ds.task_ranges(), micro_bs, num_batches=num_batches,
                                    base_seed=seed, task_weights=cfg["data"].get("task_weights"))


def s48_loader(num_workers: int = 4, seed: int = 0):
    cfg = s48_cfg()
    micro_bs = cfg["data"]["batch_size"]
    accum = cfg["train"]["accum_steps"]
    length = cfg["schedule"]["total_iters"] * accum * micro_bs
    sr = cfg["data"].get("sigma_range")
    return build_multitask_loader(
        resolve_task_sources(cfg["data"]["tasks"], data_root()),
        sigma_range=tuple(sr) if sr else None,
        clean_prob=cfg["data"].get("clean_prob", 0.0),
        task_weights=cfg["data"].get("task_weights"),
        batch_size=micro_bs, patch_size=cfg["data"]["patch_size"],
        sigmas=tuple(cfg["data"]["sigmas"]), num_workers=num_workers,
        seed=seed, length=length, cache_budget_gb=cfg["data"]["cache_budget_gb"]), cfg
