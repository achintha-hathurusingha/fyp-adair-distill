"""Reconstruction losses (Charbonnier, L1, MSE).

No distillation losses here (response/feature/attention/relation/frequency).
Those arrive in Phase 02.
"""
from __future__ import annotations

import torch
from torch import nn


class CharbonnierLoss(nn.Module):
    """Charbonnier (smooth-L1-like) loss: ``mean(sqrt((x - y)^2 + eps^2))``."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} "
                             f"vs target {tuple(target.shape)}")
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


class L1Loss(nn.Module):
    """Plain mean-absolute-error loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} "
                             f"vs target {tuple(target.shape)}")
        return torch.abs(pred - target).mean()


class MSELoss(nn.Module):
    """Mean squared error.

    Added for the objective study (S44/S46). PSNR is a monotone function of MSE, so
    this optimises the reported metric directly, where Charbonnier behaves like L1
    and targets the conditional median. Selected per term via `loss.gt_name` in the
    trainer, so switching the GT objective to MSE does not also change the KD term.
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} "
                             f"vs target {tuple(target.shape)}")
        return ((pred - target) ** 2).mean()


def build_loss(cfg: dict) -> nn.Module:
    """Build a reconstruction loss from a loss-config dict."""
    name = cfg.get("name", "charbonnier").lower()
    if name == "charbonnier":
        return CharbonnierLoss(eps=cfg.get("eps", 1e-3))
    if name == "l1":
        return L1Loss()
    if name == "mse":
        return MSELoss()
    raise ValueError(f"Unknown/unsupported loss '{name}'. Supported: "
                     "'charbonnier', 'l1', 'mse'.")
