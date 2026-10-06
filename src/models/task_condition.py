"""InstructIR-style task conditioning without an instruction (S50).

InstructIR (Conde et al., ECCV 2024; third_party/InstructIR/models/instructir.py) puts an
Instruction Condition Block after EVERY encoder and decoder stage of a NAFNet:

    ICB(x, e) = x + NAFBlock( (gamma * x + beta) * sigmoid(Linear(e)) )

where e is a sentence embedding of a human instruction, trained with a degradation
classifier. Here e comes from the image instead: a small strided-conv encoder of the
INPUT predicts the task (cross-entropy against the loader's task id via the trainer's
existing distill.aux_weight path), and its embedding drives the gates. The task is
therefore known from the first encoder stage on, unlike the earlier attempts that
classified off middle_blks (B0V2-KD-FEAT-COND, S14-DWF) or used unsupervised gates
(S27-TGR). middle_blks is never written to, so the feature-KD tensor is untouched.

Ops: Conv, Relu, GlobalAveragePool, Sigmoid, Mul, Add + the NAFBlock's own ops. No
Softmax, no GlobalMaxPool (both outside the deployment allowlist).
Identity at init: gamma = beta = 0 -> the gated input is 0 -> NAFBlock(0) = 0 (its own
residual scales are zero-init) -> ICB(x) = x.
"""
from __future__ import annotations

import torch
from torch import nn


class TaskEncoder(nn.Module):
    """Image -> (task logits, task embedding). Four stride-2 3x3 convs at full input
    resolution first, so rain streaks are seen before any pooling."""

    def __init__(self, in_ch: int = 3, n_tasks: int = 3, emb_dim: int = 64) -> None:
        super().__init__()
        chans = [in_ch, 16, 32, 64, 64]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed = nn.Sequential(nn.Conv2d(chans[-1], emb_dim, 1), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(emb_dim, n_tasks, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.embed(self.pool(self.features(x)))          # B x E x 1 x 1
        return self.head(e).flatten(1), e


class TaskConditionBlock(nn.Module):
    """InstructIR's ICB with the text embedding replaced by the TaskEncoder's."""

    def __init__(self, block: nn.Module, channels: int, emb_dim: int = 64) -> None:
        super().__init__()
        self.gate = nn.Conv2d(emb_dim, channels, 1)
        self.block = block
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        f = (x * self.gamma + self.beta) * torch.sigmoid(self.gate(e))
        return x + self.block(f)
