"""Per-task FiLM conditioning for StudentV3, in an NPU-deployable form.

WHY THIS EXISTS
---------------
Our largest remaining gap is deraining (-2.42 dB to the teacher). The cause is not
capacity: a 7.45M model trained on deraining ALONE reaches 37.12 dB, while the same
architecture trained on three tasks reaches 35.16, and even a 16.63M three-task model
only reaches 36.22. Task interference costs ~1.96 dB at matched width -- more than
doubling the model recovers.

The literature's answer is a small number of degradation-specific parameters rather
than more shared capacity: DaAIR reaches 37.10 dB derain at 6M by adding per-degradation
expert branches (its own ablation credits +0.55 dB to them), and PromptIR's ablation
shows decoder-side, multi-level conditioning beats single-point bottleneck injection
(37.04 vs 36.76 dB on Rain100L).

WHY IT IS BUILT THIS WAY
------------------------
An earlier attempt at this regressed on every task. Its FiLM modulated `middle_blks`'
own output -- the exact tensor the feature-KD loss also reads through the adapter. Two
objectives fought over one representation. This version CLASSIFIES off `middle_blks`
but never writes to it; conditioning is applied only in the decoder.

NPU DEPLOYABILITY
-----------------
The existing `DecoderDegradationHead` uses `nn.Linear` (ONNX `Gemm`) and `softmax`,
both of which are UNKNOWN on all three curated backend tables. This variant replaces:
  * every Linear with a 1x1 convolution -- mathematically identical on a (B, C, 1, 1)
    tensor, and `Conv` is SUPPORTED everywhere;
  * softmax with a sigmoid -- FiLM conditioning needs a bounded, stable-scale signal,
    not a simplex, so nothing is lost. The auxiliary classification loss still gets
    raw logits and can use cross-entropy as usual.
Ops used: Conv, GlobalAveragePool, Sigmoid, Mul, Add -- all already run 1347/1347 on
a Galaxy S24.

Zero-initialised FiLM projections, so the block is EXACTLY the identity at
initialisation and can only earn its contribution.
"""
from __future__ import annotations

import torch
from torch import nn

N_TASKS = 3  # denoise, derain, dehaze


class TaskFiLM(nn.Module):
    """Classify degradation off the bottleneck; FiLM-condition the decoder stages.

    Args:
        middle_channels: channels of ``middle_blks`` output (read only, never written).
        decoder_channels: channels of each decoder stage, in iteration order.
        n_tasks: number of degradation classes.
    """

    def __init__(self, middle_channels: int, decoder_channels: list[int],
                 n_tasks: int = N_TASKS) -> None:
        super().__init__()
        if middle_channels <= 0:
            raise ValueError(f"middle_channels must be positive, got {middle_channels}")
        if not decoder_channels or any(c <= 0 for c in decoder_channels):
            raise ValueError(f"decoder_channels must be positive ints, got {decoder_channels}")
        self.middle_channels = middle_channels
        self.decoder_channels = list(decoder_channels)
        self.n_tasks = n_tasks

        # 1x1 conv, not Linear: identical arithmetic on (B,C,1,1), deployable op.
        self.classifier = nn.Conv2d(middle_channels, n_tasks, 1)
        self.films = nn.ModuleList(nn.Conv2d(n_tasks, 2 * c, 1)
                                   for c in decoder_channels)
        for f in self.films:                      # identity at init
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def classify(self, middle_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool and classify ``middle_feat``. Returns ``(logits, cond)``.

        ``logits`` is (B, n_tasks) for the auxiliary cross-entropy loss.
        ``cond`` is (B, n_tasks, 1, 1) sigmoid activations for FiLM to condition on.
        ``middle_feat`` is never modified -- that is what caused the earlier regression.
        """
        if middle_feat.ndim != 4:
            raise ValueError(f"expected NCHW, got {tuple(middle_feat.shape)}")
        if middle_feat.shape[1] != self.middle_channels:
            raise ValueError(f"expected {self.middle_channels} channels, "
                             f"got {middle_feat.shape[1]}")
        pooled = torch.nn.functional.adaptive_avg_pool2d(middle_feat, 1)
        logits4 = self.classifier(pooled)                 # (B, n_tasks, 1, 1)
        return logits4.flatten(1), torch.sigmoid(logits4)

    def modulate(self, x: torch.Tensor, cond: torch.Tensor, stage: int) -> torch.Tensor:
        """Apply stage ``stage``'s FiLM: ``x * (1 + scale) + shift``."""
        if not (0 <= stage < len(self.films)):
            raise ValueError(f"stage {stage} out of range for {len(self.films)} stages")
        c = self.decoder_channels[stage]
        if x.ndim != 4 or x.shape[1] != c:
            raise ValueError(f"stage {stage}: expected {c} channels, got {tuple(x.shape)}")
        film = self.films[stage](cond)                    # (B, 2c, 1, 1)
        scale, shift = film.chunk(2, dim=1)
        return x * (1.0 + scale) + shift
