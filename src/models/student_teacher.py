"""Use one of OUR OWN trained students as the frozen teacher.

Why this exists
---------------
Every KD arm so far distilled from AdaIR (28.78M, FFT-based, and — as this project
measured — not exportable to any mobile NPU at all). That teacher is a ceiling we can
never deploy. `S11-W24-KD` (16.63M) now beats AdaIR on dehaze (30.372 vs 30.072), runs
1347/1347 layers on a Galaxy S24 NPU at 4.835 ms, and is a NAFNet-family model like the
student — so it is both a stronger dehaze target and a structurally better-matched one.

The structural match matters for feature KD. AdaIR's `latent_pre` is 384ch at 1/8, while
a width-16 student's `middle_blks` is 256ch at 1/16 — the adapter had to bridge a 2x
spatial mismatch. Against a width-24 teacher of the same family the tap is 384ch at 1/16
versus the student's 256ch at 1/16: same resolution, pure channel projection.

This wrapper deliberately mirrors `FrozenTeacher`'s public surface (`forward`,
`forward_with_latent`, `train()` refusal, `n_params`) so the trainer needs no special
casing beyond reading the latent geometry off the teacher instead of hard-coding AdaIR's.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class FrozenStudentTeacher(nn.Module):
    """A frozen, previously-trained student of ours, used as a distillation teacher.

    Args:
        checkpoint: path to one of our run checkpoints (``last.pth`` / ``best.pth``),
            i.e. a dict carrying ``config`` and ``model``.
        device: device to place the model on.
        expected_params: optional parameter count to assert after loading; guards
            against silently distilling from the wrong architecture.
    """

    def __init__(self, checkpoint: str | Path, *,
                 device: str | torch.device = "cpu",
                 expected_params: int | None = None) -> None:
        super().__init__()
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"teacher checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "config" not in ckpt or "model" not in ckpt:
            raise RuntimeError(
                f"{path.name}: not one of our run checkpoints — expected keys "
                f"'config' and 'model', got {sorted(ckpt)[:8]}. To distil from AdaIR "
                f"use FrozenTeacher instead.")

        # Built from the checkpoint's OWN config, never from the student's — the
        # teacher's architecture is whatever it was trained as.
        from src.train.train import build_model
        model = build_model(ckpt["config"])
        incompatible = model.load_state_dict(ckpt["model"], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"{path.name}: partial state-dict load — "
                f"{len(incompatible.missing_keys)} missing, "
                f"{len(incompatible.unexpected_keys)} unexpected. "
                f"missing[:5]={incompatible.missing_keys[:5]} "
                f"unexpected[:5]={incompatible.unexpected_keys[:5]}")

        n_params = sum(p.numel() for p in model.parameters())
        if expected_params and n_params != expected_params:
            raise RuntimeError(
                f"{path.name}: loaded {n_params:,} parameters, expected "
                f"{expected_params:,} — architecture mismatch")

        if not hasattr(model, "middle_blks"):
            raise RuntimeError(
                f"{path.name}: model has no `middle_blks`; this wrapper taps that "
                f"module for the feature-KD latent.")

        model.eval()
        model.requires_grad_(False)
        self.net = model.to(device)
        self.device = torch.device(device)
        self.checkpoint = path
        self.n_params = n_params
        self.epoch = ckpt.get("epoch")
        self.global_step = ckpt.get("iteration", ckpt.get("global_step"))

        # Latent geometry, READ from the loaded teacher rather than assumed, so the
        # trainer can size the feature adapter for any teacher we ever train.
        mcfg = ckpt["config"].get("model", {})
        width = mcfg.get("width")
        enc = mcfg.get("enc_blk_nums") or []
        if not width or not enc:
            raise RuntimeError(
                f"{path.name}: config.model lacks width/enc_blk_nums, cannot derive "
                f"the latent geometry for feature KD.")
        self.latent_downsamples = len(enc)
        self.latent_channels = width * (2 ** len(enc))

    def train(self, mode: bool = True):  # type: ignore[override]
        """Refuse to enter training mode. The teacher is frozen, permanently."""
        if mode:
            raise RuntimeError(
                "FrozenStudentTeacher cannot be put in training mode — it is an "
                "inference-only wrapper.")
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net.training:
            raise RuntimeError("teacher is in training mode — refusing to run inference")
        if x.ndim != 4:
            raise ValueError(f"expected NCHW input, got shape {tuple(x.shape)}")
        out = self.net(x.to(self.device))
        if out.shape != x.shape:
            raise ValueError(
                f"teacher output {tuple(out.shape)} != input {tuple(x.shape)}")
        return out

    @torch.no_grad()
    def forward_with_latent(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore a batch AND return the teacher's ``middle_blks`` output.

        Captured with a forward hook registered and removed inside this one call —
        the same pattern `FrozenTeacher` uses, so the hook never persists onto a
        model that plain ``forward()`` also uses.
        """
        captured: dict[str, torch.Tensor] = {}

        def _hook(module, inputs, output):
            captured["latent"] = output

        handle = self.net.middle_blks.register_forward_hook(_hook)
        try:
            out = self.forward(x)
        finally:
            handle.remove()

        if "latent" not in captured:
            raise RuntimeError(
                "forward_with_latent: hook on middle_blks did not fire")
        return out, captured["latent"]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"FrozenStudentTeacher({self.checkpoint.name}, "
                f"params={self.n_params:,}, latent={self.latent_channels}ch "
                f"@1/{2 ** self.latent_downsamples}, device={self.device})")


def load_student_teacher(checkpoint: str | Path, *,
                         device: str | torch.device = "cpu",
                         expected_params: int | None = None) -> FrozenStudentTeacher:
    """Load one of our own trained students as a frozen teacher."""
    return FrozenStudentTeacher(checkpoint, device=device,
                                expected_params=expected_params)
