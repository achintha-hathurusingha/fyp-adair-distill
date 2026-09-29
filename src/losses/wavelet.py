"""Wavelet-subband loss aimed at where the residual measurement put the derain gap.

reports/residual_localisation/results.md: of the S11-W24-KD student's excess error
over the teacher on Rain100L, 59 % sits in three orthonormal-Haar subbands --
vertical detail at levels 1-3 (2-8 px) -- and ~80 % of the recoverable dB is on
rain-covered pixels. A pixel loss weights every subband and every pixel equally;
this term adds weight exactly there. S13-DW (sampler weight) moved those same
subbands but paid for it by taking batch share from dehaze; a loss term adds the
gradient without changing the batch mix.

Training-only: nothing here enters the exported graph. The Haar convention is the
one scripts/residual_diagnostics.py measured with, so the term acts on the same
subbands the diagnosis names.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_ORIENT = ("H", "V", "D")


def haar_subbands(x: torch.Tensor, levels: int) -> dict[str, torch.Tensor]:
    """Orthonormal 2-D Haar on (..., H, W), H and W divisible by 2**levels.

    H = row difference (horizontal structure), V = column difference (vertical
    structure, e.g. near-vertical rain), D = diagonal. Energy is preserved exactly.
    """
    out, a = {}, x
    for j in range(1, levels + 1):
        p, q = a[..., 0::2, 0::2], a[..., 0::2, 1::2]
        r, s = a[..., 1::2, 0::2], a[..., 1::2, 1::2]
        out[f"L{j}H"] = (p + q - r - s) / 2
        out[f"L{j}V"] = (p - q + r - s) / 2
        out[f"L{j}D"] = (p - q - r + s) / 2
        a = (p + q + r + s) / 2
    out[f"LL{levels}"] = a
    return out


def parse_bands(bands) -> int:
    """Validate band names like 'L2V'; return the number of levels needed."""
    if not bands:
        raise ValueError("loss.wav_bands is empty -- that would make the term a no-op")
    levels = 0
    for b in bands:
        if not (isinstance(b, str) and len(b) == 3 and b[0] == "L" and b[1].isdigit()
                and int(b[1]) >= 1 and b[2] in _ORIENT):
            raise ValueError(f"loss.wav_bands entry {b!r} must look like 'L2V' "
                             f"(level 1-9, orientation one of {_ORIENT})")
        levels = max(levels, int(b[1]))
    return levels


def wavelet_subband_loss(pred: torch.Tensor, clean: torch.Tensor, bands,
                         degraded: torch.Tensor | None = None,
                         mask_thresh: float | None = None,
                         eps: float = 1e-3) -> torch.Tensor:
    """Charbonnier on selected Haar subbands of (pred - clean), NCHW.

    With ``mask_thresh``, only coefficients over degradation-covered locations
    count: pixel mask = max over channels of |degraded - clean| > mask_thresh,
    dilated by 1 px (the "rain region" of the diagnostics), then max-pooled to each
    level's grid, since a level-j coefficient covers a 2**j x 2**j block.

    Returns the mean over kept coefficients (all channels). Zero, still attached
    to the graph, when nothing is kept, so the step's graph never changes shape.
    """
    levels = parse_bands(bands)
    if mask_thresh is not None and degraded is None:
        raise ValueError("mask_thresh needs the degraded input")
    h, w = pred.shape[-2:]
    ph, pw = (-h) % (2 ** levels), (-w) % (2 ** levels)
    e = pred - clean
    if ph or pw:
        e = F.pad(e, (0, pw, 0, ph))
    sb = haar_subbands(e, levels)
    m = None
    if mask_thresh is not None:
        d = (degraded - clean).abs().amax(dim=1, keepdim=True)
        m = F.max_pool2d((d > mask_thresh).to(pred.dtype), 3, 1, 1)
        if ph or pw:
            m = F.pad(m, (0, pw, 0, ph))
    total = pred.sum() * 0.0
    count = 0.0
    for b in bands:
        c = sb[b]
        val = torch.sqrt(c * c + eps * eps)
        if m is None:
            total = total + val.sum()
            count = count + float(val.numel())
        else:
            mj = F.max_pool2d(m, 2 ** int(b[1]))
            total = total + (val * mj).sum()
            count = count + float(mj.sum()) * c.shape[1]
    return total / max(count, 1.0)
