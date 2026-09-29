"""Frequency-domain distillation loss.

Matches the student's spectrum to the teacher's. Motivated by F7: AdaIR's
dehazing advantage comes from ``FreModule``'s FFT-based frequency mining, and
the response term (Charbonnier on pixels) does not specifically ask the student
to reproduce that. This term does.

Worth stating up front, because it frames what is being attempted: **AdaIR
itself trains with plain L1** (``third_party/AdaIR/train.py:21``). Its frequency
behaviour is entirely architectural, not the product of a frequency loss. So
this term is not "reusing the teacher's loss" — it is trying to transfer an
architectural property through supervision, to a student that has no such
architecture.

MAGNITUDE OR COMPLEX. The brief called magnitude-only "standard practice"; the
literature is actually split, so the option is explicit rather than assumed:

* **complex** — the widely-cited MIMO-UNet frequency reconstruction loss takes
  L1 over the full ``rfft2`` output, real and imaginary, so phase is included.
  Focal Frequency Loss likewise weights a complex spectrum distance.
* **magnitude** — amplitude-only losses appear in the deblurring literature,
  usually where amplitude and phase are treated as separable factors.

For **dehazing specifically** magnitude is the better-motivated default, and the
reason is the degradation model rather than convention. Haze is
``I = J*t + A*(1-t)``: for locally uniform transmission this is an affine map,
which scales the AC coefficients by ``t`` and shifts DC. It is an
amplitude-domain corruption that leaves phase largely intact. Matching
magnitude therefore targets what haze actually destroys, and asking the student
to match phase it already has would spend capacity on an unbroken quantity.

Both modes are implemented and selected by config, so the assumption is testable
rather than baked in.

NORMALISATION. ``norm="ortho"`` makes the transform unitary, which keeps
coefficient magnitudes independent of transform size. The *loss* is then
scale-free **for broadband signals** — measured at 0.0563 / 0.0560 / 0.0565 for
the same perturbation at 32 / 64 / 128 px, i.e. within 1%. Natural images are
broadband, so this is the case that matters in training and evaluation.

It is **not** scale-free for a sparse spectrum: a single sinusoid gives a loss
proportional to 1/N, because the energy sits in a fixed number of coefficients
while the mean is taken over a count growing as N². Stated because the first
version of this docstring claimed unconditional scale-invariance and the unit
test caught it — the property holds for the signals this term will see, and the
qualifier is the honest form of the claim.

PRECISION. ``torch.fft`` has no bfloat16 kernel, the same limitation that forces
the teacher to run in fp32 (and that blocks AdaIR's ONNX export entirely — F7).
Inputs are cast to float32 here rather than requiring every caller to remember.
"""
from __future__ import annotations

import torch


def spectrum_loss(pred: torch.Tensor, target: torch.Tensor, *,
                  mode: str = "magnitude") -> torch.Tensor:
    """L1 distance between the 2D spectra of ``pred`` and ``target``.

    Args:
        pred: NCHW student output.
        target: NCHW teacher output, same shape.
        mode: ``"magnitude"`` compares ``|F|`` and ignores phase;
            ``"complex"`` compares real and imaginary parts, including phase.

    Returns:
        Scalar loss.

    Raises:
        ValueError: on a shape mismatch or an unknown mode — a silent fallback
            to one convention while the config names the other would make the
            reported ablation meaningless.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    if mode not in ("magnitude", "complex"):
        raise ValueError(
            f"mode must be 'magnitude' or 'complex', got {mode!r}")

    # Per channel, over the spatial dims. rfft2 exploits conjugate symmetry of a
    # real input, so it holds every unique coefficient without duplication.
    fp = torch.fft.rfft2(pred.float(), norm="ortho")
    ft = torch.fft.rfft2(target.float(), norm="ortho")

    if mode == "magnitude":
        return torch.mean(torch.abs(torch.abs(fp) - torch.abs(ft)))
    return torch.mean(torch.abs(torch.view_as_real(fp) - torch.view_as_real(ft)))


# ---------------------------------------------------------------------------
# Weighted spectral loss against the CLEAN target (S39 and later).
# ---------------------------------------------------------------------------

def radial_weight(h: int, w: int, alpha: float, *, device=None) -> torch.Tensor:
    """Mean-normalised radial frequency weight for an ``rfft2`` grid, shape (h, w//2+1).

    ``weight = r**alpha / mean(r**alpha)`` with ``r`` the radial frequency in cycles
    per pixel. Normalising by the mean cancels any choice of ``r_max`` and makes the
    loss independent of patch size under ``norm="ortho"``; ``alpha=0`` gives a weight
    of exactly 1 everywhere, which reproduces :func:`spectrum_loss` in complex mode.
    For ``alpha > 0`` the DC weight is exactly 0, leaving the mean to the pixel loss.
    """
    fy = torch.fft.fftfreq(h, device=device)
    fx = torch.fft.rfftfreq(w, device=device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    weight = r ** alpha if alpha != 0 else torch.ones_like(r)
    return weight / weight.mean()


def weighted_spectrum_loss(pred: torch.Tensor, target: torch.Tensor, *,
                           weighting: str = "focal", alpha: float = 1.0,
                           mode: str = "complex", eps: float = 1e-8) -> torch.Tensor:
    """Frequency-weighted L1 between the spectra of ``pred`` and ``target``.

    Unlike :func:`spectrum_loss`, this is meant to be used against the CLEAN target,
    as a training-only term: the FFT never enters the deployed graph, so it adds no
    NPU cost and no compile risk.

    WHY A WEIGHTING AT ALL. By Parseval's theorem an unweighted spectral L2 equals
    the pixel L2 exactly, and an unweighted L1 is close to redundant with the
    Charbonnier term already present -- which is the documented reason the earlier
    teacher-matched ``freq_weight`` run was null. A non-uniform weighting is a
    genuinely different norm of the error, so it changes what the student is pushed
    to fix rather than restating the pixel loss.

    Args:
        weighting:
            ``"focal"`` (the default, and S39's choice) weights each coefficient by
            its own error, ``|dF|**alpha``, normalised to a maximum of 1 per sample
            and channel and DETACHED so no gradient flows through the weight. It
            up-weights whichever frequencies the student currently gets most wrong,
            wherever they are -- which matters here because 75.2% of the student's
            derain error sits in the two LOWEST bands
            (cvpr2027/theory/sequential_band_removal.md:542). This follows Focal
            Frequency Loss (Jiang et al., ICCV 2021), on an L1 rather than L2 base
            to stay consistent with the L1-like Charbonnier term.
            ``"radial"`` weights by frequency, ``|omega|**alpha`` (see
            :func:`radial_weight`). It fixes an emphasis in advance, so with
            ``alpha > 0`` it would DE-emphasise the bands where derain error lives.
        alpha: exponent of the weight.
        mode: ``"complex"`` compares real and imaginary parts (phase included);
            ``"magnitude"`` compares ``|F|`` only.
        eps: floor on the focal normaliser, so an exact match gives weight 0 rather
            than NaN.

    Raises:
        ValueError: on a shape mismatch or an unknown ``weighting``/``mode`` -- a
            silent fallback would make the configured arm test something else.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    if weighting not in ("focal", "radial"):
        raise ValueError(f"weighting must be 'focal' or 'radial', got {weighting!r}")
    if mode not in ("magnitude", "complex"):
        raise ValueError(f"mode must be 'magnitude' or 'complex', got {mode!r}")

    fp = torch.fft.rfft2(pred.float(), norm="ortho")
    ft = torch.fft.rfft2(target.float(), norm="ortho")
    if mode == "complex":
        dist = torch.abs(torch.view_as_real(fp) - torch.view_as_real(ft))   # (..., h, w', 2)
        coeff_err = torch.abs(fp - ft)                                       # (..., h, w')
    else:
        coeff_err = torch.abs(torch.abs(fp) - torch.abs(ft))
        dist = coeff_err.unsqueeze(-1)

    if weighting == "radial":
        weight = radial_weight(pred.shape[-2], pred.shape[-1], alpha, device=pred.device)
    else:
        raw = coeff_err.detach() ** alpha
        weight = raw / raw.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    return torch.mean(weight.unsqueeze(-1) * dist)
