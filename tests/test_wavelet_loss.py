"""src/losses/wavelet.py: the S47 wavelet-subband loss."""
import pytest
import torch

from src.losses.wavelet import haar_subbands, parse_bands, wavelet_subband_loss


def test_haar_preserves_energy_exactly():
    x = torch.randn(2, 3, 32, 48, dtype=torch.float64)
    sb = haar_subbands(x, 3)
    assert len(sb) == 10
    total = sum((v ** 2).sum() for v in sb.values())
    assert torch.allclose(total, (x ** 2).sum(), rtol=0, atol=1e-9)


def test_vertical_stripes_land_in_V_not_H():
    x = torch.zeros(1, 1, 16, 16, dtype=torch.float64)
    x[..., :, ::2] = 1.0                      # vertical lines: vary along columns only
    sb = haar_subbands(x, 1)
    assert (sb["L1V"] ** 2).sum() > 0
    assert (sb["L1H"] ** 2).sum() == 0 and (sb["L1D"] ** 2).sum() == 0


def test_parse_bands_rejects_bad_names():
    assert parse_bands(["L1V", "L3V"]) == 3
    for bad in (["L0V"], ["LLV"], ["L1X"], []):
        with pytest.raises(ValueError):
            parse_bands(bad)


def test_zero_mask_gives_attached_zero_and_mask_restricts():
    torch.manual_seed(0)
    clean = torch.rand(2, 3, 32, 32)
    pred = (clean + 0.05 * torch.randn_like(clean)).requires_grad_()
    # no degradation anywhere -> empty mask -> exactly zero, still differentiable
    z = wavelet_subband_loss(pred, clean, ["L1V", "L2V"], degraded=clean.clone(), mask_thresh=8 / 255)
    assert float(z) == 0.0
    z.backward()
    assert pred.grad is not None and float(pred.grad.abs().sum()) == 0.0
    # degradation over the left half only -> gradient only near the left half
    pred.grad = None
    deg = clean.clone()
    deg[..., :, :12] += 0.5
    loss = wavelet_subband_loss(pred, clean, ["L1V"], degraded=deg, mask_thresh=8 / 255)
    loss.backward()
    g = pred.grad.abs().sum(dim=(0, 1, 2))
    assert float(g[:12].sum()) > 0 and float(g[16:].sum()) == 0.0


def test_unmasked_loss_is_positive_and_pads_odd_sizes():
    clean = torch.rand(1, 3, 30, 22)
    pred = clean + 0.1
    assert float(wavelet_subband_loss(pred, clean, ["L1V", "L2V", "L3V"])) >= 0.0
    assert float(wavelet_subband_loss(clean, clean, ["L1V"])) == pytest.approx(1e-3, rel=1e-3)
