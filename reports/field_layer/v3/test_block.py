"""pytest reports/field_layer/v3/test_block.py -q   (CPU)"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block import HaarShrinkBlock, HaarUNet, haar_analysis_weight, haar_synthesis_weight  # noqa: E402

torch.set_num_threads(2)


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("shape", [(2, 16, 32, 32), (1, 16, 17, 23)])
def test_identity_at_init_and_shape(level, shape):
    torch.manual_seed(0)
    b = HaarShrinkBlock(shape[1], level)
    x = torch.randn(*shape)
    y = b(x)
    assert y.shape == x.shape
    assert torch.equal(y, x)                       # beta = gamma = 0 -> exact identity


@pytest.mark.parametrize("shift", [False, True])
def test_haar_perfect_reconstruction(shift):
    b = HaarShrinkBlock(8, 0, shift=shift)
    for hw in [(16, 16), (15, 9)]:
        u = torch.randn(2, 8, *hw)
        v, crop = b._analysis(u)
        assert torch.allclose(b._synthesis(v, crop) / 2.0, u, atol=1e-5)   # h_syn carries the x2 fold


def test_haar_orthonormal():
    a = haar_analysis_weight(1).view(4, 4)
    assert torch.allclose(a @ a.t(), torch.eye(4), atol=1e-6)
    s = haar_synthesis_weight(1).view(4, 4)
    assert torch.allclose(s @ a, torch.eye(4), atol=1e-6)


def test_mixer_is_linear_band_filter_at_init():
    """With E = G = 0 the gate is exactly 1/2, the 2x fold makes the mixer linear: M(2x) = 2 M(x)."""
    torch.manual_seed(0)
    b = HaarShrinkBlock(8, 1, norm="identity").eval()
    x = torch.randn(1, 8, 16, 16)

    def mixer(t):
        v, crop = b._analysis(b.w_a(t))
        v = b.dw(v)
        return b._synthesis(torch.sigmoid(torch.zeros_like(v)) * v, crop)
    lin = mixer(2 * x) - mixer(torch.zeros_like(x))
    assert torch.allclose(lin, 2 * (mixer(x) - mixer(torch.zeros_like(x))), atol=1e-5)


def test_gradients_reach_every_parameter_after_one_step():
    """From the true init (beta = gamma = 0, e = g_exp = 0): after two SGD steps every parameter gets gradient
    (no dead zero x zero saddle)."""
    torch.manual_seed(0)
    b = HaarShrinkBlock(8, 0)
    opt = torch.optim.SGD(b.parameters(), lr=0.1)
    x, t = torch.randn(2, 8, 16, 16), torch.randn(2, 8, 16, 16)
    for _ in range(3):
        opt.zero_grad(); (b(x) - t).square().mean().backward(); opt.step()
    opt.zero_grad(); (b(x) - t).square().mean().backward()
    for n, p in b.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, n


def test_unet_skeleton_forward():
    m = HaarUNet(width=8, enc=(1, 1, 1, 1), mid=1, dec=(1, 1, 1, 1), alternate_shift=True)
    x = torch.rand(1, 3, 64, 64)
    assert m(x).shape == x.shape
