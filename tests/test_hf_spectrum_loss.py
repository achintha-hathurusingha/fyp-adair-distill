"""Weighted spectral loss against the clean target (S39).

Expected values come from Fourier properties, not from running the function, so a
wrong implementation fails rather than being frozen into the test.
"""
import math

import pytest
import torch

from src.losses.frequency import radial_weight, spectrum_loss, weighted_spectrum_loss


def test_radial_alpha_zero_reproduces_complex_spectrum_loss_exactly():
    torch.manual_seed(0)
    a, b = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    got = weighted_spectrum_loss(a, b, weighting="radial", alpha=0.0, mode="complex")
    assert float(got) == pytest.approx(float(spectrum_loss(a, b, mode="complex")), abs=1e-7)


def test_radial_weight_is_mean_normalised_and_zero_at_dc():
    w = radial_weight(32, 32, 1.0)
    assert w.shape == (32, 17)
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-6)
    assert float(w[0, 0]) == 0.0


def test_radial_ignores_a_pure_dc_shift():
    """A constant offset lives entirely in the DC coefficient, which radial weights 0."""
    x = torch.rand(1, 3, 32, 32)
    loss = weighted_spectrum_loss(x + 0.3, x, weighting="radial", alpha=1.0)
    assert float(loss) < 1e-6


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_radial_sinusoid_ratio_is_analytic(alpha):
    """A cosine with k cycles along W puts all its energy in rfft coefficient (0, k),
    at radial frequency k/N. Same amplitude, so the loss ratio is (k2/k1)**alpha."""
    n = 32
    xs = torch.arange(n, dtype=torch.float64)

    def wave(k):
        return torch.cos(2 * math.pi * k * xs / n).repeat(n, 1)[None, None].float()

    zero = torch.zeros(1, 1, n, n)
    lo = weighted_spectrum_loss(wave(2), zero, weighting="radial", alpha=alpha)
    hi = weighted_spectrum_loss(wave(8), zero, weighting="radial", alpha=alpha)
    assert float(hi / lo) == pytest.approx((8 / 2) ** alpha, rel=1e-4)


def test_focal_exact_match_is_zero_not_nan():
    x = torch.rand(2, 3, 16, 16)
    loss = weighted_spectrum_loss(x, x.clone(), weighting="focal")
    assert torch.isfinite(loss) and float(loss) == 0.0


def test_focal_weight_is_detached():
    """The focal weight must act as a constant. Its gradient must equal the
    gradient with the weight frozen, and must DIFFER from letting gradient flow
    through the weight -- otherwise the test could not tell the two apart."""
    torch.manual_seed(1)
    target = torch.rand(1, 1, 16, 16)
    base = torch.rand(1, 1, 16, 16)

    def manual(pred, detach):
        fp = torch.fft.rfft2(pred, norm="ortho")
        ft = torch.fft.rfft2(target, norm="ortho")
        dist = torch.abs(torch.view_as_real(fp) - torch.view_as_real(ft))
        err = torch.abs(fp - ft)
        err = err.detach() if detach else err
        w = err / err.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        return torch.mean(w.unsqueeze(-1) * dist)

    grads = {}
    for tag, fn in (("impl", lambda p: weighted_spectrum_loss(p, target, weighting="focal")),
                    ("frozen", lambda p: manual(p, True)),
                    ("flowing", lambda p: manual(p, False))):
        p = base.clone().requires_grad_(True)
        fn(p).backward()
        grads[tag] = p.grad
    assert torch.allclose(grads["impl"], grads["frozen"], atol=1e-7)
    assert not torch.allclose(grads["impl"], grads["flowing"], atol=1e-6)


def test_focal_upweights_the_band_with_more_error():
    """Put error at two frequencies, one three times the other. The focal loss must
    weight the larger error by 1 and the smaller by 1/3 (alpha=1, max-normalised)."""
    n = 32
    xs = torch.arange(n, dtype=torch.float64)

    def wave(k, amp):
        return (amp * torch.cos(2 * math.pi * k * xs / n)).repeat(n, 1)[None, None].float()

    zero = torch.zeros(1, 1, n, n)
    both = wave(2, 1.0) + wave(8, 3.0)
    focal = float(weighted_spectrum_loss(both, zero, weighting="focal", alpha=1.0))
    flat = float(weighted_spectrum_loss(both, zero, weighting="radial", alpha=0.0))
    # flat weights both 1 -> proportional to (1 + 3); focal -> (1*1/3 + 3*1).
    assert focal / flat == pytest.approx((1 / 3 + 3) / (1 + 3), rel=1e-3)


@pytest.mark.parametrize("kw", [{"weighting": "gaussian"}, {"mode": "phase"}])
def test_unknown_options_are_rejected(kw):
    with pytest.raises(ValueError):
        weighted_spectrum_loss(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8), **kw)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        weighted_spectrum_loss(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 9))


# --- trainer integration ------------------------------------------------------

def _run(tmp_path, loss_cfg, steps=4):
    from src.models.nafnet import NAFNet
    from src.train.trainer import Trainer
    torch.manual_seed(0)
    batches = [(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32), 15) for _ in range(steps)]
    cfg = {"optim": {"lr": 1e-3}, "schedule": {"total_iters": steps, "warmup_iters": 1},
           "train": {"accum_steps": 1, "amp": False, "val_every": 2, "ckpt_every": 10**9},
           "loss": {"name": "charbonnier", **loss_cfg}}
    model = NAFNet(width=4, enc_blk_nums=[1], middle_blk_num=1, dec_blk_nums=[1])
    return Trainer(model, batches, cfg, tmp_path, device="cpu").train()


def test_trainer_runs_the_term_without_any_teacher(tmp_path):
    """No `distill` block at all: the clean-target term must not demand a teacher,
    unlike distill.freq_weight."""
    state = _run(tmp_path, {"hf_spec_weight": 0.2, "hf_spec_weighting": "focal"})
    rows = [r for r in state.history if "hf_spec_last" in r]
    assert rows, "hf_spec_last must be logged when the term is on"
    assert all(math.isfinite(r["hf_spec_last"]) and r["hf_spec_last"] > 0 for r in rows)


def test_trainer_zero_weight_leaves_no_trace(tmp_path):
    state = _run(tmp_path, {})
    assert state.history and not any("hf_spec_last" in r for r in state.history)


@pytest.mark.parametrize("bad", [{"hf_spec_weighting": "gaussian"}, {"hf_spec_mode": "phase"},
                                 {"hf_spec_weight": -0.1}])
def test_trainer_rejects_bad_config_at_construction(tmp_path, bad):
    with pytest.raises(ValueError):
        _run(tmp_path, {"hf_spec_weight": 0.2, **bad})
