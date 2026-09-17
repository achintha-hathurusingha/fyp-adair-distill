#!/usr/bin/env python
"""VERIFIER Phase 1: independent transfer-function characterisation of the
ORIGINAL Spatial-Lowpass-Filter package. Does NOT import their transfer.py --
the estimator is re-derived here.

H(f) = E[Y(f) X*(f)] / E[|X(f)|^2]   over white-noise realisations.
Unexplained (incoherent) power fraction = 1 - E|H X|^2 / E|Y|^2.
"""
import json
import sys

import numpy as np
import torch

SRC = "/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter"
sys.path.insert(0, SRC)

from spatial_lowpass.pyramid import SpatialLowPassPyramid  # noqa: E402
from spatial_lowpass.pooling_pyramid import (  # noqa: E402
    AdjustablePoolingLowPass, PoolingBranchLowPass)
from spatial_lowpass.blend import AdjustableLowPass  # noqa: E402

torch.manual_seed(1234)
np.random.seed(1234)
DEV = "cpu"
SIZE = 256
NREAL = 64


def make_noise(n=NREAL, size=SIZE, seed=1234):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, size, size)).astype(np.float64)


def identify(apply_fn, noise):
    """Return (H, incoherent_fraction). apply_fn: (N,H,W) float64 -> (N,H,W)."""
    X = np.fft.fft2(noise, axes=(-2, -1))
    Y = np.fft.fft2(apply_fn(noise), axes=(-2, -1))
    num = np.mean(Y * np.conj(X), axis=0)
    den = np.mean(np.abs(X) ** 2, axis=0)
    H = num / den
    coherent = np.mean(np.abs(H[None] * X) ** 2)
    total = np.mean(np.abs(Y) ** 2)
    return H, float(1.0 - coherent / total)


def freq_grid(size=SIZE):
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    return np.sqrt(fx ** 2 + fy ** 2)


def fit_sigma(H, size=SIZE):
    """Least-squares fit of |H| to a continuous Gaussian exp(-2 pi^2 s^2 f^2).

    Coarse grid then golden-section refine -- continuous, not snapped to 0.25.
    """
    r = freq_grid(size)
    mag = np.abs(H)

    def resid(s):
        model = np.exp(-2 * np.pi ** 2 * (s ** 2) * (r ** 2))
        return float(np.sqrt(np.mean((mag - model) ** 2)))

    grid = np.arange(0.05, 40.0, 0.05)
    vals = [resid(s) for s in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    gr = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(80):
        c, d = b - gr * (b - a), a + gr * (b - a)
        if resid(c) < resid(d):
            b = d
        else:
            a = c
    s = (a + b) / 2
    return float(s), resid(s)


def radial(H, size=SIZE, nbins=64):
    r = freq_grid(size)
    mag = np.abs(H)
    edges = np.linspace(0.0, 0.5, nbins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() >= 8:
            v = mag[m]
            rows.append(((lo + hi) / 2, float(v.mean()), float(v.std()),
                         int(m.sum())))
    return np.array([[a, b, c, d] for a, b, c, d in rows])


def isotropy(H, size=SIZE):
    """Anisotropy = power-weighted mean of (ring std / ring mean) of |H|.

    Weighted by ring mean gain so rings deep in the stopband (where |H|~0 and
    the ratio explodes on numerical noise) do not dominate. Also report the
    worst ring among rings whose mean gain exceeds 0.05 (i.e. in or near the
    passband, where anisotropy is actually visible).
    """
    prof = radial(H, size)
    f, mean, sd = prof[:, 0], prof[:, 1], prof[:, 2]
    w = mean / max(mean.sum(), 1e-12)
    rel = sd / np.maximum(mean, 1e-12)
    live = mean > 0.05
    return {
        "anisotropy_weighted": float((w * rel).sum()),
        "anisotropy_max_in_passband": float(rel[live].max()) if live.any() else None,
        "n_live_rings": int(live.sum()),
    }


def cutoff_at(prof, drop_db):
    f, g = prof[:, 0], prof[:, 1]
    lvl = g[0] * 10 ** (-drop_db / 20.0)
    if g.min() > lvl:
        return float("nan")
    return float(np.interp(lvl, g[::-1], f[::-1]))


def characterise(H, incoh, size=SIZE):
    prof = radial(H, size)
    s, res = fit_sigma(H, size)
    out = {
        "fitted_sigma": round(s, 4),
        "gauss_fit_rms_residual": round(res, 6),
        "dc_gain": round(float(prof[0, 1]), 6),
        "cutoff_3db_cpp": round(cutoff_at(prof, 3.0), 6),
        "cutoff_6db_cpp": round(cutoff_at(prof, 6.0), 6),
        "incoherent_power_frac": round(incoh, 6),
    }
    out.update({k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in isotropy(H, size).items()})
    return out


def torch_apply(mod_fn):
    def f(noise):
        t = torch.from_numpy(noise).float().unsqueeze(1)  # (N,1,H,W)
        with torch.no_grad():
            y = mod_fn(t)
        return y.squeeze(1).double().numpy()
    return f


def main():
    noise = make_noise()
    out = {"measurement": {"size": SIZE, "realisations": NREAL,
                           "radial_bins": 64, "seed": 1234,
                           "estimator": "H = E[Y X*]/E[|X|^2], re-derived, "
                                        "not imported from their transfer.py"}}

    # ---- 1. Pyramid levels, both paddings -------------------------------
    out["pyramid_levels"] = {}
    for pad in ("circular", "replicate"):
        pyr = SpatialLowPassPyramid(1, 5, padding_mode=pad).eval()
        for k in range(5):
            H, inc = identify(torch_apply(lambda t, k=k: pyr(t)[k]), noise)
            out["pyramid_levels"].setdefault(f"level_{k}", {})[pad] = \
                characterise(H, inc)

    # ---- 1b. A true separable Gaussian as the control --------------------
    def true_gauss(sig):
        rad = int(np.ceil(3 * sig))
        xs = np.arange(-rad, rad + 1, dtype=np.float64)
        k = np.exp(-xs ** 2 / (2 * sig ** 2))
        k /= k.sum()
        kt = torch.from_numpy(k).float()

        def f(t):
            n, c, h, w = t.shape
            t = torch.nn.functional.pad(t, (rad, rad, 0, 0), mode="circular")
            t = torch.nn.functional.conv2d(t, kt.view(1, 1, 1, -1))
            t = torch.nn.functional.pad(t, (0, 0, rad, rad), mode="circular")
            return torch.nn.functional.conv2d(t, kt.view(1, 1, -1, 1))
        return f

    out["true_gaussian_control_circular"] = {}
    for sig in (2.0, 4.0, 8.0, 16.0):
        H, inc = identify(torch_apply(true_gauss(sig)), noise)
        out["true_gaussian_control_circular"][str(sig)] = characterise(H, inc)

    # ---- 2. Deployed pooling branch bank, per branch ----------------------
    bank = PoolingBranchLowPass(1, num_pool_levels=4, variant="blur2",
                                use_identity=True, use_global=True,
                                fine_blurs=2, padding_mode="circular").eval()
    nb = bank.num_branches
    out["pooling_bank"] = {"num_branches": nb,
                           "order": "identity, fine1, fine2, pool2, pool4, "
                                    "pool8, pool16, global",
                           "branches": {}}
    for k in range(nb):
        H, inc = identify(torch_apply(lambda t, k=k: bank(t)[k]), noise)
        out["pooling_bank"]["branches"][f"branch_{k}"] = characterise(H, inc)

    # ---- 3. Continuous cutoff sweep, both designs -------------------------
    adj_pool = AdjustablePoolingLowPass(1, num_pool_levels=4, variant="blur2",
                                        fine_blurs=2,
                                        padding_mode="circular").eval()
    out["sweep_pooling"] = {}
    for c in np.arange(0.0, float(nb - 1) + 1e-9, 0.5):
        H, inc = identify(
            torch_apply(lambda t, c=float(c): adj_pool(t, c)[0]), noise)
        out["sweep_pooling"][f"{c:.2f}"] = characterise(H, inc)

    adj_pyr = AdjustableLowPass(1, num_levels=5,
                                padding_mode="circular").eval()
    out["sweep_pyramid"] = {}
    for c in np.arange(0.0, 4.0 + 1e-9, 0.5):
        H, inc = identify(
            torch_apply(lambda t, c=float(c): adj_pyr(t, c)[0]), noise)
        out["sweep_pyramid"][f"{c:.2f}"] = characterise(H, inc)

    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
