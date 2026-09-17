#!/usr/bin/env python
"""VERIFIER Phase 1 supplement:
 (a) exact DC gain H[0,0] -- the docstring claims softmax keeps it at 1.0;
 (b) true-Gaussian control under REPLICATE padding (their 67% claim);
 (c) the same bank measured at the ACTUAL decoder feature sizes (64/32/16),
     not only at 256 -- PAFB runs on x resized to the decoder scale.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter")
from spatial_lowpass.pooling_pyramid import AdjustablePoolingLowPass, pool_levels_for  # noqa: E402
from spatial_lowpass.pyramid import SpatialLowPassPyramid  # noqa: E402

torch.manual_seed(7)
NREAL = 64


def noise_for(size, seed=7):
    return np.random.default_rng(seed).standard_normal(
        (NREAL, size, size)).astype(np.float64)


def identify(fn, noise):
    X = np.fft.fft2(noise, axes=(-2, -1))
    Y = np.fft.fft2(fn(noise), axes=(-2, -1))
    H = np.mean(Y * np.conj(X), axis=0) / np.mean(np.abs(X) ** 2, axis=0)
    coh = np.mean(np.abs(H[None] * X) ** 2)
    tot = np.mean(np.abs(Y) ** 2)
    return H, float(1.0 - coh / tot)


def wrap(m):
    def f(noise):
        t = torch.from_numpy(noise).float().unsqueeze(1)
        with torch.no_grad():
            return m(t).squeeze(1).double().numpy()
    return f


def fit_sigma(H, size):
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    mag = np.abs(H)
    grid = np.arange(0.05, 60.0, 0.05)
    best, bs = 1e9, 0.0
    for s in grid:
        v = float(np.sqrt(np.mean(
            (mag - np.exp(-2 * np.pi ** 2 * s ** 2 * r ** 2)) ** 2)))
        if v < best:
            best, bs = v, s
    return float(bs), float(best)


out = {}

# ---- (a) exact DC gain across the sweep, at 256 -----------------------
n256 = noise_for(256)
adj = AdjustablePoolingLowPass(1, num_pool_levels=4, variant="blur2",
                               fine_blurs=2, padding_mode="replicate").eval()
dc = {}
for c in np.arange(0.0, 7.0 + 1e-9, 1.0):
    H, _ = identify(wrap(lambda t, c=float(c): adj(t, c)[0]), n256)
    dc[f"{c:.1f}"] = {"H_at_DC_exact": round(float(np.abs(H[0, 0])), 8),
                      "weights_sum": round(float(
                          adj.blend_weights(float(c)).sum()), 8)}
out["exact_dc_gain_replicate_256"] = dc

dcc = {}
adjc = AdjustablePoolingLowPass(1, num_pool_levels=4, variant="blur2",
                                fine_blurs=2, padding_mode="circular").eval()
for c in np.arange(0.0, 7.0 + 1e-9, 1.0):
    H, _ = identify(wrap(lambda t, c=float(c): adjc(t, c)[0]), n256)
    dcc[f"{c:.1f}"] = round(float(np.abs(H[0, 0])), 8)
out["exact_dc_gain_circular_256"] = dcc

# ---- (b) true Gaussian under REPLICATE padding ------------------------
def gauss(sig, mode):
    rad = int(np.ceil(3 * sig))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-xs ** 2 / (2 * sig ** 2)); k /= k.sum()
    kt = torch.from_numpy(k).float()

    def f(t):
        t = F.pad(t, (rad, rad, 0, 0), mode=mode)
        t = F.conv2d(t, kt.view(1, 1, 1, -1))
        t = F.pad(t, (0, 0, rad, rad), mode=mode)
        return F.conv2d(t, kt.view(1, 1, -1, 1))
    return f

g = {}
for sig in (2.0, 4.0, 8.0, 16.0):
    for mode in ("replicate", "circular"):
        H, inc = identify(wrap(gauss(sig, mode)), n256)
        g[f"sigma{sig}_{mode}"] = round(100 * inc, 4)
out["true_gaussian_incoherent_pct_256"] = g

pyr_r = SpatialLowPassPyramid(1, 5, padding_mode="replicate").eval()
pr = {}
for k in range(5):
    H, inc = identify(wrap(lambda t, k=k: pyr_r(t)[k]), n256)
    pr[f"level_{k}"] = round(100 * inc, 4)
out["pyramid_incoherent_pct_replicate_256"] = pr

# ---- (c) the bank at REAL decoder feature sizes -----------------------
sizes = {}
for size in (64, 32, 16):
    nz = noise_for(size, seed=11)
    pooled = min(4, pool_levels_for(size, 4))
    rec = {"pool_levels_for_recommends": pool_levels_for(size, 4),
           "pooled_used_if_feat_size_passed": pooled,
           "pooled_used_if_feat_size_None": 4, "sweeps": {}}
    for tag, npl in (("feat_size_None_4pool", 4),
                     ("feat_size_given", pooled)):
        m = AdjustablePoolingLowPass(1, num_pool_levels=npl, variant="blur2",
                                     fine_blurs=2,
                                     padding_mode="replicate").eval()
        nb = m.num_levels
        rows = {}
        for c in np.arange(0.0, nb - 1 + 1e-9, 1.0):
            H, inc = identify(wrap(lambda t, c=float(c): m(t, c)[0]), nz)
            s, res = fit_sigma(H, size)
            rows[f"{c:.1f}"] = {"sigma": round(s, 3),
                                "fitres": round(res, 5),
                                "incoh_pct": round(100 * inc, 3),
                                "H_DC": round(float(np.abs(H[0, 0])), 6)}
        rec["sweeps"][tag] = {"num_branches": nb, "rows": rows}
    sizes[str(size)] = rec
out["at_decoder_feature_sizes_replicate"] = sizes

print(json.dumps(out, indent=1))
