"""Per-path teacher-forced targets for FOLD-Net ("Algorithm 1-lite", THEORY.md s.6 / P6a), GPU-cheap closed form.

Given the input I and the teacher output J_T (per channel, pivot form mu = U D I):
  1. smooth:     I~ = G_s (I - mu),  J~ = G_s (J_T - mu)                      (s = 2)
  2. node moments over the bilinear support (32x32 box, stride 16, centred on the field nodes):
                 v_I, v_J, c_IJ
  3. Frisch bracket (THEORY L3), ridge lam toward a = 1:
                 a_r = (c_IJ + lam) / (v_I + lam)       (restoration-direction fit, shrinkage-biased)
                 a_f = (v_J + lam) / (c_IJ + lam)       (forward fit, unbiased, blows up as rho -> 0)
                 A*  = Clip(Clip(1, min(a_r, a_f), max(a_r, a_f)), a_min, a_max)   least-amplifying gain in bracket
  4. completion: D* = S^-1 D(J_T - mu - U(A*) (I - mu));  d* = U D*;
                 L*  = P_hi[(I - mu) - (J_T - mu - d*) / a*]
  Consistency error of the lite completion (Theorem 2 is exact only with the M(A)^-1 solve): measured by
  `consistency()`; the residual goes into the layer target through the projection and is reported.
Cost: ~10 depthwise/pool ops + 1 Div per pixel on the teacher output already computed for response KD.

Losses (P6a, zero cross-path gradient at the targets):
  l_F = rho(mu + d + a (I - L* - mu) - J_T)       student FIELD, target layer
  l_L = rho(mu + d* + a* (I - L_hat - mu) - J_T)   target field, student LAYER
weight w(it) = w0 * max(0, 1 - it / T_anneal), added to the unchanged response/GT/feature/wavelet losses.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from arch import _S_INV

_P = 16


def _up(x):
    return F.interpolate(x, scale_factor=_P, mode="bilinear", align_corners=False)


def _gauss(x, s=2.0):
    r = int(3 * s)
    k = torch.exp(-torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2 / (2 * s * s)); k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def _node(x):
    """mean over the 32x32 support centred on each 1/16 node (approximates the tent weights U^T)."""
    return F.avg_pool2d(F.pad(x, (8, 8, 8, 8), mode="replicate"), 32, stride=16)


def _sinv(y):
    C = y.shape[1]
    t = torch.tensor(_S_INV, dtype=y.dtype, device=y.device)
    y = F.conv2d(F.pad(y, (3, 3, 0, 0), mode="replicate"), t.view(1, 1, 1, 7).expand(C, 1, 1, 7), groups=C)
    return F.conv2d(F.pad(y, (0, 0, 3, 3), mode="replicate"), t.view(1, 1, 7, 1).expand(C, 1, 7, 1), groups=C)


def p_lo(x):
    return _up(_sinv(F.avg_pool2d(x, _P)))


@torch.no_grad()
def fl_targets(I: torch.Tensor, JT: torch.Tensor, a_min: float = 0.25, a_max: float = 8.0,
               lam: float = 1e-4, sigma: float = 2.0) -> dict[str, torch.Tensor]:
    """I, J_T: (B, C, H, W), H, W multiples of 16. Returns full-res a*, d*, L* (L* in V_hi) and node A*, D*."""
    mu = _up(F.avg_pool2d(I, _P))
    Is, Js = _gauss(I - mu, sigma), _gauss(JT - mu, sigma)
    mI, mJ = _node(Is), _node(Js)
    vI = (_node(Is * Is) - mI * mI).clamp_min(0)
    vJ = (_node(Js * Js) - mJ * mJ).clamp_min(0)
    cIJ = _node(Is * Js) - mI * mJ
    a_r = (cIJ + lam) / (vI + lam)
    a_f = (vJ + lam) / (cIJ + lam).clamp_min(lam)          # cov <= 0 -> forward fit undefined -> a_f large
    lo, hi = torch.minimum(a_r, a_f), torch.maximum(a_r, a_f)
    A = torch.ones_like(lo).clamp(lo, hi).clamp(a_min, a_max)
    a = _up(A)
    D = _sinv(F.avg_pool2d(JT - mu - a * (I - mu), _P))
    d = _up(D)
    L_raw = (I - mu) - (JT - mu - d) / a
    L = L_raw - p_lo(L_raw)
    return {"a": a, "d": d, "L": L, "L_raw": L_raw, "A": A, "D": D, "mu": mu}


def consistency(I, JT, t) -> dict[str, float]:
    """recomposition error with the projected layer target; block-mean energy the projection removed."""
    rec = t["mu"] + t["d"] + t["a"] * (I - t["L"] - t["mu"])
    mse = F.mse_loss(rec, JT).item()
    lo = (t["L_raw"] - t["L"]).pow(2).mean().item() / max(t["L_raw"].pow(2).mean().item(), 1e-12)
    return {"recompose_psnr": 10 * torch.log10(torch.tensor(1.0 / max(mse, 1e-12))).item(), "lowpass_frac_of_L": lo}


def charb(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps).mean()


def per_path_losses(paths: dict[str, torch.Tensor], JT: torch.Tensor, t: dict[str, torch.Tensor]):
    """paths = FOLDNet.paths (non-detached a, d, L, mu, x at padded size); JT, t at the same size."""
    x, mu = paths["x"], paths["mu"]
    l_f = charb(mu + paths["d"] + paths["a"] * (x - t["L"] - mu) - JT)
    l_l = charb(t["mu"] + t["d"] + t["a"] * (x - paths["L"] - t["mu"]) - JT)
    return l_f, l_l


def anneal(it: int, w0: float = 0.5, t_anneal: int = 20000) -> float:
    return w0 * max(0.0, 1.0 - it / t_anneal)
