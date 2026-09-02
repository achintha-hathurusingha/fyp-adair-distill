"""Decoder Frequency-Mining Gate (DFMG) -- the project's novelty block.

An FFT-free, NPU-exportable frequency mining + modulation block, placed between
decoder stages, built on a first-principles identity rather than borrowed from a
frequency-restoration paper.

------------------------------------------------------------------------------
THE MATHEMATICAL FOUNDATION (derived and verified, not cited)
------------------------------------------------------------------------------
How can a plain spatial network produce a *frequency* signal without an FFT?

By Plancherel's theorem applied per band. Let 1_b be the indicator of frequency
band b and g_b = IFFT(1_b) the corresponding band-pass filter. Then the power of
image x inside band b is

    P_b(x) = (1/N) * sum_{f in b} |X(f)|^2  =  mean_pixels[ (g_b * x)^2 ].          (*)

The right-hand side is a DEPTHWISE CONVOLUTION, an ELEMENTWISE SQUARE, and a
GLOBAL AVERAGE POOL -- three ops a normal NN already has, none of them an FFT.
So conv->square->pool IS a per-band spectral-power estimator. Verified in
scripts/plancherel_verify.py: (*) holds to 1.97e-16 for the ideal g_b, and a
finite learnable k x k conv approximates the band power at correlation
0.86-0.997 across images (near-exact on high-frequency bands, improving with k).

Everything the frequency-restoration literature does with an FFT then becomes a
spatial computation:
  * frequency MINING (accentuate informative subbands per input) = gate each band
    by a function of the powers, a_b = sigmoid(MLP(P_1..P_B));
  * the Degradation Frequency Curve (S2.1) = P_b(residual) / P_b(degraded),
    computable with the same conv->square->pool, no teacher and no FFT;
  * frequency MODULATION (bidirectional low<->high) = the cross-band weights of a
    grouped 1x1 that merges the gated bands.

------------------------------------------------------------------------------
WHY THIS IS THE NOVELTY, AND WHERE IT SITS
------------------------------------------------------------------------------
* vs AdaIR AFLB (ICLR'25): AFLB mines subbands with torch.fft and modulates via
  MDTA attention -- neither exports (F7). DFMG reaches the same behaviour through
  identity (*): the "spectrum" is band power, computed by convolution.
* vs SFNet/FSNet (ICLR'23 / TPAMI'24, arXiv:2407.08950): they predict per-pixel
  dynamic kernels via F.unfold (19 export op types, dynamic-shape -> NPU CPU
  fallback). DFMG keeps a STATIC bank and mines only B per-band scalar gains
  read off the power spectrum -> 6 op types, all SUPPORTED.
* vs our own S0.4 (input-space, radial, global band gate, measured ~0): DFMG is
  decoder-FEATURE placed, ORIENTED-band, and gated on the POWER SPECTRUM the
  block itself computes (not raw pooled features), with an explicit DFC target.

DEPLOY. The bank is one static depthwise conv (reparameterizes to a single
k x k conv, S3.2). The dfc_head is training-only, dropped at eval/export. The
deployed path is Conv / GlobalAveragePool / Mul / Relu / Sigmoid / Add -- zero
UNKNOWN, zero CAUTION on qnn/tflite/tensorrt (Gate-G1).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _oriented_bandpass_init(weight: torch.Tensor, B: int, K: int) -> None:
    """Init a (B*C,1,K,K) depthwise bank as B oriented band-pass filters --
    the separable-oriented geometry dfc_geom.py measured at 98.3% degradation ID.
    Band 0 low-pass; bands 1..B-1 oriented zero-mean derivative-of-Gaussian at
    angles spanning [0, pi). These are the finite g_b of identity (*); training
    refines them past the ideal truncation.
    """
    BC = weight.shape[0]; C = BC // B; r = K // 2
    ys, xs = torch.meshgrid(torch.arange(-r, r + 1).float(),
                            torch.arange(-r, r + 1).float(), indexing="ij")
    sigma = max(K / 4.0, 0.8)
    g = torch.exp(-(xs ** 2 + ys ** 2) / (2 * sigma ** 2))
    with torch.no_grad():
        for b in range(B):
            if b == 0:
                k = g / g.sum()
            else:
                theta = (b - 1) * math.pi / max(B - 1, 1)
                d = xs * math.cos(theta) + ys * math.sin(theta)
                k = -d * g; k = k - k.mean()
                s = k.abs().sum()
                if s > 0:
                    k = k / s
            weight[b * C:(b + 1) * C, 0] = k


class DecoderFreqMiningGate(nn.Module):
    """Frequency mining + modulation for one decoder stage, via identity (*).

    forward(x): band-filter x with the static bank; read the per-channel band
    POWER spectrum (conv->square->pool, the frequency signal); mine per-band
    gains from that spectrum; modulate and merge the gated bands; residual-add.
    """

    def __init__(self, channels: int, bands: int = 4, kernel: int = 7,
                 reduction: int = 4, oriented_init: bool = True,
                 dfc_head: bool = True) -> None:
        super().__init__()
        self.C, self.B = channels, bands
        red = max((bands * channels) // reduction, 8)

        self.bank = nn.Conv2d(channels, bands * channels, kernel,
                              padding=kernel // 2, groups=channels, bias=False)
        if oriented_init:
            _oriented_bandpass_init(self.bank.weight, bands, kernel)

        # frequency MINING: gains read off the band-power spectrum.
        self.squeeze = nn.Conv2d(bands * channels, red, 1)
        self.excite = nn.Conv2d(red, bands * channels, 1)
        self.act = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()

        # MODULATE + merge (bidirectional low<->high lives in the cross-band 1x1).
        self.merge = nn.Conv2d(bands * channels, channels, 1, groups=channels,
                               bias=False)
        self.out = nn.Conv2d(channels, channels, 1)

        self.dfc_head = nn.Conv2d(bands * channels, bands, 1) if dfc_head else None
        self._last_dfc: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bands = self.bank(x)                                  # (n, B*C, H, W)
        power = F.adaptive_avg_pool2d(bands * bands, 1)       # Plancherel band power (*)
        a = self.gate(self.excite(self.act(self.squeeze(power))))  # (n, B*C, 1, 1)
        y = self.out(self.merge(bands * a))                  # mine -> modulate -> merge

        if self.dfc_head is not None and self.training:
            self._last_dfc = self.dfc_head(power).flatten(1).softmax(-1)
        else:
            self._last_dfc = None
        return x + y                                          # residual

    def band_power(self, x: torch.Tensor) -> torch.Tensor:
        """The frequency signal itself: per-band power via identity (*)."""
        b = self.bank(x)
        p = F.adaptive_avg_pool2d(b * b, 1).view(x.shape[0], self.B, self.C, 1, 1)
        return p.mean(dim=2).flatten(1)                       # (n, B)

    def pop_dfc(self) -> torch.Tensor | None:
        d, self._last_dfc = self._last_dfc, None
        return d
