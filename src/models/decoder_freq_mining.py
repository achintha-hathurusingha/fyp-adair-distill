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
            # CHANNEL-major: band b of channel c is at index c*B + b, so stride by B.
            # A band-major write (b*C:(b+1)*C) gave every channel B identical copies
            # of ONE band -- rank-1 per channel, and the oriented prior never applied.
            weight[b::B, 0] = k


class DecoderFreqMiningGate(nn.Module):
    """Frequency mining + modulation for one decoder stage, via identity (*).

    forward(x): band-filter x with the static bank; read the per-channel band
    POWER spectrum (conv->square->pool, the frequency signal); mine per-band
    gains from that spectrum; modulate and merge the gated bands; residual-add.
    """

    def __init__(self, channels: int, bands: int = 4, kernel: int = 7,
                 reduction: int = 4, oriented_init: bool = True,
                 dfc_head: bool = True, basis_bank: bool = False,
                 n_atoms: int = 3) -> None:
        super().__init__()
        self.C, self.B = channels, bands
        red = max((bands * channels) // reduction, 8)

        if basis_bank:
            # V2: learned coefficients over a FIXED oriented basis -- orientation
            # cannot drift (see OrientedBasisBank docstring for the measurement
            # that motivated it).
            self.bank = OrientedBasisBank(channels, bands, kernel, n_atoms)
        else:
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
        # channel-major: reshape (n, C*B) as (n, C, B) and average over CHANNELS, not
        # bands. The old (n, B, C) view mixed the two axes.
        p = F.adaptive_avg_pool2d(b * b, 1).view(x.shape[0], self.C, self.B)
        return p.mean(dim=1)                                  # (n, B)

    def fuse(self) -> "DecoderFreqMiningGate":
        """Fuse a basis-parameterised bank into a plain conv, in place."""
        if isinstance(self.bank, OrientedBasisBank):
            self.bank = self.bank.fuse()
        return self

    def pop_dfc(self) -> torch.Tensor | None:
        d, self._last_dfc = self._last_dfc, None
        return d


# ---------------------------------------------------------------------------
# V2 additions: fixed-basis bank + computable DFC target
# ---------------------------------------------------------------------------

def build_oriented_basis(B: int, K: int, n_atoms: int = 3) -> torch.Tensor:
    """Fixed, non-learnable basis of shape (B, n_atoms, K, K).

    Band 0 spans isotropic low-pass (Gaussians at 3 scales). Band b>0 spans
    functions ALL oriented at angle theta_b = (b-1)*pi/(B-1): the first and
    second directional derivative of a Gaussian along theta_b, at two scales.

    Because every atom of band b is oriented at theta_b, ANY learned combination
    stays oriented at theta_b -- orientation is preserved by construction, not by
    a penalty or a gradient mask. This is the DCFNet / structured-receptive-field
    construction (learn coefficients over a fixed dictionary), which also
    regularises the filter by truncating the expansion.
    """
    r = K // 2
    ys, xs = torch.meshgrid(torch.arange(-r, r + 1).float(),
                            torch.arange(-r, r + 1).float(), indexing="ij")
    def gauss(sig):
        g = torch.exp(-(xs ** 2 + ys ** 2) / (2 * sig ** 2))
        return g / g.sum()
    base = max(K / 4.0, 0.8)
    out = torch.zeros(B, n_atoms, K, K)
    for b in range(B):
        if b == 0:
            for j, m in enumerate((1.0, 1.6, 0.65)[:n_atoms]):
                out[b, j] = gauss(base * m)
        else:
            theta = (b - 1) * math.pi / max(B - 1, 1)
            d = xs * math.cos(theta) + ys * math.sin(theta)
            atoms = []
            for m in (1.0, 1.6):
                g = torch.exp(-(xs ** 2 + ys ** 2) / (2 * (base * m) ** 2))
                k1 = -d * g                       # 1st directional derivative
                atoms.append(k1)
                if len(atoms) >= n_atoms:
                    break
            if len(atoms) < n_atoms:
                g = torch.exp(-(xs ** 2 + ys ** 2) / (2 * base ** 2))
                k2 = (d ** 2 - base ** 2) * g     # 2nd directional derivative
                atoms.append(k2)
            for j, a in enumerate(atoms[:n_atoms]):
                a = a - a.mean()                  # zero-mean => genuine band-pass
                n = a.abs().sum()
                out[b, j] = a / n if n > 0 else a
    return out


class OrientedBasisBank(nn.Module):
    """Depthwise band bank whose filters are LEARNED COEFFICIENTS over a fixed
    oriented basis (DCFNet-style), so the oriented geometry cannot drift.

    Diagnosis that motivated this: in the free-weight bank, cosine similarity
    between the trained filters and their oriented initialisation fell to
    0.05-0.39 -- training washed the orientation out, losing exactly the
    geometry the P1.0 oracle valued at +0.85 dB.

    At eval/export `coeff` and `basis` are both constants, so the expansion
    constant-folds into a single depthwise Conv weight: the deployed graph is
    identical to the free-weight bank.
    """

    def __init__(self, channels: int, bands: int, kernel: int,
                 n_atoms: int = 3) -> None:
        super().__init__()
        self.C, self.B, self.K = channels, bands, kernel
        self.register_buffer("basis", build_oriented_basis(bands, kernel, n_atoms))
        # init on the primary atom of each band -> matches the v1 oriented init
        coeff = torch.zeros(bands, channels, n_atoms)
        coeff[:, :, 0] = 1.0
        self.coeff = nn.Parameter(coeff)
        # registered (non-persistent) so the materialised kernel exports as an
        # ONNX *initializer* rather than a Constant node; persistent=False keeps
        # it out of state_dict so checkpoints are unaffected.
        self.register_buffer("_wcache", None, persistent=False)

    def weight(self) -> torch.Tensor:
        w = torch.einsum("bcj,bjkl->bckl", self.coeff, self.basis)
        return w.reshape(self.B * self.C, 1, self.K, self.K)

    def train(self, mode: bool = True):
        """Materialise the expanded kernel when leaving training mode.

        The basis expansion is an einsum, which does NOT constant-fold during
        ONNX export (measured: it emits Einsum/Constant, UNKNOWN on qnn/tflite/
        tensorrt). Collapsing it to a plain weight tensor at eval time keeps the
        exported graph a single depthwise Conv -- identical to the free-weight
        bank -- so the basis parameterisation costs nothing at deploy.
        """
        super().train(mode)
        if mode:
            self._wcache = None
        else:
            with torch.no_grad():
                self._wcache = self.weight().detach()
        return self

    def fuse(self) -> nn.Conv2d:
        """Collapse the basis expansion into a plain depthwise Conv2d.

        The expansion is linear, so this is exact (verified to 0.0 max diff).
        Required for deployment: a traced buffer used as a conv weight emits an
        ONNX *Constant* node (measured), which is UNKNOWN on qnn/tflite/tensorrt,
        whereas an nn.Conv2d's Parameter becomes an initializer. Same structural
        reparameterisation convention as the S3.2 reparam block.
        """
        conv = nn.Conv2d(self.C, self.B * self.C, self.K,
                         padding=self.K // 2, groups=self.C, bias=False)
        with torch.no_grad():
            conv.weight.copy_(self.weight())
        return conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # NB: the device/dtype comparison is a python-level bool evaluated once at
        # trace time, so it emits no graph op. Using the cached tensor directly
        # (no .to()) avoids an ONNX Cast/Constant node.
        if (not self.training and self._wcache is not None
                and self._wcache.device == x.device and self._wcache.dtype == x.dtype):
            w = self._wcache
        else:
            w = self.weight()
        return F.conv2d(x, w, padding=self.K // 2, groups=self.C)


@torch.no_grad()
def dfc_target(degraded: torch.Tensor, clean: torch.Tensor,
               bands: int = 4, kernel: int = 7) -> torch.Tensor:
    """Degradation Frequency Curve target, computed with the SAME Plancherel
    identity the block uses -- no teacher, no FFT.

    DFC_b = P_b(residual) / P_b(degraded), normalised over b, where
    P_b(.) = mean[(g_b * .)^2] and residual = degraded - clean. It answers
    "which frequency bands does this degradation actually occupy", which is
    exactly what the block's gains should be predicting.
    """
    n, c = degraded.shape[0], degraded.shape[1]
    basis = build_oriented_basis(bands, kernel, 1).to(degraded.device)  # (B,1,K,K)
    w = basis[:, 0].unsqueeze(1).repeat_interleave(c, 0)                # (B*c,1,K,K)
    res = degraded - clean
    def power(t):
        y = F.conv2d(t.repeat(1, bands, 1, 1), w, padding=kernel // 2, groups=bands * c)
        p = F.adaptive_avg_pool2d(y * y, 1).view(n, bands, c).mean(2)
        return p
    pr, pd = power(res), power(degraded)
    ratio = pr / (pd + 1e-8)
    return ratio / (ratio.sum(dim=1, keepdim=True) + 1e-8)


def fuse_freq_gates(model) -> int:
    """Fuse every DecoderFreqMiningGate in a model for export. Returns the count."""
    n = 0
    for m in model.modules():
        if isinstance(m, DecoderFreqMiningGate):
            m.fuse(); n += 1
    return n
