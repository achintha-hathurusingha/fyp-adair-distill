"""MAG block: bounded gradient-energy gate, a normalisation-free NAFBlock replacement.

reports/magnet/STATE_2026-09-29.md. Candidate core block of a new NPU-native backbone
("MAG-Net"). Both reviews (2026-09-29) showed the block does NOT compute a true monogenic
signal (a 3-tap difference is a Riesz transform only for an isotropic, even, octave-narrow
band), so it is described by what it computes: a gate driven by the local GRADIENT ENERGY
and the smoothed double-angle ORIENTATION field of a learned zero-mean band.

    u  = 1x1(norm1(x));  e = zero-mean depthwise kxk(u)
    r1 = Dx e, r2 = Dy e                       (fixed 3-tap central differences)
    E  = B*(e^2 + r1^2 + r2^2);  O = B*(r1^2 - r2^2, 2 r1 r2)   (B = fixed 5x5 binomial)
    g  = 2*sigmoid(a*E + b*O1 + c*O2 + Mix(E))  (zero-init -> g = 1)
    y  = (g*e) * sigmoid(1x1(GAP(E)))          (bounded channel attention on ENERGY: a
                                                zero-mean band pools to ~0, which starved SCA)
    x  + beta * 1x1(y);  FFN: 1x1a(z) * sigmoid(1x1b(z)) -> 1x1, + gamma   (z = norm2(.))

Every factor is bounded, so the branch grows ~linearly with input scale (NAFBlock without a
norm is ~degree 8: SimpleGate x SCA x SimpleGate). Graph ops: Conv, Mul, Add, Sub, Sigmoid,
GlobalAveragePool -- no LayerNorm, no Div/Sqrt, no Slice.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.norms import build_norm


def _dw_const(c: int, k2d) -> torch.Tensor:
    w = torch.tensor(k2d, dtype=torch.float32)
    return w.expand(c, 1, *w.shape).clone()


_B5 = [1.0, 4.0, 6.0, 4.0, 1.0]


class MAGBlock(nn.Module):
    def __init__(self, c: int, k: int = 5, norm_type: str = "affine",
                 clamp_bound: float | None = None,
                 deep_clamp_bound: float | None = None) -> None:
        super().__init__()
        self.c, self.k = c, k
        self.norm1 = build_norm(norm_type, c, clamp_bound=clamp_bound,
                                deep_clamp_bound=deep_clamp_bound)
        self.norm2 = build_norm(norm_type, c, clamp_bound=clamp_bound,
                                deep_clamp_bound=deep_clamp_bound)
        self.conv1 = nn.Conv2d(c, c, 1)
        self.even = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.register_buffer("rx", _dw_const(c, [[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]]))
        self.register_buffer("ry", _dw_const(c, [[0, -0.5, 0], [0, 0, 0], [0, 0.5, 0]]))
        b = torch.tensor(_B5)
        self.register_buffer("blur", _dw_const(c, (torch.outer(b, b) / 256.0).tolist()))
        self.gE = nn.Conv2d(c, c, 1, groups=c)
        self.gO1 = nn.Conv2d(c, c, 1, groups=c, bias=False)
        self.gO2 = nn.Conv2d(c, c, 1, groups=c, bias=False)
        self.mix = nn.Conv2d(c, c, 1, bias=False)
        for m in (self.gE, self.gO1, self.gO2, self.mix):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.gE.bias)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv3 = nn.Conv2d(c, c, 1)
        self.conv4a = nn.Conv2d(c, c, 1)
        self.conv4b = nn.Conv2d(c, c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.deploy = False

    def _even_weight(self) -> torch.Tensor:
        w = self.even.weight
        return w if self.deploy else w - w.mean(dim=(2, 3), keepdim=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        c = self.c
        u = self.conv1(self.norm1(inp))
        e = F.conv2d(u, self._even_weight(), self.even.bias, padding=self.k // 2, groups=c)
        r1 = F.conv2d(e, self.rx, padding=1, groups=c)
        r2 = F.conv2d(e, self.ry, padding=1, groups=c)
        s1, s2 = r1 * r1, r2 * r2
        E = F.conv2d(e * e + s1 + s2, self.blur, padding=2, groups=c)
        O1 = F.conv2d(s1 - s2, self.blur, padding=2, groups=c)
        O2 = F.conv2d(2.0 * r1 * r2, self.blur, padding=2, groups=c)
        g = 2.0 * torch.sigmoid(self.gE(E) + self.gO1(O1) + self.gO2(O2) + self.mix(E))
        y = (g * e) * torch.sigmoid(self.sca(E))
        y = inp + self.beta * self.conv3(y)
        z = self.norm2(y)
        return y + self.gamma * self.conv5(self.conv4a(z) * torch.sigmoid(self.conv4b(z)))

    def to_deploy(self) -> "MAGBlock":
        """Fold the zero-mean constraint into the stored weight (the exported form)."""
        with torch.no_grad():
            self.even.weight.copy_(self._even_weight())
        self.deploy = True
        return self
