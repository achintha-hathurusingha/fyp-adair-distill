"""Field + Layer network (FL-Net, v1: THEORY.md rules 1-4 and 6) -- an all-in-one restorer that INVERTS a formation model
instead of painting pixels. reports/field_layer/STATE_2026-09-29.md (reviews 4/6 + 4/6).

    I = t (.) J + b + L (+ n)        ->        J = a (.) (I - L_hat) + c

  * shared encoder: 4 levels of BGBlocks (below) down to 1/16 resolution;
  * FIELD head at 1/16: reads the bottleneck + a global-context term, predicts per-RGB-channel
    a in [a_min, a_max] (contrast / 1/t; a < 1 allowed = shrinkage) and c in [-c_max, c_max]
    (airlight / DC), upsampled x16 with a FIXED bilinear -- the smooth photometric part
    (haze, low light, colour cast, veils);
  * LAYER head: decoder to full resolution, bounded output L_hat in [-L_max, L_max], then a HARD
    high-pass projection L_hat - Up16(AvgPool16(L_hat)) so it cannot take over the field's
    low-frequency job (the c-vs-low-frequency-L ambiguity, theory review) -- the local structural
    part (rain, snow, noise, blur correction);
  * output J = a (.) (I - L_hat) + c. At init every head is zero -> a = 1, c = 0, L_hat = 0 -> J = I.

STATIC GRAPH: both heads always run; the degradation is expressed only by the VALUES of a, c, L_hat.
Ops: Conv, depthwise Conv (k=7), Mul, Add, Sub, Sigmoid, Clip, AveragePool, GlobalAveragePool,
Resize (fixed x16 bilinear), DepthToSpace, Pad. No LayerNorm, no Div/Sqrt, no attention, no FFT.

BGBlock ("bounded gated depthwise" block, not a NAFBlock):
    n  = clip8(affine(x));  y = DW7(1x1(n)) * sigmoid(1x1(n));  x = x + beta * 1x1(y)
    z  = clip8(affine(x));  x = x + gamma * 1x1( 1x1(z) * sigmoid(1x1(z)) )
Every multiplicative factor is sigmoid-bounded (linear growth, cf. the degree-8 NAFBlock) and the
inputs are clipped; beta/gamma are zero-initialised (identity blocks at init).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.models.norms import build_norm


class BGBlock(nn.Module):
    def __init__(self, c: int, k: int = 7, clamp_bound: float = 8.0,
                 norm_type: str = "affine_clamp") -> None:
        super().__init__()
        self.norm1 = build_norm(norm_type, c, clamp_bound=clamp_bound)
        self.v = nn.Conv2d(c, c, 1)
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.g = nn.Conv2d(c, c, 1)
        self.o = nn.Conv2d(c, c, 1)
        self.norm2 = build_norm(norm_type, c, clamp_bound=clamp_bound)
        self.fa = nn.Conv2d(c, c, 1)
        self.fg = nn.Conv2d(c, c, 1)
        self.fo = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.norm1(x)
        x = x + self.beta * self.o(self.dw(self.v(n)) * torch.sigmoid(self.g(n)))
        z = self.norm2(x)
        return x + self.gamma * self.fo(self.fa(z) * torch.sigmoid(self.fg(z)))


_S_INV = [-0.0071427, 0.0416297, -0.2426407, 1.4142136, -0.2426407, 0.0416297, -0.0071427]
"""Separable 7-tap inverse of S = D U at 1/16 (THEORY.md L2: s^-1[k] = sqrt2 * rho^|k|,
rho = 2*sqrt2 - 3; 0.19 % error). U S^-1 D is the exact low-pass projector onto the field space."""


def _pow16(u: torch.Tensor) -> torch.Tensor:
    """u^16 by four squarings (Mul only; no Exp/Pow on the NPU)."""
    for _ in range(4):
        u = u * u
    return u


class FieldLayerNet(nn.Module):
    FIELD = 16                      # field resolution factor (heads meet at 1/16)

    def __init__(self, img_channels: int = 3, width: int = 24,
                 enc_blk_nums: list[int] | None = None, middle_blk_num: int = 8,
                 dec_blk_nums: list[int] | None = None, *, k: int = 7,
                 a_min: float = 0.25, a_max: float = 4.0, d_max: float = 1.0,
                 l_max: float = 1.0, bank: int = 4, field_blocks: int = 2,
                 clamp_bound: float = 8.0, deep_norm: str | None = None,
                 deep_from_level: int = 2, **_ignored) -> None:
        super().__init__()
        enc_blk_nums = list(enc_blk_nums or [2, 2, 4, 6])
        dec_blk_nums = list(dec_blk_nums or [2, 2, 2, 2])
        if len(enc_blk_nums) != 4 or len(dec_blk_nums) != 4:
            raise ValueError("FieldLayerNet needs 4 encoder and 4 decoder stages (bottleneck at 1/16)")
        C = img_channels
        self.img_channels, self.bank = C, bank
        self.a_min, self.a_max, self.d_max, self.l_max = a_min, a_max, d_max, l_max
        # log-gain a = (1 + z/16)^16 on clipped z (THEORY.md rule 1): a = 1 exactly at z = 0
        self.z_min = 16.0 * (a_min ** (1 / 16) - 1.0)
        self.z_max = 16.0 * (a_max ** (1 / 16) - 1.0)
        # FL-V2 (fl_v1_progress.md diagnosis): norm-free BGBlocks grew their activations (clamp engagement
        # 8 -> 52 %) and clipped the decoder. deep_norm puts a real norm in the LOW-resolution stages only
        # (level >= deep_from_level, i.e. 1/4..1/16 by default), where it is nearly free on the NPU; the
        # full-resolution stages keep affine+clip. deep_norm=None reproduces FL-V1 exactly.
        def blk(ch: int, level: int) -> BGBlock:
            nt = deep_norm if (deep_norm and level >= deep_from_level) else "affine_clamp"
            return BGBlock(ch, k=k, clamp_bound=clamp_bound, norm_type=nt)

        self.intro = nn.Conv2d(C, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        ch = width
        for lvl, n in enumerate(enc_blk_nums):
            self.encoders.append(nn.Sequential(*[blk(ch, lvl) for _ in range(n)]))
            self.downs.append(nn.Conv2d(ch, 2 * ch, 2, stride=2))
            ch *= 2
        self.middle_blks = nn.Sequential(*[blk(ch, 4) for _ in range(middle_blk_num)])

        # FIELD head at 1/16 -> K tent-indexed (gain, offset) pairs per RGB channel
        fc = ch // 4
        self.f_in = nn.Conv2d(ch + C, fc, 1)
        self.f_blocks = nn.Sequential(*[blk(fc, 4) for _ in range(field_blocks)])
        self.f_global = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(fc, fc, 1))
        self.f_z = nn.ModuleList([nn.Conv2d(fc, C, 1) for _ in range(bank)])
        self.f_d = nn.ModuleList([nn.Conv2d(fc, C, 1) for _ in range(bank)])
        for m in list(self.f_z) + list(self.f_d):          # z = 0 (a = 1), d = 0 at init
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # learned guidance g = Clip(1x1(I)) initialised to luminance (tent weights, THEORY.md rule 6)
        self.guide = nn.Conv2d(C, 1, 1)
        with torch.no_grad():
            self.guide.weight.copy_(torch.tensor([0.299, 0.587, 0.114])[:C].view(1, C, 1, 1))
            self.guide.bias.zero_()

        # LAYER head
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        for j, n in enumerate(dec_blk_nums):
            self.ups.append(nn.Sequential(nn.Conv2d(ch, 2 * ch, 1, bias=False), nn.PixelShuffle(2)))
            ch //= 2
            self.decoders.append(nn.Sequential(*[blk(ch, 3 - j) for _ in range(n)]))
        self.l_out = nn.Conv2d(ch, C, 3, padding=1)
        nn.init.zeros_(self.l_out.weight); nn.init.zeros_(self.l_out.bias)   # L_hat = 0 at init
        t = torch.tensor(_S_INV)
        self.register_buffer("s_inv_h", t.view(1, 1, 1, 7).expand(C, 1, 1, 7).clone())
        self.register_buffer("s_inv_v", t.view(1, 1, 7, 1).expand(C, 1, 7, 1).clone())
        self.last_fields: dict[str, torch.Tensor] | None = None

    def _up(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=self.FIELD, mode="bilinear", align_corners=False)

    def _lowpass(self, x: torch.Tensor) -> torch.Tensor:
        """Exact projector U S^-1 D onto the 1/16 bilinear field space (L2)."""
        y = F.avg_pool2d(x, self.FIELD)
        C = self.img_channels
        y = F.conv2d(F.pad(y, (3, 3, 0, 0), mode="replicate"), self.s_inv_h, groups=C)
        y = F.conv2d(F.pad(y, (0, 0, 3, 3), mode="replicate"), self.s_inv_v, groups=C)
        return self._up(y)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        P = self.FIELD
        ph, pw = (-h) % P, (-w) % P
        x_in = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp

        x = self.intro(x_in)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x); skips.append(x); x = down(x)
        x = self.middle_blks(x)                                   # 1/16

        # field head: K (gain, offset) pairs at 1/16, tent-blended at full resolution
        thumb = F.avg_pool2d(x_in, P)
        mu = self._up(thumb)                                      # fixed mean pivot  U D I
        f = self.f_blocks(self.f_in(torch.cat([x, thumb], dim=1)))
        f = f + self.f_global(f)
        g = torch.clamp(self.guide(x_in), 0.0, 1.0) * (self.bank - 1)
        a_bar, d_bar = 0.0, 0.0
        for kk in range(self.bank):
            t = g - float(kk)
            wk = torch.relu(1.0 - (torch.relu(t) + torch.relu(-1.0 * t)))   # tent, partition of unity
            z = torch.clamp(self.f_z[kk](f), self.z_min, self.z_max)
            a_k = _pow16(1.0 + z * (1.0 / 16.0))
            d_k = self.d_max * (2.0 * torch.sigmoid(self.f_d[kk](f)) - 1.0)
            a_bar = a_bar + wk * self._up(a_k)
            d_bar = d_bar + wk * self._up(d_k)

        # layer head, with the exact high-pass projection
        y = x
        for dec, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            y = dec(up(y) + skip)
        L = self.l_max * (2.0 * torch.sigmoid(self.l_out(y)) - 1.0)
        L = L - self._lowpass(L)

        out = mu + d_bar + a_bar * (x_in - L - mu)                # pivot form (THEORY.md rule 2)
        if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            self.last_fields = {"a": a_bar.detach(), "d": d_bar.detach(), "L": L.detach()}
        return out[:, :, :h, :w]


class StudentV3FL(nn.Module):
    """Arm B of the FL ablation (reports/field_layer/fl_v1_progress.md): the S11 StudentV3 BODY with the FL-V1
    field + layer HEAD. Isolates the decomposition head from the new BGBlocks (FL-V1 = BG body + FL head, S11 =
    StudentV3 body + direct head). The body's own `ending` output is ignored: the head reads the bottleneck (after
    mid_strip) and the last decoder features (the input of `ending`) through hooks, and composes
    J = mu + d + a * (I - L_hat - mu) exactly as FieldLayerNet does. `encoders` / `middle_blks` are aliased so the
    trainer's activation stats and bottleneck feature-KD hook work unchanged."""
    FIELD = 16

    def __init__(self, img_channels: int = 3, *, a_min: float = 0.25, a_max: float = 4.0, d_max: float = 1.0,
                 l_max: float = 1.0, bank: int = 4, field_blocks: int = 2, **sv3_cfg) -> None:
        super().__init__()
        from src.models.student_v3 import StudentV3
        self.body = StudentV3(img_channels=img_channels, **sv3_cfg)
        width = int(sv3_cfg.get("width", 32)); n_enc = len(sv3_cfg.get("enc_blk_nums") or [2, 2, 4, 8])
        if n_enc != 4:
            raise ValueError("StudentV3FL needs a 4-stage body (bottleneck at 1/16)")
        ch, C = width * 2 ** n_enc, img_channels
        self.img_channels, self.bank = C, bank
        self.a_min, self.a_max, self.d_max, self.l_max = a_min, a_max, d_max, l_max
        self.z_min, self.z_max = 16.0 * (a_min ** (1 / 16) - 1.0), 16.0 * (a_max ** (1 / 16) - 1.0)
        fc = ch // 4
        self.f_in = nn.Conv2d(ch + C, fc, 1)
        self.f_blocks = nn.Sequential(*[BGBlock(fc) for _ in range(field_blocks)])
        self.f_global = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(fc, fc, 1))
        self.f_z = nn.ModuleList([nn.Conv2d(fc, C, 1) for _ in range(bank)])
        self.f_d = nn.ModuleList([nn.Conv2d(fc, C, 1) for _ in range(bank)])
        for m in list(self.f_z) + list(self.f_d):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.guide = nn.Conv2d(C, 1, 1)
        with torch.no_grad():
            self.guide.weight.copy_(torch.tensor([0.299, 0.587, 0.114])[:C].view(1, C, 1, 1)); self.guide.bias.zero_()
        self.l_out = nn.Conv2d(width, C, 3, padding=1)
        nn.init.zeros_(self.l_out.weight); nn.init.zeros_(self.l_out.bias)
        t = torch.tensor(_S_INV)
        self.register_buffer("s_inv_h", t.view(1, 1, 1, 7).expand(C, 1, 1, 7).clone())
        self.register_buffer("s_inv_v", t.view(1, 1, 7, 1).expand(C, 1, 7, 1).clone())
        self._cap: dict[str, torch.Tensor] = {}
        mid = self.body.mid_strip if self.body.mid_strip is not None else self.body.middle_blks
        mid.register_forward_hook(lambda _m, _i, o: self._cap.__setitem__("mid", o))
        self.body.ending.register_forward_pre_hook(lambda _m, i: self._cap.__setitem__("dec", i[0]))
        self.last_fields: dict[str, torch.Tensor] | None = None

    @property
    def encoders(self):
        return self.body.encoders

    @property
    def middle_blks(self):
        return self.body.middle_blks

    _up = FieldLayerNet._up
    _lowpass = FieldLayerNet._lowpass

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        P = self.FIELD
        ph, pw = (-h) % P, (-w) % P
        x_in = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp
        self._cap.clear()
        self.body(x_in)
        x, y = self._cap["mid"], self._cap["dec"]
        thumb = F.avg_pool2d(x_in, P)
        mu = self._up(thumb)
        f = self.f_blocks(self.f_in(torch.cat([x, thumb], dim=1)))
        f = f + self.f_global(f)
        g = torch.clamp(self.guide(x_in), 0.0, 1.0) * (self.bank - 1)
        a_bar, d_bar = 0.0, 0.0
        for kk in range(self.bank):
            t = g - float(kk)
            wk = torch.relu(1.0 - (torch.relu(t) + torch.relu(-1.0 * t)))
            z = torch.clamp(self.f_z[kk](f), self.z_min, self.z_max)
            a_bar = a_bar + wk * self._up(_pow16(1.0 + z * (1.0 / 16.0)))
            d_bar = d_bar + wk * self._up(self.d_max * (2.0 * torch.sigmoid(self.f_d[kk](f)) - 1.0))
        L = self.l_max * (2.0 * torch.sigmoid(self.l_out(y)) - 1.0)
        L = L - self._lowpass(L)
        out = mu + d_bar + a_bar * (x_in - L - mu)
        if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            self.last_fields = {"a": a_bar.detach(), "d": d_bar.detach(), "L": L.detach()}
        return out[:, :, :h, :w]
