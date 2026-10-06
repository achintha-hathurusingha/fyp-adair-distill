"""FOLD-Net (Field-Over-Layer Decomposition network) -- FL-V3 macro architecture.
Design, evidence and equations: reports/field_layer/v3/ARCH_DESIGN.md (prototype there; this is the
trainable copy, plus the per-path targets of reports/field_layer/v3/arch_targets.py).

    I = t (.) J + b + L        ->        J_hat = mu + d + a (.) (I - P_hi L_hat - mu)

Three parts with DISJOINT parameters after a shared encoder (THEORY P6 assumes disjoint paths):
  * shared ENCODER E0..E3 + MIDDLE at 1/16 (block-pluggable: block_factory(c, level));
  * LAYER path = U-Net decoder D0..D3 (+ oriented streak gates at the two full-res-most stages), bounded
    L_hat = Clip(Conv3x3(.)) and the exact high-pass projection P_hi = I - U S^-1 D (THEORY L2);
  * FIELD path at 1/16 ("field trunk"): reads a multi-scale readout [middle, AvgPool2(E3), AvgPool4(E2)] plus
    physical node statistics [thumbnail AvgPool16(I), dark channel on 16x16 patches 1 - MaxPool16(1 - min_c I)],
    its own blocks + a strip-pooling gate + a GLOBAL token (GAP and GMP of the trunk) that gives a per-image
    log-gain / offset (airlight, exposure, colour cast) added to the local node field. K = 2 luminance-guided
    fields (linear B-spline in g = Clip(1x1(I))); log-gain a = (1 + z/16)^16 on Clip(z) (a = 1 exactly at z = 0).
  * PACKED COMPOSE: every 1/16 quantity that reaches full resolution (a0, a1-a0, mu+d0, d1-d0, mu - P_lo L) goes
    through ONE Resize(x16) of 15 channels, then 8 elementwise full-res ops. (FL-V1: 4 tent fields, 9 Resizes,
    ~55 full-res elementwise ops.)
  * BAND-LIMITED GAIN GRADIENT (training only, forward value identical, removed at export):
        J = m + a (.) G_s X + sg(a) (.) (X - G_s X)
    so the gain receives d loss / d a = (G_s X) (.) r instead of X (.) r: the noise / rain residual that is
    correlated with X (THEORY Th.1(ii), P6(b) gain coupling) no longer rewards field shrinkage (a < 1).

Identity at init: every field/layer output conv is zero-init -> z = 0 (a = 1), d = 0, L_hat = 0 -> J_hat = I.
Static graph: both paths always run; no routing; input padded (reflect) to a multiple of 16, output cropped.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

_S_INV = [-0.0071427, 0.0416297, -0.2426407, 1.4142136, -0.2426407, 0.0416297, -0.0071427]


def _pow16(u: torch.Tensor) -> torch.Tensor:
    for _ in range(4):
        u = u * u
    return u


def _min3(x: torch.Tensor) -> torch.Tensor:
    """channel min via min(a, b) = a - relu(a - b) (no ReduceMin / Neg)."""
    r, g, b = torch.split(x, 1, dim=1)
    m = r - F.relu(r - g)
    return m - F.relu(m - b)


# ----------------------------------------------------------------------------------------------- block factories
def make_block_factory(kind: str = "naf", alternate_shift: bool = False, **kw) -> Callable[[int, int], nn.Module]:
    """kind: 'naf' (S11 NAFBlock + S11 norm policy) | 'haar' (HaarShrinkBlock, src/models/haar_shrink.py)
    | 'bg' (FL-V2 BGBlock, LayerNorm at level >= 2). alternate_shift (haar only): every other block analyses on
    the 1-pixel-shifted Haar grid (cycle spinning; the HSB-SHIFT proxy arm)."""
    if kind == "haar":
        from src.models.haar_shrink import HaarShrinkBlock
        count = [0]

        def haar(c: int, level: int) -> nn.Module:
            count[0] += 1
            return HaarShrinkBlock(c, level=level, **({"shift": count[0] % 2 == 0} if alternate_shift else {}), **kw)
        return haar
    if kind == "naf":
        from src.models.nafnet import NAFBlock

        def naf(c: int, level: int) -> nn.Module:
            nt = "affine_clamp" if level == 0 else ("layernorm2d_clamp" if level == 3 else "layernorm2d")
            return NAFBlock(c, norm_type=nt, clamp_bound=8.0, deep_clamp_bound=32.0)
        return naf
    if kind == "bg":
        from src.models.fieldlayer import BGBlock
        return lambda c, level: BGBlock(c, norm_type="layernorm2d" if level >= 2 else "affine_clamp")
    raise ValueError(f"unknown FOLD block {kind!r}; expected 'naf', 'haar' or 'bg'")


# ----------------------------------------------------------------------------------------------- model
class FOLDNet(nn.Module):
    FIELD = 16

    def __init__(self, img_channels: int = 3, width: int = 24, enc_blk_nums=(2, 2, 4, 8), middle_blk_num: int = 11,
                 dec_blk_nums=(2, 2, 2, 2), *, block: str = "naf", alternate_shift: bool = False,
                 block_factory: Callable[[int, int], nn.Module] | None = None,
                 field_width: int = 160, field_blocks: int = 3, bank: int = 2,
                 a_min: float = 0.25, a_max: float = 8.0, d_max: float = 1.0, l_max: float = 1.0,
                 readout: bool = True, phys_stats: bool = True, global_token: bool = True,
                 global_max: bool = True, field_strip: bool = True, streak_gates: bool = True,
                 blg_sigma: float = 2.0, **_ignored) -> None:
        super().__init__()
        if len(enc_blk_nums) != 4 or len(dec_blk_nums) != 4:
            raise ValueError("FOLDNet needs 4 encoder / 4 decoder stages (field grid = bottleneck = 1/16)")
        if bank not in (1, 2):
            raise ValueError("bank must be 1 or 2 (linear B-spline in the guide)")
        bf = block_factory or make_block_factory(block, alternate_shift=alternate_shift)
        C = self.img_channels = img_channels
        self.bank, self.readout, self.phys_stats, self.global_token, self.global_max = \
            bank, readout, phys_stats, global_token, global_max
        self.a_min, self.a_max, self.d_max, self.l_max, self.blg_sigma = a_min, a_max, d_max, l_max, blg_sigma
        self.z_min = 16.0 * (a_min ** (1 / 16) - 1.0)
        self.z_max = 16.0 * (a_max ** (1 / 16) - 1.0)

        # ---- shared encoder + middle
        self.intro = nn.Conv2d(C, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        ch, chans = width, []
        for lvl, n in enumerate(enc_blk_nums):
            self.encoders.append(nn.Sequential(*[bf(ch, lvl) for _ in range(n)]))
            chans.append(ch)
            self.downs.append(nn.Conv2d(ch, 2 * ch, 2, stride=2))
            ch *= 2
        self.middle_blks = nn.Sequential(*[bf(ch, 4) for _ in range(middle_blk_num)])
        c16 = ch

        # ---- LAYER path (decoder)
        from src.models.theory_blocks import OrientedStreakGate, StripPoolingGate
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        self.streak = nn.ModuleDict()
        for j, n in enumerate(dec_blk_nums):
            self.ups.append(nn.Sequential(nn.Conv2d(ch, 2 * ch, 1, bias=False), nn.PixelShuffle(2)))
            ch //= 2
            self.decoders.append(nn.Sequential(*[bf(ch, 3 - j) for _ in range(n)]))
            if streak_gates and j >= len(dec_blk_nums) - 2:
                self.streak[str(j)] = OrientedStreakGate(ch, reduction=4)
        self.l_out = nn.Conv2d(ch, C, 3, padding=1)
        nn.init.zeros_(self.l_out.weight); nn.init.zeros_(self.l_out.bias)

        # ---- FIELD path at 1/16
        fin = c16 + (chans[3] + chans[2] if readout else 0) + (C + 1 if phys_stats else 0)
        fc = field_width
        self.f_in = nn.Conv2d(fin, fc, 1)
        self.f_blocks = nn.Sequential(*[bf(fc, 4) for _ in range(field_blocks)])
        self.f_strip = StripPoolingGate(fc) if field_strip else None
        if global_token:
            self.g_mlp = nn.Sequential(nn.Conv2d(fc * (2 if global_max else 1), fc, 1), nn.ReLU(), nn.Conv2d(fc, fc, 1))
            self.g_head = nn.Conv2d(fc, 2 * C, 1)            # per-image (z_g, d_g) per channel
            nn.init.zeros_(self.g_head.weight); nn.init.zeros_(self.g_head.bias)
        self.f_z = nn.Conv2d(fc, bank * C, 1)                # local log-gains, K fields
        self.f_d = nn.Conv2d(fc, bank * C, 1)                # local pivot offsets
        for m in (self.f_z, self.f_d):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        if bank == 2:
            self.guide = nn.Conv2d(C, 1, 1)
            with torch.no_grad():
                self.guide.weight.copy_(torch.tensor([0.299, 0.587, 0.114])[:C].view(1, C, 1, 1)); self.guide.bias.zero_()

        t = torch.tensor(_S_INV)
        self.register_buffer("s_inv_h", t.view(1, 1, 1, 7).expand(C, 1, 1, 7).clone(), persistent=False)
        self.register_buffer("s_inv_v", t.view(1, 1, 7, 1).expand(C, 1, 7, 1).clone(), persistent=False)
        r = int(math.ceil(3 * blg_sigma)) if blg_sigma > 0 else 0
        if r:
            k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * blg_sigma ** 2)); k = k / k.sum()
            self.register_buffer("g_h", k.view(1, 1, 1, -1).expand(C, 1, 1, -1).clone(), persistent=False)
            self.register_buffer("g_v", k.view(1, 1, -1, 1).expand(C, 1, -1, 1).clone(), persistent=False)
        self._r = r
        self.last_fields: dict[str, torch.Tensor] | None = None
        self.paths: dict[str, torch.Tensor] | None = None   # non-detached, training-time per-path losses

    # --------------------------------------------------------------------------------------- helpers
    def _up(self, x):
        return F.interpolate(x, scale_factor=self.FIELD, mode="bilinear", align_corners=False)

    def _sinv(self, y):
        """S^-1 on the 1/16 grid; replicate padding by static edge-slice Concat (F.pad 'replicate' lowers to
        Shape/ConstantOfShape/Reshape/Transpose/Cast in the ONNX exporter)."""
        C = self.img_channels
        y = torch.cat([y[..., :, :1]] * 3 + [y] + [y[..., :, -1:]] * 3, dim=3)
        y = F.conv2d(y, self.s_inv_h, groups=C)
        y = torch.cat([y[..., :1, :]] * 3 + [y] + [y[..., -1:, :]] * 3, dim=2)
        return F.conv2d(y, self.s_inv_v, groups=C)

    def _gauss(self, x):
        C, r = self.img_channels, self._r
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), self.g_h, groups=C)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), self.g_v, groups=C)

    def gain(self, z):
        return _pow16(1.0 + torch.clamp(z, self.z_min, self.z_max) * (1.0 / 16.0))

    # --------------------------------------------------------------------------------------- forward
    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        P, C = self.FIELD, self.img_channels
        ph, pw = (-h) % P, (-w) % P
        x_in = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp
        thumb = F.avg_pool2d(x_in, P)                                            # D I   (1/16)

        # shared encoder
        x = self.intro(x_in)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x); skips.append(x); x = down(x)
        x16 = self.middle_blks(x)

        # LAYER path
        y = x16
        for j, (dec, up, skip) in enumerate(zip(self.decoders, self.ups, reversed(skips))):
            y = dec(up(y) + skip)
            if str(j) in self.streak:
                y = self.streak[str(j)](y)
        L = torch.clamp(self.l_out(y), -self.l_max, self.l_max)
        Y = self._sinv(F.avg_pool2d(L, P))                                       # S^-1 D L  (1/16)

        # FIELD path
        feats = [x16]
        if self.readout:
            feats += [F.avg_pool2d(skips[3], 2), F.avg_pool2d(skips[2], 4)]
        if self.phys_stats:
            # dark channel on 16x16 patches as two 4x4 MaxPools (identical value; the single 16x16 MaxPool cost
            # 2.6 % of summed NPU time in device_arch_fold-haar_256x256 -- large-kernel pools are slow on the NPU)
            dark = 1.0 - F.max_pool2d(F.max_pool2d(1.0 - _min3(x_in), 4), 4)
            feats += [thumb, dark]
        f = self.f_blocks(self.f_in(torch.cat(feats, 1)))
        if self.f_strip is not None:
            f = self.f_strip(f)
        zg = dg = 0.0
        if self.global_token:
            gv = F.adaptive_avg_pool2d(f, 1)
            if self.global_max:
                gv = torch.cat([gv, F.adaptive_max_pool2d(f, 1)], 1)
            gv = self.g_mlp(gv)
            f = f + gv
            zg, dg = torch.split(self.g_head(gv), C, dim=1)
        Z = torch.split(self.f_z(f), C, dim=1)
        Dl = torch.split(self.f_d(f), C, dim=1)
        A = [self.gain(zk + zg) for zk in Z]
        D = [self.d_max * (2.0 * torch.sigmoid(dk + dg) - 1.0) for dk in Dl]

        # PACKED compose: one Resize of all coarse planes. The gain travels as (a - 1) so that a = 1 is exactly
        # representable under symmetric INT8 (THEORY s.4 remedy 1): J = m + X + (a - 1) X.
        if self.bank == 2:
            pk = self._up(torch.cat([A[0] - 1.0, A[1] - A[0], thumb + D[0], D[1] - D[0], thumb - Y], 1))
            e0, da, m0, dd, q = torch.split(pk, C, dim=1)
            g = torch.clamp(self.guide(x_in), 0.0, 1.0)
            e = e0 + g * da                                                      # a - 1
            m = m0 + g * dd                                                      # mu + d
        else:
            pk = self._up(torch.cat([A[0] - 1.0, thumb + D[0], thumb - Y], 1))
            e, m, q = torch.split(pk, C, dim=1)
        X = x_in - L - q                                                         # I - P_hi L - mu
        if self.training and self._r and torch.is_grad_enabled():
            Xs = self._gauss(X)
            out = m + X + e * Xs + e.detach() * (X - Xs)                         # band-limited gain gradient
        else:
            out = m + X + e * X
        a = e + 1.0
        if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            mu = self._up(thumb)
            Lhp = L - self._up(Y)
            self.paths = {"a": a, "d": m - mu, "L": Lhp, "mu": mu, "x": x_in}
            self.last_fields = {"a": a.detach(), "d": (m - mu).detach(), "L": Lhp.detach()}
        return out[:, :, :h, :w]


def fold_net(**kw) -> FOLDNet:
    return FOLDNet(**kw)


def param_breakdown(m: FOLDNet) -> dict[str, int]:
    groups = {"stem": ["intro"], "encoder": ["encoders", "downs"], "middle": ["middle_blks"],
              "layer_path": ["ups", "decoders", "streak", "l_out"],
              "field_path": ["f_in", "f_blocks", "f_strip", "g_mlp", "g_head", "f_z", "f_d", "guide"]}
    out = {}
    for g, names in groups.items():
        out[g] = sum(p.numel() for n, p in m.named_parameters() if n.split(".")[0] in names)
    out["total"] = sum(p.numel() for p in m.parameters())
    return out


# ----------------------------------------------------------------------------------------------- per-path targets
# "Algorithm 1-lite" (THEORY.md s.6 / P6a), from reports/field_layer/v3/arch_targets.py:
# Per-path teacher-forced targets for FOLD-Net ("Algorithm 1-lite", THEORY.md s.6 / P6a), GPU-cheap closed form.
# 
# Given the input I and the teacher output J_T (per channel, pivot form mu = U D I):
#   1. smooth:     I~ = G_s (I - mu),  J~ = G_s (J_T - mu)                      (s = 2)
#   2. node moments over the bilinear support (32x32 box, stride 16, centred on the field nodes):
#                  v_I, v_J, c_IJ
#   3. Frisch bracket (THEORY L3), ridge lam toward a = 1:
#                  a_r = (c_IJ + lam) / (v_I + lam)       (restoration-direction fit, shrinkage-biased)
#                  a_f = (v_J + lam) / (c_IJ + lam)       (forward fit, unbiased, blows up as rho -> 0)
#                  A*  = Clip(Clip(1, min(a_r, a_f), max(a_r, a_f)), a_min, a_max)   least-amplifying gain in bracket
#   4. completion: D* = S^-1 D(J_T - mu - U(A*) (I - mu));  d* = U D*;
#                  L*  = P_hi[(I - mu) - (J_T - mu - d*) / a*]
#   Consistency error of the lite completion (Theorem 2 is exact only with the M(A)^-1 solve): measured by
#   `consistency()`; the residual goes into the layer target through the projection and is reported.
# Cost: ~10 depthwise/pool ops + 1 Div per pixel on the teacher output already computed for response KD.
# 
# Losses (P6a, zero cross-path gradient at the targets):
#   l_F = rho(mu + d + a (I - L* - mu) - J_T)       student FIELD, target layer
#   l_L = rho(mu + d* + a* (I - L_hat - mu) - J_T)   target field, student LAYER
# weight w(it) = w0 * max(0, 1 - it / T_anneal), added to the unchanged response/GT/feature/wavelet losses.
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
