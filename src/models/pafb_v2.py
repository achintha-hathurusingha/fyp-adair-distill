"""PAFB-V2 -- oriented high-frequency corrections on top of Minura's low-pass bank.

WHAT V1 DOES WELL, AND IS KEPT UNCHANGED. The low-pass side is a measured design:
identity, two fine blurs, four pooled levels and a global branch, blended by predicted
weights that sum to 1. Its basis fidelity is 6.8% mean relative error against a true
Gaussian, 1.7 pp from an exact-Gaussian bank costing six times as much
(`research/design-audit.md`). Nothing here changes it.

THE GAP THIS FILE CLOSES. V1's high band is a single unstructured residual,
`high = feat - low`. It can choose HOW MUCH high frequency to separate, never WHICH
KIND. But the three degradations differ in orientation, not just in scale: rain is
near-vertical oriented streaks, sensor noise is isotropic, haze is a low-frequency
veil. A block that cannot tell an oriented streak from isotropic noise cannot
specialise for deraining -- which is where this project's student loses the most
(-2.349 dB against the teacher, versus -0.35 dB on the other two tasks).

THE CONSTRUCTION. Fixed zero-mean oriented kernels supply signed corrections to the
low band:

    L0 = sum_k a_k * B_k(F)      low-pass bank, weights sum to 1
    d  = sum_j b_j * D_j(F)      oriented corrections, each D_j zero-mean
    L  = L0 + d
    H  = F - L

TWO INVARIANTS SURVIVE BY CONSTRUCTION, not by tuning:

* Exact reconstruction. `H = F - L` is a subtraction, so `L + H = F` holds to
  floating point whatever the corrections do. V1's key advantage over AdaIR --
  whose `abs()` loses 8.6-44.5% of the signal -- is preserved.
* Unit DC gain. Every `D_j` kernel sums to exactly zero, so `d` carries no DC
  regardless of `b_j`. `sum_k a_k = 1` then fixes the DC gain of `L` at 1.0000,
  which is required because the block sits in a residual decoder path.

The correction weights are SIGNED (a correction may add or subtract), produced as
`2*sigmoid(z) - 1` rather than tanh: sigmoid is already in the verified QNN operator
set for this block, tanh is not, and the two are related by an affine map anyway.
A learnable per-stage gain starts at `gain_init` so the block begins as V1 exactly
and training decides how much orientation to admit.

NPU LEGALITY. The oriented bank is one fixed depthwise Conv2d with frozen weights --
a single `Conv` node with constant operands. No new operator type is introduced over
V1: Conv, AveragePool, Resize, Sigmoid, Mul, Add, Sub, ReduceMean, Concat, Relu.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["OrientedHighPass", "oriented_kernels"]


def oriented_kernels() -> torch.Tensor:
    """Five fixed zero-mean 3x3 high-pass kernels, shape (5, 3, 3).

    Four oriented first-derivative operators (Sobel, at 0/90/45/135 degrees) and one
    isotropic Laplacian. Sobel rather than a plain difference because its binomial
    smoothing across the perpendicular axis makes the response less noisy, which is
    the same reason the low bank blurs before pooling. Every kernel sums to zero, so
    none of them can shift DC.
    """
    k = torch.tensor([
        [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],      # vertical edges   (d/dx)
        [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],      # horizontal edges (d/dy)
        [[0., 1., 2.], [-1., 0., 1.], [-2., -1., 0.]],      # diagonal  45
        [[-2., -1., 0.], [-1., 0., 1.], [0., 1., 2.]],      # diagonal 135
        [[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],        # isotropic Laplacian
    ])
    # Normalise by absolute mass so every branch has comparable scale, then re-centre
    # so the zero-sum property survives the division exactly.
    k = k / k.abs().sum(dim=(-2, -1), keepdim=True)
    k = k - k.mean(dim=(-2, -1), keepdim=True)
    return k


class OrientedHighPass(nn.Module):
    """Fixed oriented high-pass bank applied depthwise, returning J branch maps.

    The kernels are buffers, never parameters: they are frozen at construction so the
    exported graph carries them as constants and the deployment story stays "static
    kernels, input-dependent weights only".
    """

    def __init__(self, channels: int, padding_mode: str = "zeros"):
        super().__init__()
        kernels = oriented_kernels()
        self.num_branches = j = int(kernels.shape[0])
        self.channels = channels
        # groups=C with out_channels=J*C: each input channel produces J outputs, so
        # one Conv node evaluates every branch without repeating the input. Output
        # channel (c*J + j) is branch j of channel c, hence the j::J stride below.
        # Repeating the input instead would emit Tile/Expand, which a static-shape
        # compiler handles worst.
        weight = kernels.unsqueeze(1).repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight.contiguous())
        self.padding_mode = padding_mode

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.padding_mode == "zeros":
            # Zero padding folds into the Conv node and costs nothing, but the kernels
            # fire on the 1px border ring of a constant input (the halo documented
            # upstream). The interior response stays exactly zero.
            out = F.conv2d(x, self.weight, padding=1, groups=self.channels)
        else:
            out = F.conv2d(F.pad(x, (1, 1, 1, 1), mode=self.padding_mode),
                           self.weight, padding=0, groups=self.channels)
        return [out[:, j::self.num_branches] for j in range(self.num_branches)]

    def extra_repr(self) -> str:
        return f"channels={self.channels}, branches={self.num_branches}, frozen=True"


# ---------------------------------------------------------------------------
# Stage-1 forward for V2, written to slot into the same subclass-and-replace
# pattern src/models/pafb.py already uses for the scalar/spatial switch.
# ---------------------------------------------------------------------------

def mining_forward_v2(self, x: torch.Tensor):
    """V1's stage 1 plus signed oriented corrections to the low band.

    V1 (`pafb._mining_forward`):
        low  = sum_k a_k * branch_k          a = normalise(rate(descriptor))
        high = feat - low

    V2 adds:
        d    = gain * sum_j b_j * D_j(feat)  b = 2*sigmoid(.) - 1, signed
        low  = sum_k a_k * branch_k + d

    `gain` starts at `oriented_gain_init` (0.0 by default), so at initialisation
    V2 reproduces V1 bit-for-bit and any later difference is attributable to the
    corrections alone. `D_j` are frozen zero-mean kernels, so `d` carries no DC
    and unit DC gain survives; `high = feat - low` keeps reconstruction exact.
    """
    from src.models.pafb import blend_weight_list

    feat = self.proj(x)
    descriptor = feat if self.pafb_spatial else F.adaptive_avg_pool2d(feat, 1)
    logits = self.rate(descriptor)
    low_logits = logits[:, :self.num_levels]
    ws = blend_weight_list(low_logits, self.pafb_weight_norm)
    branches = (self.branches(feat) if hasattr(self, "branches")
                else self.pyramid(feat))
    low = ws[0] * branches[0]
    for k in range(1, self.num_levels):
        low = low + ws[k] * branches[k]

    corrections = self.oriented(feat)
    j0 = self.num_levels
    # Signed in [-1, 1]: a correction may add or subtract. Sigmoid rather than
    # tanh because sigmoid is already in this block's verified operator set.
    delta = None
    for j, branch in enumerate(corrections):
        b = 2.0 * torch.sigmoid(logits[:, j0 + j:j0 + j + 1]) - 1.0
        term = b * branch
        delta = term if delta is None else delta + term
    low = low + self.oriented_gain * delta
    return low, feat - low, torch.cat(ws, dim=1)


def upgrade_mining_to_v2(mining, dim: int, gain_init: float = 0.1,
                         padding_mode: str = "zeros"):
    """Attach the oriented bank to an existing V1 mining stage, in place.

    The low-pass branch bank, `proj` and the normalisation are untouched; the weight
    head is widened from L to L+J outputs and the new rows are zeroed, so every
    correction weight starts at `2*sigmoid(0)-1 = 0` and the block's OUTPUT is
    identical to V1 at initialisation whatever `gain_init` is.

    WHY `gain_init` DEFAULTS TO 0.1 AND NOT 0. The obvious choice, 0.0, makes the
    corrections unreachable rather than merely inactive: the gradient to the new head
    rows is proportional to the gain, so at gain 0 they are exactly zero forever and
    the branch can never switch itself on. Measured, with `para1_init=1e-3`:

        gain_init=0.0   grad(correction rows) = 0.000e+00   DEAD
        gain_init=0.05  grad(correction rows) = 4.880e-09   learnable
        gain_init=0.1   grad(correction rows) = 3.205e-09   learnable

    This is the same failure mode `PAFB`'s own docstring records for `para1_init`,
    one level further in, and it is why both must be small-positive rather than zero.
    `grad(gain)` is 0 at step 0 by construction (the corrections it scales are still
    zero) and becomes nonzero as soon as the head moves; that one is self-starting.

    Note `para1_init` must also be nonzero or nothing in the mining stage receives
    gradient at all -- the whole frequency branch sits behind that gate.
    """
    if gain_init == 0.0:
        raise ValueError(
            "gain_init=0.0 makes the oriented corrections unreachable: their "
            "gradient is proportional to the gain, so they can never leave zero. "
            "Use a small positive value (0.1 is the default); the block output is "
            "identical to V1 at initialisation regardless, because the head rows "
            "are zeroed.")
    j = OrientedHighPass(dim, padding_mode=padding_mode)
    mining.oriented = j
    mining.register_parameter(
        "oriented_gain", nn.Parameter(torch.tensor(float(gain_init))))

    head = mining.rate[-1] if isinstance(mining.rate, nn.Sequential) else mining.rate
    if not isinstance(head, nn.Conv2d):
        raise TypeError(f"expected the weight head to end in Conv2d, got {type(head)}")
    # Constructing the wider head draws from the global RNG, which would shift the
    # initialisation of every layer built after this point and make a V1-vs-V2
    # comparison at a fixed seed differ everywhere rather than only here. Its
    # weights are overwritten below anyway, so the draw is restored.
    _rng = torch.get_rng_state()
    wide = nn.Conv2d(head.in_channels, head.out_channels + j.num_branches,
                     kernel_size=head.kernel_size, stride=head.stride,
                     padding=head.padding, bias=head.bias is not None)
    torch.set_rng_state(_rng)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:head.out_channels].copy_(head.weight)
        if head.bias is not None:
            wide.bias.zero_()
            wide.bias[:head.out_channels].copy_(head.bias)
    if isinstance(mining.rate, nn.Sequential):
        mining.rate[-1] = wide
    else:
        mining.rate = wide
    mining.forward = mining_forward_v2.__get__(mining, type(mining))
    return mining
