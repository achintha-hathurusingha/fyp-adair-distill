"""MDTA -- Multi-Dconv Head Transposed Attention, from Restormer/AdaIR.

Attention across CHANNELS rather than pixels: the attention matrix is C x C, not
HW x HW, so cost is linear in the number of pixels and this is affordable at
full resolution. That is the property that makes it usable in a restoration
U-Net at all.

Taken from the teacher we distil from (third_party/AdaIR/net/model.py) so the
operator is identical to the one whose ablation motivated this arm, rather than
a re-derivation that might differ in some detail. Written with plain reshape
instead of einops.rearrange -- same semantics, one less dependency inside the
training hot path.

NOT NPU-LEGAL, deliberately: Softmax and MatMul are both outside the export
allowlist. This block is only for arms where deployability has been set aside.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MDTA(nn.Module):
    """Channel attention with a full C x C content-dependent mixing matrix.

    Unlike NAFNet's SCA -- global-average-pool, 1x1, multiply, which yields a
    C-vector and can only SCALE channels -- this produces a C x C matrix per
    input and can ROUTE between them. On the frozen teacher, collapsing this to
    the best possible diagonal gate costs 15.153 dB on derain.
    """

    def __init__(self, dim: int, num_heads: int = 4, bias: bool = False):
        super().__init__()
        while num_heads > 1 and dim % num_heads != 0:
            num_heads -= 1
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1,
                                    groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        nh, ch = self.num_heads, c // self.num_heads
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q = q.reshape(b, nh, ch, h * w)
        k = k.reshape(b, nh, ch, h * w)
        v = v.reshape(b, nh, ch, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)

    def extra_repr(self) -> str:
        return "num_heads=%d" % self.num_heads
