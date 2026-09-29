"""MAG-Net prototype (Monogenic Amplitude-Gated Network) -- for the NPU operation check only.

NAFNet macro, every NAFBlock replaced by a MAGBlock of the same width and ~the same
parameter count (NAFBlock ~7c^2: mixer 4c^2 + FFN 3c^2; MAGBlock the same split).

MAGBlock mixer:  u = 1x1(x);  e = zero-mean depthwise kxk (u)            "even" band-pass
                 r1 = Dx e, r2 = Dy e   (fixed 3-tap central differences, Riesz-pyramid style)
                 E = e^2 + r1^2 + r2^2 ; O = (r1^2 - r2^2, 2 r1 r2)   -> fixed 3x3 binomial smoothing
                 g = 2*sigmoid( a*E + b*O1 + c*O2 + Mix(E) )   (per-channel + cross-channel energy)
                 y = g*e  -> SCA -> 1x1 ;  x + beta*y          (beta, all gate weights zero-init)
FFN:             1x1 (c->2c) -> a*sigmoid(b) (bounded GLU) -> 1x1 ; + gamma
No normalisation layer at all (norm_free=True) -- the claim under test.
"""
import torch
import torch.nn.functional as F
from torch import nn


def _fixed_dw(c, k2d):
    w = torch.tensor(k2d, dtype=torch.float32)
    return w.expand(c, 1, *w.shape).clone()


class MAGBlock(nn.Module):
    def __init__(self, c, k=5, norm=None):
        super().__init__()
        self.c, self.k = c, k
        self.norm1 = norm(c) if norm else nn.Identity()
        self.norm2 = norm(c) if norm else nn.Identity()
        self.conv1 = nn.Conv2d(c, c, 1)
        self.even = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.register_buffer("rx", _fixed_dw(c, [[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]]))
        self.register_buffer("ry", _fixed_dw(c, [[0, -0.5, 0], [0, 0, 0], [0, 0.5, 0]]))
        b = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
        self.register_buffer("blur", _fixed_dw(c, [[v / 16 for v in r] for r in b]))
        self.gE = nn.Conv2d(c, c, 1, groups=c)
        self.gO1 = nn.Conv2d(c, c, 1, groups=c, bias=False)
        self.gO2 = nn.Conv2d(c, c, 1, groups=c, bias=False)
        self.mix = nn.Conv2d(c, c, 1, bias=False)
        for m in (self.gE, self.gO1, self.gO2, self.mix):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.gE.bias)                      # g = 2*sigmoid(0) = 1 at init
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv3 = nn.Conv2d(c, c, 1)
        self.conv4a = nn.Conv2d(c, c, 1)                  # two 1x1s, not one 2c conv + chunk:
        self.conv4b = nn.Conv2d(c, c, 1)                  # no Slice/Shape/Gather/Div in the graph
        self.conv5 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.deploy = False

    def _even_weight(self):
        w = self.even.weight
        return w if self.deploy else w - w.mean(dim=(2, 3), keepdim=True)

    def forward(self, inp):
        c = self.c
        u = self.conv1(self.norm1(inp))
        e = F.conv2d(u, self._even_weight(), self.even.bias, padding=self.k // 2, groups=c)
        r1 = F.conv2d(e, self.rx, padding=1, groups=c)
        r2 = F.conv2d(e, self.ry, padding=1, groups=c)
        s1, s2 = r1 * r1, r2 * r2
        E = F.conv2d(e * e + s1 + s2, self.blur, padding=1, groups=c)
        O1 = F.conv2d(s1 - s2, self.blur, padding=1, groups=c)
        O2 = F.conv2d(2 * r1 * r2, self.blur, padding=1, groups=c)
        g = 2 * torch.sigmoid(self.gE(E) + self.gO1(O1) + self.gO2(O2) + self.mix(E))
        y = g * e
        y = y * self.sca(y)
        y = inp + self.beta * self.conv3(y)
        z = self.norm2(y)
        return y + self.gamma * self.conv5(self.conv4a(z) * torch.sigmoid(self.conv4b(z)))

    def to_deploy(self):
        """Fold the zero-mean constraint into the stored weight (export form)."""
        with torch.no_grad():
            self.even.weight.copy_(self._even_weight())
        self.deploy = True


class MAGNet(nn.Module):
    """NAFNet macro: intro -> encoders(+2x2 s2 down) -> middle -> (1x1 + PixelShuffle up, add skip) -> decoders -> ending + input."""

    def __init__(self, width=24, enc=(2, 2, 4, 8), middle=12, dec=(2, 2, 2, 2), k=5, norm=None, block=None):
        super().__init__()
        block = block or (lambda ch: MAGBlock(ch, k=k, norm=norm))
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.encoders, self.downs, self.ups, self.decoders = (nn.ModuleList() for _ in range(4))
        ch = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[block(ch) for _ in range(n)]))
            self.downs.append(nn.Conv2d(ch, 2 * ch, 2, 2))
            ch *= 2
        self.middle = nn.Sequential(*[block(ch) for _ in range(middle)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(ch, 2 * ch, 1, bias=False), nn.PixelShuffle(2)))
            ch //= 2
            self.decoders.append(nn.Sequential(*[block(ch) for _ in range(n)]))

    def forward(self, inp):
        x = self.intro(inp)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x); skips.append(x); x = down(x)
        x = self.middle(x)
        for dec, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            x = dec(up(x) + skip)
        return self.ending(x) + inp

    def to_deploy(self):
        for m in self.modules():
            if isinstance(m, MAGBlock):
                m.to_deploy()
        return self
