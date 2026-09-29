"""Scale behaviour of one residual branch and of a 36-block stack, norm-free, random weights.

Claim under test: NAFNet's SimpleGate branch grows ~s^2 with input scale s (so a norm-free
stack can run away), the MAG branch at most ~s (bounded gate). Weights are random (beta,
gamma set to 1, gates non-zero) -- this probes the ALGEBRA, not trained behaviour.
"""
import os, sys
sys.path.insert(0, "/home/minura/fyp-adair-distill"); sys.path.insert(0, os.path.dirname(__file__))
os.chdir("/home/minura/fyp-adair-distill")
import torch
from magnet import MAGBlock
from src.models.nafnet import NAFBlock

torch.manual_seed(0)
C = 32


def prep(b):
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for n, p in b.named_parameters():
            if "beta" in n or "gamma" in n:
                p.fill_(1.0)
            elif p.abs().sum() == 0:                       # zero-init gate weights
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
    return b.eval()


nb = prep(NAFBlock(C, norm_type="affine"))
mb = prep(MAGBlock(C))
x = torch.randn(1, C, 64, 64)
print("single block, residual-branch gain  ||f(s x) - s x|| / (s ||x||)")
print(f"{'s':>8} {'NAF (SimpleGate)':>18} {'MAG (energy gate)':>18}")
with torch.no_grad():
    for s in [0.01, 0.1, 1, 10, 100, 1000]:
        xs = s * x
        a = float((nb(xs) - xs).norm() / xs.norm())
        b = float((mb(xs) - xs).norm() / xs.norm())
        print(f"{s:8g} {a:18.4g} {b:18.4g}")

print("\n36-block norm-free stack (beta=gamma=0.2, same random init), output/input norm ratio")
def stack(mk):
    bl = [prep(mk()) for _ in range(36)]
    with torch.no_grad():
        for b in bl:
            b.beta.fill_(0.2); b.gamma.fill_(0.2)
    return torch.nn.Sequential(*bl)
ns, ms = stack(lambda: NAFBlock(C, norm_type="affine")), stack(lambda: MAGBlock(C))
with torch.no_grad():
    for s in [0.1, 1, 10]:
        xs = s * x
        a, b = ns(xs), ms(xs)
        fa = "inf/nan" if not torch.isfinite(a).all() else f"{float(a.norm() / xs.norm()):.4g}"
        fb = "inf/nan" if not torch.isfinite(b).all() else f"{float(b.norm() / xs.norm()):.4g}"
        print(f"  s={s:5g}   NAF stack {fa:>12}   MAG stack {fb:>12}")
