"""Does the redesigned gate satisfy the conditions the derivation says it must?"""
import sys
sys.path.insert(0, "/home/minura/fyp-adair-distill")
import torch
from src.models.steerable_band_gate import SteerableBandGate, steerable_atoms
from src.models.decoder_freq_mining import DecoderFreqMiningGate

print("  === 1. symmetry breaking: smallest Gram eigenvalue of one channel's atoms ===")
for B in (3, 4, 5):
    g = SteerableBandGate(channels=8, bands=B, kernel=11)
    print("    steerable  B=%d  lambda_min = %.4f" % (B, g.gram_min_eig()))
old = DecoderFreqMiningGate(channels=8, bands=4, kernel=7, oriented_init=True)
w = old.bank.weight[:4, 0].reshape(4, -1).double()
w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
print("    old DFMG   B=4  lambda_min = %.3e   (after the layout fix)"
      % float(torch.linalg.eigvalsh(w @ w.T).min()))

print("  === 2. per-channel filters are distinct (the layout test) ===")
g = SteerableBandGate(channels=6, bands=4, kernel=11)
for c in range(3):
    sl = g.bank.weight[c * 4:(c + 1) * 4, 0]
    uniq = sum(1 for i in range(4)
               if not any(torch.allclose(sl[i], sl[j], atol=1e-9) for j in range(i)))
    print("    channel %d : %d distinct of 4" % (c, uniq))

print("  === 3. starts at identity (out is zero-init), so it cannot hurt at step 0 ===")
x = torch.randn(2, 6, 32, 32)
print("    max|f(x) - x| = %.2e" % (g(x) - x).abs().max().item())

print("  === 4. gate conditioning: spread and saturation of the gains ===")
torch.manual_seed(0)
g2 = SteerableBandGate(channels=16, bands=4, kernel=11)
torch.nn.init.normal_(g2.mix.weight, std=0.5)
xs = torch.randn(8, 16, 64, 64) * torch.tensor([0.01, 1.0, 100.0, 1.0,
                                                 0.1, 10.0, 1.0, 0.5,
                                                 1.0, 2.0, 0.05, 20.0,
                                                 1.0, 1.0, 3.0, 0.2]).view(1, 16, 1, 1)
with torch.no_grad():
    b = g2.bank(xs)
    raw = (b * b).flatten()
    raw = raw[raw > 0]
    st = g2._stats(b).flatten()
    a = g2.gate(g2.mix(g2._stats(b)))
print("    raw band power        : %.1f decades" % torch.log10(raw.max() / raw.min()).item())
pos = st[st > 0]
print("    after normalisation   : %.1f decades" % torch.log10(pos.max() / pos.min()).item())
print("    gains at the rails    : %.1f%%" % (100 * ((a < 0.01) | (a > 0.99)).float().mean()))
print("    gains: mean %.3f  sd %.3f" % (a.mean(), a.std()))

print("  === 5. spatial variation -- the thing the old block could not do ===")
sd = a.std(dim=(2, 3)).mean()
print("    per-position sd of the gain (old block is exactly 0): %.4f" % sd)
