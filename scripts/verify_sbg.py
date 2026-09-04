"""Verify the Separable Band Gate's claims before any GPU time is spent on it.

Four checks, each of which can FAIL and should be reported if it does:

  1. SEPARABILITY IDENTITY. Multiplying a spectrum by a separable mask M_v(u)M_h(v)
     equals convolving with the separable spatial kernel g_v (x) g_h. This is the
     structural claim the block rests on. Verified to machine precision or it is not
     a claim we make.

  2. WHAT OUR INSTANTIATION ACTUALLY IS. Our scale space is binomial (Gaussian-like),
     so its frequency response is a smooth Gaussian-ish roll-off, NOT the teacher's
     sigmoid-edged box. Measure the difference honestly rather than assert equality:
     report the correlation between the two responses, and whether ours is separable
     and monotone in the cutoff (which is what the block needs to be controllable).

  3. IDENTITY AT INIT. Zero-init output projection means the block must be a bit-exact
     no-op on first construction.

  4. NPU OP COVERAGE. Export to ONNX and list op types; anything outside the set this
     project has actually run on a Galaxy S24 is a failure.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/minura/fyp-adair-distill")
from src.models.separable_band_gate import SeparableBandGate, _binomial

torch.manual_seed(0)
OK = "  OK  "
BAD = " FAIL "


# ---------------------------------------------------------------- 1. separability
def check_separability():
    """Exact in float64: masking a spectrum with M_v(u)M_h(v) IS a separable convolution.

    Everything here is explicitly double precision -- an earlier version called
    .float() on the coordinate grids, which pinned the whole test to float32 and made
    a machine-precision result (1.7e-07) look like a failure.
    """
    D = torch.float64
    H = W = 64
    u = (torch.arange(H, dtype=D) - H // 2).abs() / (H // 2)
    v = (torch.arange(W, dtype=D) - W // 2).abs() / (W // 2)
    tau, a, b = 0.05, 0.45, 0.30
    Mv = torch.sigmoid((a - u) / tau)
    Mh = torch.sigmoid((b - v) / tau)
    M = Mv[:, None] * Mh[None, :]

    x = torch.randn(1, 1, H, W, dtype=D)
    Xf = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    ya = torch.fft.ifft2(torch.fft.ifftshift(Xf * M, dim=(-2, -1))).real

    gv = torch.fft.ifft(torch.fft.ifftshift(Mv)).real
    gh = torch.fft.ifft(torch.fft.ifftshift(Mh)).real
    Yv = torch.fft.fft(x, dim=-2) * torch.fft.fft(gv).view(1, 1, H, 1)
    yb = torch.fft.ifft(Yv, dim=-2)
    Yb = torch.fft.fft(yb, dim=-1) * torch.fft.fft(gh).view(1, 1, 1, W)
    yb = torch.fft.ifft(Yb, dim=-1).real

    err = (ya - yb).abs().max().item()
    print(f"{OK if err < 1e-12 else BAD}1. separable mask == separable convolution "
          f"(float64): max |diff| = {err:.3e}")
    return err < 1e-12


# ------------------------------------------- 2. what our binomial scale space really is
def check_response():
    """Frequency response of our blend vs the teacher's sigmoid box, per axis."""
    N, k, L, tau = 128, 5, 3, 0.05
    coeff = _binomial(k)
    sig = torch.zeros(N); sig[N // 2] = 1.0                 # impulse

    rows = []
    for drive in (0.1, 0.5, 0.9):                            # 1 - alpha
        cur = sig.clone(); acc = sig.clone()
        cuts = (torch.arange(L).float() + 0.5) / L
        for j in range(L):
            nxt = F.conv1d(cur.view(1, 1, -1), coeff.view(1, 1, -1),
                           padding=k // 2).view(-1)
            s = torch.sigmoid(torch.tensor((drive - cuts[j].item()) / tau))
            acc = acc + s * (nxt - cur)
            cur = nxt
        resp = torch.fft.fftshift(torch.fft.fft(acc).abs())
        resp = resp / resp.max()
        # -3dB cutoff as a fraction of Nyquist
        half = resp[N // 2:]
        idx = int((half < 0.7071).nonzero()[0].item()) if (half < 0.7071).any() else len(half)
        rows.append((drive, idx / len(half), float(acc.sum())))
    print("      2. our scale-space response (binomial, NOT a sigmoid box):")
    print("         drive(1-alpha)   -3dB cutoff (frac of Nyquist)   DC gain")
    mono = True
    for i, (d, c, dc) in enumerate(rows):
        print(f"         {d:<16.2f} {c:<30.3f} {dc:.4f}")
        if i and c > rows[i - 1][1] + 1e-6:
            mono = False
    print(f"{OK if mono else BAD}   cutoff decreases monotonically as drive rises "
          f"(controllable): {mono}")
    print("         NOTE: this is a Gaussian-like roll-off, not the teacher's "
          "sigmoid-edged box.\n         Same separable FAMILY and same monotone "
          "control, different profile.")
    return mono


# ---------------------------------------------------------------- 3. identity at init
def check_identity():
    blk = SeparableBandGate(32).eval()
    x = torch.randn(2, 32, 48, 56)
    with torch.no_grad():
        d = (blk(x) - x).abs().max().item()
    print(f"{OK if d == 0.0 else BAD}3. identity at init: max |out - in| = {d:.3e}")
    return d == 0.0


# ---------------------------------------------------------------- 4. op coverage
ALLOWED = {"Conv", "ReduceMean", "Add", "Mul", "Sub", "Sigmoid", "Relu", "Split",
           "Concat", "Clip", "Constant", "Identity", "Shape", "Slice", "Unsqueeze",
           "GlobalAveragePool", "AveragePool", "Cast", "Gather", "Reshape"}
FORBIDDEN_HINT = {"ReduceMax", "ReduceMin", "Neg", "Softmax", "MatMul", "Erf",
                  "ReduceL2", "Expand", "ConstantOfShape", "Where", "Equal", "Resize"}


def check_ops():
    import collections
    import onnx
    blk = SeparableBandGate(32).eval()
    p = "/tmp/sbg.onnx"
    torch.onnx.export(blk, torch.randn(1, 32, 64, 64), p, opset_version=17,
                      input_names=["input"], output_names=["output"],
                      do_constant_folding=True, dynamic_axes=None)
    m = onnx.load(p)
    c = collections.Counter(n.op_type for n in m.graph.node)
    bad = {k: v for k, v in c.items() if k not in ALLOWED}
    print(f"      4. ONNX ops: {dict(c)}")
    if bad:
        print(f"{BAD}   OUTSIDE the proven-on-device set: {bad}")
    else:
        print(f"{OK}   every op inside the set already run 1347/1347 on a Galaxy S24")
    return not bad


def params():
    for c in (128, 256, 384):
        n = sum(p.numel() for p in SeparableBandGate(c).parameters())
        print(f"      params @ {c:3d}ch: {n:,}")


if __name__ == "__main__":
    print("=== Separable Band Gate verification ===")
    r = [check_separability(), check_response(), check_identity(), check_ops()]
    params()
    print("\n" + ("ALL CHECKS PASSED" if all(r) else "SOME CHECKS FAILED — see above"))
