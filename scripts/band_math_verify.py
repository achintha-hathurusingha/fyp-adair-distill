#!/usr/bin/env python
"""Numerical verification for cvpr2027/theory/band_decomposition.md.

Every identity claimed in the derivation is checked here in float64 and its
residual printed. An identity claimed but unverified is not usable, so this
script is the evidence half of that document: section Vn below is claim n
there.

Pure numpy/scipy on CPU. No torch, no GPU, no training, no I/O outside stdout.

    /home/minura/venvs/sots-audit/bin/python scripts/band_math_verify.py

Sections
--------
V1   telescoping analysis bank gives an EXACT partition of unity
V2   partition of unity and a Parseval tight frame are incompatible
V3   PU => unit gains reproduce the input exactly (identity is reachable)
V4   separability == matrix rank; the rank of every atom we care about
V5   separable frequency mask == separable spatial convolution  (given identity)
V6   Plancherel band power == conv -> square -> global average pool (given)
V7   band power is exactly phase-blind; two cheap statistics that are not
V8   band power is orientation-blind on any isotropic spectrum
V9   quadrature envelope: what a finite separable pair actually delivers
V10  dilation replicates the passband (a comb, not a band)
V11  conditioning of the gate input, and sigmoid saturation
V12  the zero-gradient trap: index-assigned masks have derivative 0
V13  MAC cost model, validated against the two measured gate numbers
V14  exact merge of a rank-r separable bank into one k x k conv
"""
from __future__ import annotations

import numpy as np
from numpy.fft import fft2, ifft2, fftfreq, fftshift

RNG = np.random.default_rng(20260907)
RESULTS: list[tuple[str, str, float]] = []


def report(section: str, claim: str, residual: float, tol: float = 1e-12) -> None:
    verdict = "HOLDS" if residual <= tol else ("large" if residual > 1e-3 else "approx")
    RESULTS.append((section, claim, residual))
    print(f"  {claim:<62s} {residual:.4e}   {verdict}")


def measure(section: str, claim: str, value: float) -> None:
    """A measured quantity that is not a residual (no pass/fail sense)."""
    RESULTS.append((section, claim + "  [measured]", value))
    print(f"  {claim:<62s} {value:.4e}   measured")


def head(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------
def grid(k: int):
    r = k // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    return y, x


def gauss2(k: int, sigma: float) -> np.ndarray:
    y, x = grid(k)
    return np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))


def dog1(k: int, sigma: float, theta: float) -> np.ndarray:
    """First directional derivative of an isotropic Gaussian. Odd => zero DC."""
    y, x = grid(k)
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    d = x * np.cos(theta) + y * np.sin(theta)
    return -d * g


def dog2(k: int, sigma: float, theta: float) -> np.ndarray:
    """Second directional derivative. Even, and zero DC in the continuum."""
    y, x = grid(k)
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    d = x * np.cos(theta) + y * np.sin(theta)
    return (d ** 2 - sigma ** 2) * g


def gabor(k: int, sigma: float, theta: float, f0: float, phase: float) -> np.ndarray:
    y, x = grid(k)
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    d = x * np.cos(theta) + y * np.sin(theta)
    return g * np.cos(2 * np.pi * f0 * d + phase)


def radial_bandpass(k: int, r_lo: float, r_hi: float, N: int = 64) -> np.ndarray:
    """Truncated ideal RADIAL (isotropic) band-pass -- a jinc-like kernel."""
    fy = fftfreq(N)[:, None]
    fx = fftfreq(N)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r = r / r.max()
    m = ((r >= r_lo) & (r < r_hi)).astype(np.float64)
    g = fftshift(np.real(ifft2(m)))
    c, h = N // 2, k // 2
    return g[c - h:c + h + 1, c - h:c + h + 1].copy()


def sep_bandpass(k: int, r_lo: float, r_hi: float, N: int = 64) -> np.ndarray:
    """Truncated ideal SEPARABLE (axis-aligned rectangular) band-pass."""
    f = np.abs(fftfreq(N))
    f = f / f.max()
    m1 = ((f >= r_lo) & (f < r_hi)).astype(np.float64)
    m = m1[:, None] * m1[None, :]
    g = fftshift(np.real(ifft2(m)))
    c, h = N // 2, k // 2
    return g[c - h:c + h + 1, c - h:c + h + 1].copy()


# ---------------------------------------------------------------------------
# convolution helpers (torch semantics: conv2d is CROSS-CORRELATION)
# ---------------------------------------------------------------------------
def xcorr2(x: np.ndarray, w: np.ndarray, pad=(0, 0)) -> np.ndarray:
    xp = np.pad(x, ((pad[0], pad[0]), (pad[1], pad[1])))
    kh, kw = w.shape
    H, W = xp.shape[0] - kh + 1, xp.shape[1] - kw + 1
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += w[i, j] * xp[i:i + H, j:j + W]
    return out


def equiv_kernel_fullconv(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Equivalent kernel of xcorr(.,w1) THEN xcorr(.,w2): the FULL LINEAR
    CONVOLUTION of w1 and w2, which is why w2 is flipped."""
    h2, s2 = w2.shape
    w1p = np.pad(w1, ((h2 - 1, h2 - 1), (s2 - 1, s2 - 1)))
    return xcorr2(w1p, w2[::-1, ::-1])


def circ_conv_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution of two 2-D arrays, via zero-padded FFT."""
    H = a.shape[0] + b.shape[0] - 1
    W = a.shape[1] + b.shape[1] - 1
    n = 1
    while n < max(H, W):
        n *= 2
    A = fft2(a, s=(n, n))
    B = fft2(b, s=(n, n))
    return np.real(ifft2(A * B))[:H, :W]


def dtft_grid(w: np.ndarray, N: int = 64) -> np.ndarray:
    """Frequency response of a small kernel on an N x N DFT grid, centre-aligned."""
    big = np.zeros((N, N))
    kh, kw = w.shape
    big[:kh, :kw] = w
    big = np.roll(big, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return fft2(big)


def rank_residual(w: np.ndarray, r: int) -> float:
    """Relative Frobenius error of the best rank-r approximation (Eckart-Young)."""
    s = np.linalg.svd(w, compute_uv=False)
    if r >= len(s):
        return 0.0
    return float(np.sqrt((s[r:] ** 2).sum()) / np.sqrt((s ** 2).sum()))


# ---------------------------------------------------------------------------
# synthetic fields
# ---------------------------------------------------------------------------
def powerlaw_field(N: int, beta: float, rng) -> np.ndarray:
    """Real field with power spectral density ~ |f|^-beta (beta=0 is white)."""
    z = rng.standard_normal((N, N))
    fy = fftfreq(N)[:, None]
    fx = fftfreq(N)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r[0, 0] = 1.0
    amp = r ** (-beta / 2.0)
    amp[0, 0] = 0.0
    x = np.real(ifft2(fft2(z) * amp))
    return x / x.std()


def rain_field(N: int, theta: float, rng, density: float = 0.006) -> np.ndarray:
    """Sparse oriented streaks: an impulse field convolved with a long thin PSF.
    Anisotropic spectrum AND phase-coherent (line) structure -- both properties
    that separate rain from noise."""
    imp = (rng.random((N, N)) < density).astype(np.float64) * rng.standard_normal((N, N))
    L = 15
    psf = np.zeros((L, L))
    c = L // 2
    for t in np.linspace(-c, c, 4 * L):
        i = int(round(c + t * np.sin(theta)))
        j = int(round(c + t * np.cos(theta)))
        if 0 <= i < L and 0 <= j < L:
            psf[i, j] = 1.0
    psf /= psf.sum()
    big = np.zeros((N, N))
    big[:L, :L] = psf
    big = np.roll(big, (-c, -c), axis=(0, 1))
    x = np.real(ifft2(fft2(imp) * fft2(big)))
    return x / x.std()


def phase_randomise(x: np.ndarray, rng) -> np.ndarray:
    """Replace the phase of x with the phase of an independent real field.
    |FFT| is preserved exactly, so every energy statistic is preserved exactly."""
    X = fft2(x)
    Z = fft2(rng.standard_normal(x.shape))
    Y = np.abs(X) * np.exp(1j * np.angle(Z))
    y = ifft2(Y)
    return np.real(y), float(np.abs(np.imag(y)).max())


def circxcorr(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Circular CROSS-CORRELATION (torch conv2d semantics), border-free."""
    N = x.shape[0]
    return np.real(ifft2(fft2(x) * np.conj(dtft_grid(w, N))))


# ===========================================================================
# V1 -- telescoping analysis bank is an exact partition of unity
# ===========================================================================
def v1():
    head("V1  Telescoping bank: sum_b g_b = delta EXACTLY, for arbitrary smoothers")
    print("""  Bands g_b = L_{b-1} - L_b with L_0 = delta and L_j = l_j * L_{j-1}.
  The sum telescopes to L_0 = delta whatever the l_j are, so partition of
  unity is STRUCTURAL and survives arbitrary learning of the l_j.""")
    K = 4
    ells = []
    for _ in range(K - 1):
        e = np.abs(RNG.standard_normal((5, 5))) + 0.1     # arbitrary, NOT a blur
        ells.append(e / e.sum())
    L = [np.ones((1, 1))]
    for e in ells:
        L.append(circ_conv_full(L[-1], e))
    kmax = L[-1].shape[0]

    def centre_pad(a, k):
        h, s = a.shape
        py, px = (k - h) // 2, (k - s) // 2
        return np.pad(a, ((py, k - h - py), (px, k - s - px)))

    Lp = [centre_pad(a, kmax) for a in L]
    bands = [Lp[b] - Lp[b + 1] for b in range(K - 1)] + [Lp[K - 1]]
    delta = np.zeros((kmax, kmax))
    delta[kmax // 2, kmax // 2] = 1.0
    report("V1", "max |sum_b g_b - delta|  (kernel domain)",
           float(np.abs(sum(bands) - delta).max()))

    N = 64
    x = powerlaw_field(N, 2.0, RNG)
    rec = sum(circxcorr(x, g) for g in bands)
    report("V1", "max |sum_b (g_b (x) x) - x|  (signal domain)",
           float(np.abs(rec - x).max()))
    return bands


# ===========================================================================
# V2 -- partition of unity and a Parseval tight frame cannot both hold
# ===========================================================================
def v2(bands):
    head("V2  PU (sum_b Ghat_b = 1) and TIGHT FRAME (sum_b |Ghat_b|^2 = 1) conflict")
    N = 64
    H = np.stack([dtft_grid(g, N) for g in bands])
    pu = np.abs(H.sum(0) - 1.0).max()
    tf = np.abs((np.abs(H) ** 2).sum(0) - 1.0).max()
    report("V2", "telescoping bank: max_w |sum_b Ghat_b - 1|", float(pu))
    report("V2", "telescoping bank: max_w |sum_b |Ghat_b|^2 - 1|", float(tf))

    fy, fx = fftfreq(N)[:, None], fftfreq(N)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r = r / r.max()
    edges = np.linspace(0, 1, 5)
    edges[-1] += 1e-9
    ideal = np.stack([((r >= edges[i]) & (r < edges[i + 1])).astype(float)
                      for i in range(4)])
    report("V2", "ideal brick-wall bank: max_w |sum_b Ghat_b - 1|",
           float(np.abs(ideal.sum(0) - 1).max()))
    report("V2", "ideal brick-wall bank: max_w |sum_b |Ghat_b|^2 - 1|",
           float(np.abs((ideal ** 2).sum(0) - 1).max()))

    print("""
  Lemma. For p_b >= 0 with sum_b p_b = 1, sum_b p_b^2 <= max_b p_b <= 1, with
  equality iff p is one-hot. So a bank whose responses are non-negative and
  partition unity is a tight frame ONLY where it is brick-wall -- and a
  brick-wall response has infinite spatial support. Finite support forces a
  choice between PU and Parseval.""")
    p = RNG.random((200000, 4))
    p /= p.sum(1, keepdims=True)
    violation = float(np.max((p ** 2).sum(1) - p.max(1)))
    report("V2", "max over 2e5 simplex draws of (sum p^2 - max p)   [<= 0]",
           max(violation, 0.0))
    near = p[(p.max(1) < 0.99)]
    measure("V2", "1 - sup(sum_b p_b^2) over draws with max_b p_b < 0.99",
            float(1.0 - (near ** 2).sum(1).max()))


# ===========================================================================
# V3 -- unit gains reproduce the input exactly: the identity is reachable
# ===========================================================================
def v3(bands):
    head("V3  Under PU, a_b == 1 gives EXACTLY the identity; deviation is linear in (a-1)")
    N = 64
    x = powerlaw_field(N, 2.0, RNG)
    y = [circxcorr(x, g) for g in bands]
    unit = sum(y)
    report("V3", "max |out(a=1) - x|   (block can learn to do nothing)",
           float(np.abs(unit - x).max()))
    a = 1.0 + RNG.standard_normal(len(bands)) * 0.3
    out = sum(ai * yi for ai, yi in zip(a, y))
    dev = sum((ai - 1.0) * yi for ai, yi in zip(a, y))
    report("V3", "max |out(a) - x - sum_b (a_b-1) y_b|",
           float(np.abs(out - x - dev).max()))
    rho = np.linalg.norm(dev) / np.linalg.norm(x)
    print(f"  block action ratio rho = ||out-x||/||x|| at this a: {rho:.4f}")
    print("""  Forensics on the trained checkpoints measured rho in [0.29, 0.81], so the
  deployed block was NOT sitting at the identity. 'We measured nothing because
  the block did nothing' is refuted; see V8 for what it was actually measuring.""")


# ===========================================================================
# V4 -- separability is matrix rank; ranks of the atoms we care about
# ===========================================================================
def v4():
    head("V4  A k x k kernel is a sum of r separable terms  <=>  its matrix rank is r")
    print("""  Cost: rank-r separable = 2*r*k MACs/pixel/channel vs k^2 dense.
  Eckart-Young gives the exact price of truncating to rank r.""")
    theta = np.deg2rad(37.0)          # a deliberately oblique angle
    for k in (7, 11):
        sig = max(k / 4.0, 0.8)
        atoms = {
            "isotropic Gaussian (low-pass)": gauss2(k, sig),
            "DoG-1 oriented 37 deg (odd)": dog1(k, sig, theta),
            "DoG-2 oriented 37 deg (even)": dog2(k, sig, theta),
            "Gabor even 37 deg (raw)": gabor(k, sig, theta, 1.0 / (2.2 * sig), 0.0),
            "Gabor odd 37 deg (raw)": gabor(k, sig, theta, 1.0 / (2.2 * sig), np.pi / 2),
            "Gabor even 37 deg, DC removed": (lambda w: w - w.mean())(
                gabor(k, sig, theta, 1.0 / (2.2 * sig), 0.0)),
            "ideal SEPARABLE (axis-aligned) band-pass": sep_bandpass(k, 0.25, 0.5),
            "ideal RADIAL (isotropic) band-pass": radial_bandpass(k, 0.25, 0.5),
        }
        print(f"\n  --- k = {k} ---")
        print(f"  {'atom':<42s} {'r=1':>10s} {'r=2':>10s} {'r=3':>10s} {'r=4':>10s}")
        for name, w in atoms.items():
            e = [rank_residual(w, r) for r in (1, 2, 3, 4)]
            print(f"  {name:<42s} {e[0]:10.3e} {e[1]:10.3e} {e[2]:10.3e} {e[3]:10.3e}")

    k, sig = 11, 11 / 4.0
    y, x = grid(k)
    gu = np.exp(-x[0, :] ** 2 / (2 * sig ** 2))
    gv = np.exp(-y[:, 0] ** 2 / (2 * sig ** 2))
    u = x[0, :]
    v = y[:, 0]
    analytic = (-np.cos(theta) * np.outer(gv, u * gu)
                - np.sin(theta) * np.outer(v * gv, gu))
    report("V4", "DoG-1 == -cos(th)(g_v)(u g_u) - sin(th)(v g_v)(g_u)  [rank 2]",
           float(np.abs(analytic - dog1(k, sig, theta)).max()))
    report("V4", "exact rank-2 residual of DoG-1 (SVD)",
           rank_residual(dog1(k, sig, theta), 2))
    report("V4", "exact rank-3 residual of DoG-2 (SVD)",
           rank_residual(dog2(k, sig, theta), 3))

    print("\n  Rank-1 residual of an oriented DoG-1 vs orientation (k=11).")
    print("  Closed form: the two separable terms are orthogonal with norms")
    print("  |cos th| and |sin th|, so the rank-1 residual is min(|sin|,|cos|).")
    print(f"  {'theta (deg)':>12s} {'measured':>14s} {'min(|sin|,|cos|)':>18s} "
          f"{'diff':>11s}")
    worst = 0.0
    for deg in (0, 10, 20, 30, 45, 60, 75, 90):
        th = np.deg2rad(deg)
        w = dog1(11, 11 / 4.0, th)
        got = rank_residual(w, 1)
        pred = min(abs(np.sin(th)), abs(np.cos(th)))
        worst = max(worst, abs(got - pred))
        print(f"  {deg:12d} {got:14.6f} {pred:18.6f} {abs(got-pred):11.2e}")
    report("V4", "rank-1 residual of DoG-1 == min(|sin th|, |cos th|)",
           float(worst), tol=1e-9)
    print("""  Rank-1 is EXACT at 0 and 90 deg and worst at 45 deg. A rank-1 (fully
  separable) bank is exactly the axis-aligned family: it cannot select an
  oblique orientation at all. Rank 2 buys every orientation, exactly.""")


# ===========================================================================
# V5 -- separable frequency mask == separable spatial convolution  (given)
# ===========================================================================
def v5():
    head("V5  Separable frequency mask == separable spatial convolution (re-check)")
    N = 64
    x = powerlaw_field(N, 2.0, RNG)
    f = np.abs(fftfreq(N))
    f = f / f.max()
    Mv = 1.0 / (1.0 + np.exp(-(0.35 - f) / 0.05))
    Mh = 1.0 / (1.0 + np.exp(-(0.60 - f) / 0.05))
    M = Mv[:, None] * Mh[None, :]
    lhs = np.real(ifft2(fft2(x) * M))
    gv = np.real(np.fft.ifft(Mv))
    gh = np.real(np.fft.ifft(Mh))
    t = np.real(np.fft.ifft(np.fft.fft(x, axis=0) * Mv[:, None], axis=0))
    rhs = np.real(np.fft.ifft(np.fft.fft(t, axis=1) * Mh[None, :], axis=1))
    report("V5", "max |IFFT(X.Mv.Mh) - (x *rows gv) *cols gh|",
           float(np.abs(lhs - rhs).max()))
    report("V5", "1-D kernels are real (max |imag|)",
           float(max(np.abs(np.fft.ifft(Mv).imag).max(),
                     np.abs(np.fft.ifft(Mh).imag).max())))


# ===========================================================================
# V6 -- Plancherel band power == conv -> square -> GAP  (given)
# ===========================================================================
def v6():
    head("V6  P_b(x) = mean[(g_b (x) x)^2] equals the FFT band power (re-check)")
    N = 64
    fy, fx = fftfreq(N)[:, None], fftfreq(N)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    r = r / r.max()
    edges = np.linspace(0, 1, 5)
    edges[-1] += 1e-9
    masks = [((r >= edges[i]) & (r < edges[i + 1])) for i in range(4)]
    worst = 0.0
    for _ in range(4):
        x = RNG.standard_normal((N, N))
        X = fft2(x)
        for m in masks:
            conv = np.real(ifft2(m * X))
            lhs = np.mean(conv ** 2)
            rhs = np.sum(np.abs(X) ** 2 * m) / (N * N) / (N * N)
            worst = max(worst, abs(lhs - rhs) / (abs(rhs) + 1e-300))
    report("V6", "max relative error, 4 images x 4 bands", float(worst))


# ===========================================================================
# V7 -- band power is exactly phase-blind; two statistics that are not
# ===========================================================================
def v7():
    head("V7  Band power is EXACTLY phase-blind. Amplitude sparsity and structure-"
         "\n    tensor coherence are not.")
    N = 128
    theta = np.deg2rad(70.0)
    x = rain_field(N, theta, RNG)
    xr, imres = phase_randomise(x, RNG)
    report("V7", "phase-randomised surrogate is real (max |imag|)", imres, tol=1e-10)
    report("V7", "|FFT| preserved: max rel. diff of magnitude spectrum",
           float(np.abs(np.abs(fft2(x)) - np.abs(fft2(xr))).max()
                 / np.abs(fft2(x)).max()))

    k, sig = 11, 11 / 4.0
    gs = [gauss2(k, sig) / gauss2(k, sig).sum()] + \
         [dog1(k, sig, b * np.pi / 3.0) for b in range(3)]
    gs = [g / np.linalg.norm(g) for g in gs]

    print(f"\n  {'band':<26s} {'P_b(rain)':>13s} {'P_b(surrogate)':>15s} {'rel diff':>11s}")
    worst = 0.0
    for i, g in enumerate(gs):
        p1 = np.mean(circxcorr(x, g) ** 2)
        p2 = np.mean(circxcorr(xr, g) ** 2)
        rel = abs(p1 - p2) / p1
        worst = max(worst, rel)
        nm = "low-pass" if i == 0 else f"oriented {int(np.rad2deg((i-1)*np.pi/3))} deg"
        print(f"  {nm:<26s} {p1:13.6e} {p2:15.6e} {rel:11.3e}")
    report("V7", "max rel. change of P_b under phase randomisation", worst)

    def kappa(x, ge, go):
        a = circxcorr(x, ge)
        b = circxcorr(x, go)
        A = np.sqrt(a * a + b * b)
        return float(A.mean() / np.sqrt((A * A).mean()))

    ge = dog2(k, sig, theta)
    ge = ge - ge.mean()
    go = dog1(k, sig, theta)
    print(f"\n  Phase-coherence ratio kappa = mean[A] / sqrt(mean[A^2]),"
          f" A = sqrt(a^2+b^2):")
    kr, ks = kappa(x, ge, go), kappa(xr, ge, go)
    print(f"    rain streaks            kappa = {kr:.5f}")
    print(f"    phase-randomised        kappa = {ks:.5f}")
    print(f"    separation              d     = {ks - kr:+.5f} "
          f"({100*(ks-kr)/kr:+.1f} %)")
    measure("V7", "kappa gap, rain vs phase-randomised (identical P_b)",
            abs(ks - kr))

    def coherence(x, k=11, sig=2.75):
        gx = dog1(k, sig, 0.0)
        gy = dog1(k, sig, np.pi / 2)
        u, v = circxcorr(x, gx), circxcorr(x, gy)
        blur = gauss2(9, 2.0)
        blur /= blur.sum()
        Juu = circxcorr(u * u, blur)
        Jvv = circxcorr(v * v, blur)
        Juv = circxcorr(u * v, blur)
        num = np.sqrt((Juu - Jvv) ** 2 + 4 * Juv ** 2)
        den = Juu + Jvv + 1e-12
        return float((num / den).mean())

    cr, cs = coherence(x), coherence(xr)
    print("\n  Structure-tensor coherence (lam1-lam2)/(lam1+lam2), mean over pixels.")
    print("  The structure tensor is QUADRATIC in the signal, so like P_b it is a")
    print("  second-moment statistic, and it turns out to be near phase-blind too:")
    print(f"    rain streaks            coh   = {cr:.5f}")
    print(f"    phase-randomised        coh   = {cs:.5f}")
    print(f"    separation              d     = {cr - cs:+.5f} "
          f"({100*(cr-cs)/cs:+.1f} %)  -- NOT a phase statistic")
    measure("V7", "coherence gap, rain vs phase-randomised (quadratic: ~0)",
            abs(cr - cs))
    ci = np.mean([coherence(powerlaw_field(128, 2.0, RNG)) for _ in range(6)])
    cw = np.mean([coherence(powerlaw_field(128, 0.0, RNG)) for _ in range(6)])
    ca = np.mean([coherence(rain_field(128, np.deg2rad(70.0), RNG)) for _ in range(6)])
    print("\n  What coherence DOES separate is ANISOTROPY, the other half:")
    print(f"    white noise (isotropic)   coh = {cw:.5f}")
    print(f"    1/f^2 field (isotropic)   coh = {ci:.5f}")
    print(f"    rain streaks (aniso.)     coh = {ca:.5f}")
    measure("V7", "coherence gap, rain vs 1/f^2 isotropic (anisotropy)",
            abs(ca - ci))
    print("""  The two statistics are COMPLEMENTARY and neither substitutes for the
  other: kappa reads phase at fixed spectrum, coherence reads anisotropy at
  fixed phase. Band power reads neither beyond the radial envelope.""")


# ===========================================================================
# V8 -- band power is orientation-blind on any isotropic spectrum
# ===========================================================================
def v8():
    head("V8  E[P_b] = (1/(2pi)^2) INT S_x(w) |Ghat_b(w)|^2 dw.  For white x this is"
         "\n    sigma^2 ||g_b||_2^2 -- the FILTER NORM only, not its shape.")
    N = 128
    k, sig = 11, 11 / 4.0
    gs = [dog1(k, sig, b * np.pi / 4.0) for b in range(4)]
    gs = [g / np.linalg.norm(g) for g in gs]      # matched L2 norm, 4 orientations

    trials = 200
    acc = np.zeros(4)
    for _ in range(trials):
        w = RNG.standard_normal((N, N))
        for i, g in enumerate(gs):
            acc[i] += np.mean(circxcorr(w, g) ** 2)
    acc /= trials
    pred = np.array([np.linalg.norm(g) ** 2 for g in gs])
    report("V8", f"E[P_b] vs sigma^2 ||g_b||^2, {trials} white fields (max rel.)",
           float(np.abs(acc - pred).max() / pred.max()), tol=2e-2)

    def spread(maker, reps=40):
        acc = np.zeros(4)
        for _ in range(reps):
            xx = maker()
            acc += np.array([np.mean(circxcorr(xx, g) ** 2) for g in gs])
        p = acc / acc.sum()
        return p, float(p.max() / p.min())

    pw, sw = spread(lambda: powerlaw_field(N, 0.0, RNG))
    pn, sn = spread(lambda: powerlaw_field(N, 2.0, RNG))
    pr, sr = spread(lambda: rain_field(N, np.deg2rad(70.0), RNG))
    print("\n  Normalised band power over 4 EQUAL-NORM orientations, mean of 40")
    print("  fields (uniform = 0.25 each):")
    print(f"    white noise (isotropic)   {np.round(pw, 4)}  max/min = {sw:6.3f}")
    print(f"    1/f^2 field (isotropic)   {np.round(pn, 4)}  max/min = {sn:6.3f}")
    print(f"    rain streaks (aniso.)     {np.round(pr, 4)}  max/min = {sr:6.3f}")
    measure("V8", "orientation separation on white noise (max/min - 1)",
            abs(sw - 1.0))
    measure("V8", "orientation separation on rain streaks (max/min - 1)",
            abs(sr - 1.0))
    print("""  Consequence for symmetry breaking. An L2-matched oriented bank is
  provably indistinguishable in band power on ANY isotropic input, so a gate
  driven by band power cannot separate orientations on denoise or on haze, and
  can on rain. That is the same ordering the project measured from data
  (orientation worth +0.009 dB denoise, +0.001 haze, and the whole geometry
  gain on derain).""")


# ===========================================================================
# V9 -- what a finite quadrature pair actually delivers
# ===========================================================================
def v9():
    head("V9  Quadrature envelope A = sqrt(a^2+b^2): shift-invariance a finite"
         "\n    separable pair actually achieves")
    N = 128
    k, sig = 11, 11 / 4.0
    theta = np.deg2rad(37.0)
    f0 = 1.0 / (2.2 * sig)
    y, x = np.mgrid[0:N, 0:N].astype(np.float64)
    d = x * np.cos(theta) + y * np.sin(theta)

    for name, ge, go in (
        ("Gabor even/odd pair", gabor(k, sig, theta, f0, 0.0) -
         gabor(k, sig, theta, f0, 0.0).mean(), gabor(k, sig, theta, f0, np.pi / 2)),
        ("DoG-2 / DoG-1 pair", dog2(k, sig, theta) - dog2(k, sig, theta).mean(),
         dog1(k, sig, theta)),
    ):
        ge = ge / np.linalg.norm(ge)
        go = go / np.linalg.norm(go)
        env, single = [], []
        for phi in np.linspace(0, 2 * np.pi, 33)[:-1]:
            s = np.cos(2 * np.pi * f0 * d + phi)
            a = circxcorr(s, ge)
            b = circxcorr(s, go)
            env.append(np.sqrt(a * a + b * b)[N // 2, N // 2])
            single.append(abs(a[N // 2, N // 2]))
        env = np.array(env)
        single = np.array(single)
        rip_pair = (env.max() - env.min()) / env.mean()
        rip_one = (single.max() - single.min()) / single.mean()
        print(f"\n  {name}")
        print(f"    envelope ripple over carrier phase, quadrature pair : "
              f"{100*rip_pair:7.3f} %")
        print(f"    same, single filter (no partner)                    : "
              f"{100*rip_one:7.3f} %")

    ge = dog2(k, sig, theta) - dog2(k, sig, theta).mean()
    go = dog1(k, sig, theta)
    xf = rain_field(N, np.deg2rad(70.0), RNG)
    a, b = circxcorr(xf, ge), circxcorr(xf, go)
    A = np.sqrt(a * a + b * b)
    report("V9", "mean[A^2] == P_even + P_odd (energy is recoverable from A)",
           float(abs(np.mean(A ** 2) - np.mean(a ** 2) - np.mean(b ** 2))
                 / np.mean(A ** 2)))
    print("""  So mean[A^2] adds nothing to band power -- it IS band power. The
  phase information lives in the distribution of A, not its second moment;
  mean[A]/sqrt(mean[A^2]) (V7) is the cheapest scalar that reads it, and it
  needs only Conv, Mul, Add, Sqrt, GlobalAveragePool and one Div.""")


# ===========================================================================
# V10 -- dilation replicates the passband
# ===========================================================================
def v10():
    head("V10  Dilation by d maps Ghat(w) -> Ghat(d w): a COMB of d passbands,"
         "\n     not a wider band")
    N = 64
    base = dog1(3, 0.8, np.deg2rad(37.0))
    d = 5
    K = 2 * d + 1
    dil = np.zeros((K, K))
    dil[::d, ::d] = base
    Hd = dtft_grid(dil, N)
    Hb = dtft_grid(base, N)
    idx = (np.arange(N) * d) % N
    report("V10", f"max |Ghat_dilated(w) - Ghat_base(d w)|, d={d}",
           float(np.abs(Hd - Hb[np.ix_(idx, idx)]).max()))

    fy, fx = fftfreq(N)[:, None], fftfreq(N)[None, :]
    rr = np.sqrt(fy ** 2 + fx ** 2)
    principal = rr <= (0.5 / d)
    P = np.abs(Hd) ** 2
    frac = P[principal].sum() / P.sum()
    dense = dog1(K, K / 4.0, np.deg2rad(37.0))
    Pdense = np.abs(dtft_grid(dense, N)) ** 2
    fracd = Pdense[principal].sum() / Pdense.sum()
    print(f"\n  support 11 x 11, both:")
    print(f"    3x3 dilated by 5 : response energy inside |f| <= 1/(2d) = "
          f"{100*frac:6.2f} %  (rest is aliased replicas)")
    print(f"    dense 11 x 11    : same measure                      = "
          f"{100*fracd:6.2f} %")
    print("""  Dilation buys support at 9 taps but the extra support is a periodic
  replication of a SMALL kernel, so the 'band' is d disjoint lobes. That
  violates the band semantics of V1-V2 (bands must tile the plane once) and it
  is why dilation is not the cheap route to large oriented support here.""")


# ===========================================================================
# V11 -- conditioning of the gate input and sigmoid saturation
# ===========================================================================
def v11():
    head("V11  5.4-5.9 decades of squared power into a sigmoid: where the decades"
         "\n     come from, and what removes them")
    N = 128
    k = 7
    sig = max(k / 4.0, 0.8)
    g0 = gauss2(k, sig)
    g0 = g0 / g0.sum()                                   # repo init, band 0
    bank = [g0]
    for b in range(1, 4):
        a = dog1(k, sig, (b - 1) * np.pi / 3.0)
        a = a - a.mean()
        bank.append(a / np.abs(a).sum())                 # repo init, bands 1..3
    norms = np.array([np.linalg.norm(g) ** 2 for g in bank])
    dec_bank = np.log10(norms.max() / norms.min())

    C = 24
    base = [powerlaw_field(N, 2.0, RNG) for _ in range(C)]
    P1 = np.array([[np.mean(circxcorr(f, g) ** 2) for g in bank] for f in base])
    dec_spec = np.log10(P1.mean(0).max() / P1.mean(0).min())

    print("  Attribution of the dynamic range, each factor measured separately:")
    print(f"    (a) the bank's own ||g_b||_2^2 spread at the repo init : "
          f"{dec_bank:5.2f} decades")
    print(f"        norms = {np.round(norms, 6)}")
    print(f"    (b) a 1/f^2 spectrum seen through those 4 bands        : "
          f"{dec_spec:5.2f} decades")
    print("""    (a) is negligible and (b) is under one decade, so NEITHER the bank nor
    the spectrum can produce 5.4-5.9. The rest must come from the spread of
    per-channel feature scale at an un-normalised decoder stage, which enters
    P as the SQUARE of the amplitude spread:""")
    print(f"\n    {'per-channel amplitude spread':<38s} {'decades of raw P':>18s}")
    chosen = None
    for amp_dec in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        ca = 10 ** RNG.uniform(-amp_dec / 2, amp_dec / 2, C)
        Pc = P1 * (ca ** 2)[:, None]
        d = np.log10(Pc.max() / Pc.min())
        flag = ""
        if 5.4 <= d <= 5.9 and chosen is None:
            chosen, flag = Pc, "   <-- matches the measured 5.4-5.9"
        print(f"    +/-{amp_dec/2:.2f} decades of amplitude            "
              f"{d:16.2f}{flag}")
    if chosen is None:
        chosen = P1 * (10 ** RNG.uniform(-1.35, 1.35, C) ** 2)[:, None]
    P = chosen
    print(f"\n  Working point: raw P spans {np.log10(P.max()/P.min()):.2f} decades"
          f" over B*C = {4*C} slots.")

    stages = {
        "raw P (what the block feeds its sigmoid today)": P,
        "P / ||g_b||^2  (filter-norm; a constant, folds into the weights)":
            P / norms[None, :],
        "P / mean_b P   (per-channel simplex; ReduceMean + Div)":
            P / P.mean(1, keepdims=True),
        "sqrt(P) / mean_b sqrt(P)  (per-channel RMS simplex; + Sqrt)":
            np.sqrt(P) / np.sqrt(P).mean(1, keepdims=True),
    }
    print(f"\n  {'transform of the GAIN-PATH input':<64s} {'decades':>8s}")
    for name, Q in stages.items():
        print(f"  {name:<64s} {np.log10(Q.max()/Q.min()):8.2f}")

    def gate_slopes(Q, seed):
        r = np.random.default_rng(seed)
        BC = Q.size
        red = max(BC // 4, 8)
        W1 = r.standard_normal((red, BC)) / np.sqrt(BC)
        W2 = r.standard_normal((BC, red)) / np.sqrt(red)
        z = W2 @ np.maximum(W1 @ Q.reshape(-1), 0.0)
        sg = 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))
        return sg * (1.0 - sg)

    print("\n  Sigmoid slope s(1-s) at a standard-init squeeze/excite head, 8 seeds:")
    print(f"  {'gain-path input':<64s} {'mean slope':>11s} {'frac<1e-4':>10s}")
    for name, Q in stages.items():
        sl = np.concatenate([gate_slopes(Q, sd) for sd in range(8)])
        print(f"  {name:<64s} {sl.mean():11.3e} {np.mean(sl < 1e-4):10.3f}")
    print("""
  Reading. The dominant term is per-channel scale, not the bank and not the
  spectrum, so the effective normalisation is the one taken WITHIN a channel
  across bands -- P_bc / mean_b P_bc. It is scale-free by construction, it is
  exactly the quantity the gate should condition on (which band of THIS channel
  is hot), and it costs one ReduceMean and one Div, both already in the
  baseline graph. A saturated sigmoid is the same failure as V12's
  index-assigned mask: the predictor is wired but its Jacobian is numerically
  zero. Every transform above lives on the GAIN path, never between the
  branches and the linear sum.""")


# ===========================================================================
# V12 -- the zero-gradient trap
# ===========================================================================
def v12():
    head("V12  Index-assigned masks have derivative 0 almost everywhere")
    print("""  AdaIR net/model.py:343-350 builds its mask as
        h_ = (h//n * threshold).int();  mask[..., h//2-h_:h//2+h_, ...] = 1
  threshold reaches the graph ONLY through an integer slice bound, so the map
  threshold -> mask is piecewise constant and rate_conv receives exactly zero
  gradient. Reproduced here symbolically.""")
    n = 128
    taus = np.linspace(0.0, 1.0, 2001)
    print(f"\n  {'feature h':>10s} {'h//n':>6s} {'distinct masks over tau in [0,1]':>34s}"
          f" {'d mask/d tau != 0':>19s}")
    for h in (32, 64, 128, 256, 512):
        hn = h // n
        hs = np.floor(hn * taus).astype(int)
        distinct = len(np.unique(hs))
        nz = int(np.count_nonzero(np.diff(hs)))
        print(f"  {h:10d} {hn:6d} {distinct:34d} {nz:19d} / {len(taus)-1}")
    hs = np.floor((64 // n) * taus).astype(int)
    report("V12", "AdaIR mask at h=64: max |d mask / d tau| over 2000 steps",
           float(np.abs(np.diff(hs)).max()), tol=0.0)

    u = np.linspace(0, 1, 257)
    for tau_soft in (0.05,):
        alphas = np.linspace(0.05, 0.95, 501)
        Ms = np.stack([1.0 / (1.0 + np.exp(-(a - u) / tau_soft)) for a in alphas])
        dM = np.abs(np.diff(Ms, axis=0)).sum(1) / (alphas[1] - alphas[0])
        print(f"\n  Soft separable mask sigmoid((alpha-u)/tau), tau={tau_soft}:")
        print(f"    min over alpha of sum_u |dM/dalpha| = {dM.min():.4f}  (never 0)")
        measure("V12", "soft mask: min_alpha sum_u |dM/dalpha| (want >> 0)",
                float(dM.min()))


# ===========================================================================
# V13 -- MAC cost model, validated against the two measured gate numbers
# ===========================================================================
def v13():
    head("V13  MAC cost model for the two highest-resolution decoder stages")
    STAGES = ((48, 128, 128), (24, 256, 256))     # (C, H, W) -- w24 student_v3
    BASE = 9.3275e9
    S = sum(C * H * W for C, H, W in STAGES)
    OUT = sum(C * C * H * W for C, H, W in STAGES)
    print(f"  sum_s C_s H_s W_s          S   = {S:,}")
    print(f"  output 1x1 projections    OUT  = {OUT:,}")
    print(f"  baseline MACs @256^2           = {BASE/1e9:.4f} G\n")

    def cost(bank_macs_per_cp, B):
        return bank_macs_per_cp * S + B * S + OUT      # bank + grouped merge + out

    def pct(m):
        return 100.0 * m / BASE

    rows = []
    for k in (7, 11):
        rows.append((f"dense depthwise, B=4, k={k}", cost(4 * k * k, 4)))
    for meas, name in ((5.87, "dense k=7"), (13.15, "dense k=11")):
        k = 7 if "7" in name else 11
        pred = pct(cost(4 * k * k, 4))
        report("V13", f"predicted vs gate-measured MAC delta, {name}"
                      f" ({pred:.2f}% vs {meas:.2f}%)", abs(pred - meas), tol=0.02)

    print(f"\n  {'option':<52s} {'bank MACs':>12s} {'total d':>10s} {'tier':>8s}")
    opts = [
        ("dense depthwise B=4 k=7   (arms as run)", 4 * 49, 4),
        ("dense depthwise B=4 k=11  (records prefer)", 4 * 121, 4),
        ("dense depthwise B=4 k=3", 4 * 9, 4),
        ("3x3 dilated d=5 (support 11) B=4  [ALIASED, V10]", 4 * 9, 4),
        ("cascade 5 x 3x3 (support 11) B=4", 4 * 45, 4),
        ("rank-1 separable B=4 k=11  [axis-aligned only, V4]", 4 * 2 * 11, 4),
        ("rank-2 separable B=4 k=7", 4 * 2 * 2 * 7, 4),
        ("rank-2 separable B=4 k=11  [any orientation, exact]", 4 * 2 * 2 * 11, 4),
        ("rank-2 separable B=4 k=15", 4 * 2 * 2 * 15, 4),
        ("rank-3 separable B=4 k=11  [+ DoG-2 even atoms]", 4 * 2 * 3 * 11, 4),
        ("rank-2 sep. B=4 k=11 + 3 quadrature partners, full res", 7 * 2 * 2 * 11, 4),
        ("rank-2 sep. B=4 k=7  + 3 quadrature partners, full res", 7 * 2 * 2 * 7, 4),
        ("rank-2 sep. B=3 k=11 + 2 quadrature partners, full res", 5 * 2 * 2 * 11, 3),
        ("rank-2 sep. B=4 k=11 + 3 partners at 1/2 res (1/4 cost)",
         4 * 2 * 2 * 11 + (3 * 2 * 2 * 11) // 4, 4),
        ("rank-2 sep. B=4 k=15 + 3 partners at 1/2 res (1/4 cost)",
         4 * 2 * 2 * 15 + (3 * 2 * 2 * 15) // 4, 4),
        ("steerable 1+2 (13 ranks) + FREE complement band, k=7",
         2 * 7 * 13, 6),
        ("steerable 1+2 (13 ranks) + FREE complement band, k=9",
         2 * 9 * 13, 6),
        ("steerable 1+2 (13 ranks) + FREE complement band, k=11",
         2 * 11 * 13, 6),
        ("  + 3 Gabor quadrature pairs at 1/2 res, k=7",
         2 * 7 * 13 + (2 * 7 * 12) // 4, 6),
        ("  + 3 Gabor quadrature pairs at 1/2 res, k=9",
         2 * 9 * 13 + (2 * 9 * 12) // 4, 6),
        ("  + 3 Gabor quadrature pairs at 1/2 res, k=11",
         2 * 11 * 13 + (2 * 11 * 12) // 4, 6),
    ]
    for name, per_cp, B in opts:
        m = cost(per_cp, B)
        p = pct(m)
        tier = ("<=97x" if p <= 0.4313 else "<=95x" if p <= 2.5457
                else "<=90x" if p <= 8.2427 else "<75x")
        flag = "" if p <= 8.0 else "   OVER GATE BUDGET"
        print(f"  {name:<52s} {per_cp*S/1e6:10.1f} M {p:9.3f}% {tier:>8s}{flag}")
    print("""  Quadrature partners feed the GAIN path only (a square root of a sum of
  squares is not linear), so they sit OUTSIDE the merge-path bank: the C5
  exact-merge test applies to the B merge-path branches alone. Being a pooled
  statistic, the partners may also run at half resolution for a quarter of the
  cost -- Resize and AveragePool are both in ALLOWED.

  Merge is a PROOF obligation, not a deployment step. Both forms are Conv, so
  the op-type DIFF is zero either way; merging a rank-2 separable k=11 bank
  into one 11x11 conv throws away 2.75x of the saving. Keep it factored and
  use the merge only to discharge the C5 equivalence test.""")


# ===========================================================================
# V14 -- exact merge of a rank-r separable bank
# ===========================================================================
def v14():
    head("V14  A rank-r separable branch merges EXACTLY into one k x k conv")
    k = 7
    p = k // 2
    x = np.zeros((9, 9))
    x[0, :] = 1.0
    x[:, 0] = 1.0
    x[-1, :] = -1.0
    x[:, -1] = 2.0
    x[4, 4] = 3.0                                        # boundary-dominated
    branches = []
    for _ in range(2):
        w1 = RNG.standard_normal((k, 1))
        w2 = RNG.standard_normal((1, k))
        branches.append((w1, w2))

    fact = sum(xcorr2(xcorr2(x, w1, (p, p)), w2, (0, 0)) for w1, w2 in branches)
    merged = sum(equiv_kernel_fullconv(w1, w2) for w1, w2 in branches)
    direct = xcorr2(x, merged, (p, p))
    report("V14", "rank-2 separable, correct flip + p1+p2 padding: max|diff|",
           float(np.abs(fact - direct).max()), tol=1e-12)

    w1, w2 = branches[0]
    one_fact = xcorr2(xcorr2(x, w1, (p, p)), w2, (0, 0))
    h2, s2 = w2.shape
    w1p = np.pad(w1, ((h2 - 1, h2 - 1), (s2 - 1, s2 - 1)))
    noflip = xcorr2(x, xcorr2(w1p, w2), (p, p))          # WRONG: no kernel flip
    measure("V14", "TRAP a error: no kernel flip, (k,1)x(1,k) branch",
            float(np.abs(one_fact - noflip).max()))
    # TRAP b only bites when the two factors OVERLAP in the same axis, which is
    # why the gate's reference stub carries a (3,k-2) x (k-2,3) branch.
    v1o = RNG.standard_normal((3, k - 2))
    v2o = RNG.standard_normal((k - 2, 3))
    q1 = (1, (k - 3) // 2)
    q2 = ((k - 3) // 2, 1)
    good = xcorr2(xcorr2(x, v1o, (q1[0] + q2[0], q1[1] + q2[1])), v2o, (0, 0))
    bad = xcorr2(xcorr2(x, v1o, q1), v2o, q2)
    ref = xcorr2(x, equiv_kernel_fullconv(v1o, v2o), (p, p))
    report("V14", "overlapping (3,5)x(5,3) branch, p1+p2 then 0: max|diff|",
           float(np.abs(good - ref).max()), tol=1e-12)
    measure("V14", "TRAP b error: same-pad each step, overlapping factors",
            float(np.abs(bad - ref).max()))
    print("""  Both traps are silent on an interior-only test with symmetric kernels,
  which is why the residual above is measured at a boundary-dominated input.""")

    k11, sig = 11, 11 / 4.0
    th = np.deg2rad(37.0)
    target = dog1(k11, sig, th)
    U, s, Vt = np.linalg.svd(target)
    rec = sum(s[i] * np.outer(U[:, i], Vt[i]) for i in range(2))
    report("V14", "rank-2 SVD factorisation of the oriented atom: max|diff|",
           float(np.abs(rec - target).max()))
    br = [(np.sqrt(s[i]) * U[:, i:i + 1], np.sqrt(s[i]) * Vt[i:i + 1]) for i in range(2)]
    xx = RNG.standard_normal((13, 13))
    pp = k11 // 2
    f2 = sum(xcorr2(xcorr2(xx, w1, (pp, pp)), w2, (0, 0)) for w1, w2 in br)
    d2 = xcorr2(xx, target, (pp, pp))
    report("V14", "oriented atom run as 2 separable branches == dense k=11 conv",
           float(np.abs(f2 - d2).max()))


# ===========================================================================
# V15 -- steerability, bank independence, and the complement band
# ===========================================================================
def gram(kernels):
    K = np.stack([k.reshape(-1) for k in kernels])
    K = K / np.linalg.norm(K, axis=1, keepdims=True)
    return K @ K.T


def v15():
    head("V15  Steerability, bank linear independence, and the free complement band")
    k, sig = 11, 11 / 4.0

    print("  (a) Steering identities -- the oriented atom at ANY angle is a fixed")
    print("      linear combination of a finite basis (Freeman-Adelson).")
    b1 = [dog1(k, sig, 0.0), dog1(k, sig, np.pi / 2)]
    worst = 0.0
    for deg in range(0, 180, 7):
        th = np.deg2rad(deg)
        rec = np.cos(th) * b1[0] + np.sin(th) * b1[1]
        worst = max(worst, np.abs(rec - dog1(k, sig, th)).max())
    report("V15", "DoG-1(th) = cos(th) D0 + sin(th) D90   (2-dim basis)",
           float(worst))

    ths2 = [0.0, np.pi / 3, 2 * np.pi / 3]
    b2 = [dog2(k, sig, t) for t in ths2]
    worst = 0.0
    for deg in range(0, 180, 7):
        th = np.deg2rad(deg)
        co = [(1.0 / 3.0) * (1 + 2 * np.cos(2 * (th - tj))) for tj in ths2]
        rec = sum(c * a for c, a in zip(co, b2))
        worst = max(worst, np.abs(rec - dog2(k, sig, th)).max())
    report("V15", "DoG-2(th) = sum_j (1/3)(1+2cos2(th-th_j)) D2_j  (3-dim)",
           float(worst))

    print("""
  (b) Consequence for the CURRENT init. It uses B-1 = 3 first-order oriented
  atoms at 0, 60, 120 deg. By (a) they live in a 2-dimensional space, so they
  are linearly DEPENDENT: the bank is rank-deficient even after the layout bug
  is fixed. Gram spectra (normalised kernels, one channel):""")
    lp = gauss2(k, sig)
    lp = lp / lp.sum()
    banks = {
        "buggy layout: 4 identical copies of one filter":
            [dog1(k, sig, 0.0)] * 4,
        "repo init as fixed: LP + DoG1 at 0/60/120":
            [lp] + [dog1(k, sig, b * np.pi / 3) for b in range(3)],
        "orders 1+2 steerable: LP + D1(0,90) + D2(0,60,120)":
            [lp] + b1 + b2,
    }
    print(f"\n  {'bank':<52s} {'lam_min':>10s} {'max|off|':>10s} {'rank':>6s}")
    for name, ks in banks.items():
        G = gram(ks)
        ev = np.linalg.eigvalsh(G)
        off = np.abs(G - np.diag(np.diag(G))).max()
        rk = int(np.linalg.matrix_rank(np.stack([a.reshape(-1) for a in ks]),
                                       tol=1e-10))
        print(f"  {name:<52s} {ev.min():10.3e} {off:10.4f} {rk:6d}")
    G = gram(banks["repo init as fixed: LP + DoG1 at 0/60/120"])
    measure("V15", "lam_min of the FIXED repo init Gram (still degenerate)",
            float(np.linalg.eigvalsh(G).min()))
    G = gram(banks["orders 1+2 steerable: LP + D1(0,90) + D2(0,60,120)"])
    measure("V15", "lam_min of the orders-1+2 steerable Gram",
            float(np.linalg.eigvalsh(G).min()))

    print("""
  (c) The complement band. Define band 0 as the residual,
        g_0 = delta - sum_{b>=1} g_b,
  and the partition of unity holds EXACTLY for arbitrary learnable oriented
  atoms, with band 0 costing one Sub and no convolution at all.""")
    atoms = b1 + b2
    delta = np.zeros((k, k))
    delta[k // 2, k // 2] = 1.0
    g0 = delta - sum(atoms)
    report("V15", "complement construction: max |sum_b g_b - delta|",
           float(np.abs(g0 + sum(atoms) - delta).max()))
    N = 64
    x = powerlaw_field(N, 2.0, RNG)
    ys = [circxcorr(x, a) for a in atoms]
    rec = (x - sum(ys)) + sum(ys)
    report("V15", "band 0 as x - sum_b y_b: max |sum_b y_b - x|",
           float(np.abs(rec - x).max()))
    print("""  So the recommended bank is: 5 learnable oriented atoms spanning the
  orders-1 and -2 steerable spaces, plus a residual band that is free. It is
  linearly independent at step 0 (b), it covers EVERY orientation exactly (a),
  it partitions unity exactly (c), and every atom is rank 2 or 3, so it runs
  separably (V4).""")


def main():
    print(__doc__.split("Sections")[0].strip())
    print(f"\nnumpy {np.__version__}, dtype float64, seed 20260907")
    bands = v1()
    v2(bands)
    v3(bands)
    v4()
    v5()
    v6()
    v7()
    v8()
    v9()
    v10()
    v11()
    v12()
    v13()
    v14()
    v15()

    head("SUMMARY OF RESIDUALS")
    for sec, claim, r in RESULTS:
        print(f"  {sec:<4s} {claim:<62s} {r:.4e}")


if __name__ == "__main__":
    main()
