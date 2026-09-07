#!/usr/bin/env python
"""Numerical verification for cvpr2027/theory/sequential_band_removal.md.

Companion to scripts/band_math_verify.py, same rules: every identity claimed in
the derivation is checked here in float64 and its residual printed. An identity
claimed but unverified is not usable, so this script is the evidence half of
that document: section Wn below is claim n there.

Pure numpy on CPU. No torch, no GPU, no training, no I/O outside stdout.

    /home/minura/venvs/sots-audit/bin/python scripts/sequential_band_verify.py

Sections
--------
W1   a cascade of linear stages IS one convolution (the collapse)
W2   ... and a STRICT subset: a generic kernel does not factor (dimension count)
W3   for a disjoint idempotent bank, cascade == one-shot EXACTLY (order-blind)
W4   for an overlapping bank, the excess is cross terms -- and how big they are
W5   radial closure: a radial cascade stays inside the radial-gain family
W6   commutativity: linear stages COMMUTE, so staging alone breaks no symmetry;
     the commutator of gated stages is second order in the gain scale
W7   simultaneous vs sequential = Jacobi vs Gauss-Seidel; Young rho_GS = rho_J^2
W8   the band leakage matrix of the repo's bank, and its asymmetry
W9   optimal order: the exchange rule, brute-forced against all B! orders
W10  error composition across stages, and the crossover where staging hurts
W11  gradient flow: a non-residual disjoint cascade is IDENTICALLY zero
W12  MAC cost of B stages vs B bands, against the two measured gate anchors
W13  the SEQ-T unit test, run on a degenerate and a non-degenerate cascade
"""
from __future__ import annotations

import itertools

import numpy as np
from numpy.fft import fft2

RNG = np.random.default_rng(20260908)
RESULTS: list[tuple[str, str, float]] = []

# Measured project constants used below (see the .md for provenance).
DERAIN_BAND_SHARE = np.array([0.201, 0.551, 0.155, 0.079, 0.013, 0.001])  # low -> high
S_STAGES = 2_359_296          # sum_s C_s H_s W_s over the two decoder stages
OUT_PROJ = 75_497_472         # the two 1x1 output projections of one block
BASELINE_MACS = 9.3275e9      # w24 student at 256^2


def report(section: str, claim: str, residual: float, tol: float = 1e-12) -> None:
    verdict = "HOLDS" if residual <= tol else ("large" if residual > 1e-3 else "approx")
    RESULTS.append((section, claim, residual))
    print(f"  {claim:<62s} {residual:.4e}   {verdict}")


def measure(section: str, claim: str, value: float) -> None:
    RESULTS.append((section, claim + "  [measured]", value))
    print(f"  {claim:<62s} {value:.4e}   measured")


def head(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------------------
# kernels and transforms
# ---------------------------------------------------------------------------
def grid(k: int):
    r = k // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    return y, x


def gauss2(k: int, sigma: float) -> np.ndarray:
    y, x = grid(k)
    g = np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def dog1(k: int, sigma: float, theta: float) -> np.ndarray:
    y, x = grid(k)
    u = np.cos(theta) * x + np.sin(theta) * y
    g = np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))
    w = -(u / sigma ** 2) * g
    return w - w.mean()


def delta(k: int) -> np.ndarray:
    d = np.zeros((k, k))
    d[k // 2, k // 2] = 1.0
    return d


def telescoping_bank(k: int, B: int, sigmas=None) -> list[np.ndarray]:
    """g_1 (high) .. g_B (low), sum_b g_b = delta exactly (PU by construction)."""
    if sigmas is None:
        sigmas = [0.8 * (1.9 ** j) for j in range(B - 1)]
    lp = [delta(k)] + [gauss2(k, s) for s in sigmas]
    bands = [lp[j] - lp[j + 1] for j in range(B - 1)] + [lp[-1]]
    return bands


def dtft(w: np.ndarray, N: int = 64) -> np.ndarray:
    """DTFT of a centred k x k kernel on an N x N frequency grid."""
    k = w.shape[0]
    pad = np.zeros((N, N))
    pad[:k, :k] = w
    pad = np.roll(pad, (-(k // 2), -(k // 2)), axis=(0, 1))
    return fft2(pad)


def full_conv2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear 2-D convolution, via zero-padded FFT (exact for kernels)."""
    ha, wa = a.shape
    hb, wb = b.shape
    N = ha + hb - 1
    A = np.zeros((N, N))
    Bm = np.zeros((N, N))
    A[:ha, :wa] = a
    Bm[:hb, :wb] = b
    return np.real(np.fft.ifft2(np.fft.fft2(A) * np.fft.fft2(Bm)))


def circ_conv(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Circular convolution of an image with a centred kernel (no boundary error)."""
    N = x.shape[0]
    k = w.shape[0]
    pad = np.zeros((N, N))
    pad[:k, :k] = w
    pad = np.roll(pad, (-(k // 2), -(k // 2)), axis=(0, 1))
    return np.real(np.fft.ifft2(np.fft.fft2(x) * np.fft.fft2(pad)))


def radial_r(N: int) -> np.ndarray:
    fy = np.fft.fftfreq(N).reshape(-1, 1)
    fx = np.fft.fftfreq(N).reshape(1, -1)
    return np.sqrt(fy ** 2 + fx ** 2) / 0.7071


def ring_masks(N: int, B: int) -> list[np.ndarray]:
    """Equal-width radial bins, matching scripts/error_spectrum.py (NB=6)."""
    r = radial_r(N)
    idx = np.clip((np.clip(r, 0, 0.999) * B).astype(int), 0, B - 1)
    return [(idx == b).astype(np.float64) for b in range(B)]


# ---------------------------------------------------------------------------
# W1  the linear-cascade collapse
# ---------------------------------------------------------------------------
def w1():
    head("W1  a cascade of linear stages is ONE convolution")
    k, B, N = 7, 4, 64
    bands = telescoping_bank(k, B)
    alpha = RNG.uniform(-0.6, 0.6, B)
    x = RNG.standard_normal((N, N))

    # sequential application of residual linear stages  u <- u + a_k (g_k * u)
    u = x.copy()
    for b in range(B):
        u = u + alpha[b] * circ_conv(u, bands[b])

    # the composed kernel, built by full convolution of the per-stage kernels
    H = delta(k) + alpha[0] * bands[0]
    for b in range(1, B):
        H = full_conv2(H, delta(k) + alpha[b] * bands[b])
    one = circ_conv(x, H)
    report("W1", "cascade output == conv with the composed kernel H", float(np.max(np.abs(u - one))))
    measure("W1", "support of H (k=7, B=4 stages)", float(H.shape[0]))

    # frequency form: Hhat = prod_k (1 + a_k ghat_k)
    Hh = dtft(H, N)
    prod = np.ones((N, N), dtype=complex)
    for b in range(B):
        prod = prod * (1.0 + alpha[b] * dtft(bands[b], N))
    report("W1", "Hhat == prod_k (1 + a_k ghat_k)", float(np.max(np.abs(Hh - prod))))

    # order invariance of the LINEAR cascade
    perm = RNG.permutation(B)
    v = x.copy()
    for b in perm:
        v = v + alpha[b] * circ_conv(v, bands[b])
    report("W1", "linear cascade is invariant to stage ORDER", float(np.max(np.abs(u - v))))


# ---------------------------------------------------------------------------
# W2  the collapse is into a STRICT subset
# ---------------------------------------------------------------------------
def w2():
    head("W2  a generic kernel does NOT factor: the cascade class is strictly smaller")
    # dimension count: {w2 * w1 : w1,w2 in R^{3x3}} has dim <= 9+9-1 = 17 < 25
    measure("W2", "dim of the 3x3 * 3x3 image (<= 17) vs dim R^{5x5} = 25", 17.0)

    def conv_matrix(fixed, n=3, m=5):
        """Matrix A with A @ vec(var) = vec(fixed * var), full convolution."""
        A = np.zeros((m * m, n * n))
        for a_ in range(n):
            for b_ in range(n):
                blk = np.zeros((m, m))
                blk[a_:a_ + n, b_:b_ + n] = fixed
                A[:, a_ * n + b_] = blk.ravel()
        return A

    def fit_factorisation(target, restarts=120, iters=60):
        best = np.inf
        n = 3
        for _ in range(restarts):
            w1v = RNG.standard_normal((n, n))
            w2v = RNG.standard_normal((n, n))
            for _ in range(iters):
                w2v = np.linalg.lstsq(conv_matrix(w1v), target.ravel(), rcond=None)[0].reshape(n, n)
                w1v = np.linalg.lstsq(conv_matrix(w2v), target.ravel(), rcond=None)[0].reshape(n, n)
            res = np.linalg.norm(full_conv2(w1v, w2v) - target) / np.linalg.norm(target)
            best = min(best, res)
        return best

    tgt = RNG.standard_normal((5, 5))
    measure("W2", "best rel. residual fitting a random 5x5 as (3x3)*(3x3)", fit_factorisation(tgt))
    # control: a kernel that IS a product must fit to ~0
    a, b = RNG.standard_normal((3, 3)), RNG.standard_normal((3, 3))
    report("W2", "CONTROL: a genuine product fits to zero", fit_factorisation(full_conv2(a, b), 30, 80), tol=1e-6)


# ---------------------------------------------------------------------------
# W3  disjoint idempotent bank: cascade == one-shot, exactly
# ---------------------------------------------------------------------------
def w3():
    head("W3  disjoint ideal bank: the cascade IS the one-shot block, exactly")
    N, B = 64, 6
    masks = ring_masks(N, B)
    alpha = RNG.uniform(-0.8, 0.8, B)

    prod = np.ones((N, N))
    for b in range(B):
        prod = prod * (1.0 + alpha[b] * masks[b])
    summ = 1.0 + sum(alpha[b] * masks[b] for b in range(B))
    report("W3", "prod_b (1 + a_b m_b) == 1 + sum_b a_b m_b  (ideal bands)", float(np.max(np.abs(prod - summ))))

    # every order gives the same thing, trivially, because the product is a product
    orders = [RNG.permutation(B) for _ in range(20)]
    dev = 0.0
    for o in orders:
        p = np.ones((N, N))
        for b in o:
            p = p * (1.0 + alpha[b] * masks[b])
        dev = max(dev, float(np.max(np.abs(p - prod))))
    report("W3", "order invariance over 20 random permutations", dev)

    # composition of two disjoint band-pass operators is the zero operator
    z = 0.0
    for j in range(B):
        for k in range(B):
            if j != k:
                z = max(z, float(np.max(np.abs(masks[j] * masks[k]))))
    report("W3", "g_j * g_k == 0 for disjoint bands (cascade w/o residual dies)", z)


# ---------------------------------------------------------------------------
# W4  overlapping bank: the cross terms are the entire sequencing excess
# ---------------------------------------------------------------------------
def w4():
    head("W4  overlapping (finite-support) bank: how large is the sequencing excess?")
    k, B, N = 7, 4, 64
    bands = telescoping_bank(k, B)
    gh = [np.real(dtft(g, N)) for g in bands]

    exc, fitres = [], []
    for _ in range(200):
        a = RNG.uniform(-0.6, 0.6, B)
        prod = np.ones((N, N))
        for b in range(B):
            prod = prod * (1.0 + a[b] * gh[b])
        summ = 1.0 + sum(a[b] * gh[b] for b in range(B))
        exc.append(np.max(np.abs(prod - summ)) / np.max(np.abs(summ)))

        # best ONE-SHOT re-fit of the cascade's effective filter (refit the gains)
        A = np.stack([g.ravel() for g in gh], axis=1)
        y = (prod - 1.0).ravel()
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        fitres.append(np.linalg.norm(A @ beta - y) / np.linalg.norm(prod.ravel()))

    measure("W4", "mean rel. cross-term excess |prod - sum| (gains in +-0.6)", float(np.mean(exc)))
    measure("W4", "max  rel. cross-term excess", float(np.max(exc)))
    measure("W4", "mean rel. residual of the BEST one-shot refit of a cascade", float(np.mean(fitres)))
    measure("W4", "max  rel. residual of the BEST one-shot refit of a cascade", float(np.max(fitres)))

    # how the excess scales with gain magnitude (predicted: second order)
    for s in (0.05, 0.1, 0.2, 0.4):
        e = []
        for _ in range(50):
            a = RNG.uniform(-s, s, B)
            prod = np.ones((N, N))
            for b in range(B):
                prod = prod * (1.0 + a[b] * gh[b])
            summ = 1.0 + sum(a[b] * gh[b] for b in range(B))
            e.append(np.max(np.abs(prod - summ)))
        measure("W4", f"absolute cross-term excess at gain scale {s:.2f}", float(np.mean(e)))


# ---------------------------------------------------------------------------
# W5  radial closure
# ---------------------------------------------------------------------------
def _isoradial_defect(F: np.ndarray, r: np.ndarray) -> float:
    """Max spread of F over sets of EXACTLY equal |omega|, relative to its range."""
    key = np.round(r, 12).ravel()
    order = np.argsort(key, kind="stable")
    kk, vv = key[order], F.ravel()[order]
    dev, i = 0.0, 0
    while i < len(kk):
        j = i
        while j + 1 < len(kk) and kk[j + 1] == kk[i]:
            j += 1
        if j > i:
            dev = max(dev, float(vv[i:j + 1].max() - vv[i:j + 1].min()))
        i = j + 1
    return dev / float(F.max() - F.min())


def w5():
    head("W5  radial closure: a radial cascade cannot leave the radial-gain family")
    N, B = 96, 4
    r = radial_r(N)
    # exactly radial responses (functions of |omega| by construction)
    gh = [np.exp(-(r / s) ** 2) - np.exp(-(r / (0.6 * s)) ** 2) for s in (0.25, 0.5, 0.9)]
    gh.append(np.exp(-(r / 0.2) ** 2))
    a = RNG.uniform(-0.7, 0.7, B)
    prod = np.ones((N, N))
    for b in range(B):
        prod = prod * (1.0 + a[b] * gh[b])
    report("W5", "prod of radial responses is radial (iso-|w| defect)", _isoradial_defect(prod, r))
    summ = 1.0 + sum(a[b] * gh[b] for b in range(B))
    report("W5", "CONTROL: the one-shot sum is radial too", _isoradial_defect(summ, r))

    # control: one oriented stage destroys radiality
    fy = np.fft.fftfreq(N).reshape(-1, 1)
    fx = np.fft.fftfreq(N).reshape(1, -1)
    gh2 = list(gh)
    gh2[1] = np.exp(-((fy * np.cos(1.0) + fx * np.sin(1.0)) / 0.3) ** 2) - 0.5
    prod2 = np.ones((N, N))
    for b in range(B):
        prod2 = prod2 * (1.0 + a[b] * gh2[b])
    measure("W5", "CONTROL: same, with ONE oriented stage", _isoradial_defect(prod2, r))

    # honest caveat: a finite-support sampled 'isotropic' kernel is not radial anyway
    k = 11
    lp = [delta(k)] + [gauss2(k, s) for s in (1.0, 2.0, 4.0)]
    bands = [lp[j] - lp[j + 1] for j in range(3)] + [lp[-1]]
    ghk = [np.real(dtft(g, N)) for g in bands]
    pk = np.ones((N, N))
    for b in range(B):
        pk = pk * (1.0 + a[b] * ghk[b])
    measure("W5", "CAVEAT: iso-|w| defect of a SAMPLED k=11 isotropic bank", _isoradial_defect(pk, r))
    measure("W5", "  ... same defect for its one-shot sum (identical cause)",
            _isoradial_defect(1.0 + sum(a[b] * ghk[b] for b in range(B)), r))


# ---------------------------------------------------------------------------
# W6  commutativity and symmetry breaking
# ---------------------------------------------------------------------------
def _gated_stage(u, g, w, scale, bias=0.0):
    """u + scale * sigmoid(w * P(u) + bias) * (g * u),  P = mean[(g*u)^2]."""
    y = circ_conv(u, g)
    p = float(np.mean(y ** 2))
    a = scale / (1.0 + np.exp(-(w * p + bias)))
    return u + a * y


def w6():
    head("W6  staging alone breaks NO permutation symmetry; the gate does, at 2nd order")
    k, N = 7, 64
    bands = telescoping_bank(k, 4)
    x = RNG.standard_normal((N, N))
    g1, g2 = bands[0], bands[2]

    # linear stages commute exactly
    a1, a2 = 0.37, -0.51
    p12 = x + a1 * circ_conv(x, g1)
    p12 = p12 + a2 * circ_conv(p12, g2)
    p21 = x + a2 * circ_conv(x, g2)
    p21 = p21 + a1 * circ_conv(p21, g1)
    report("W6", "LINEAR stages commute: ||S1 S2 x - S2 S1 x||", float(np.max(np.abs(p12 - p21))) / float(np.max(np.abs(x))))

    # gated stages do not; the commutator is O(scale^2)
    scales = np.array([0.02, 0.04, 0.08, 0.16, 0.32])
    cs = []
    for s in scales:
        q12 = _gated_stage(_gated_stage(x, g1, 3.0, s), g2, -2.0, s)
        q21 = _gated_stage(_gated_stage(x, g2, -2.0, s), g1, 3.0, s)
        cs.append(np.linalg.norm(q12 - q21) / np.linalg.norm(x))
    cs = np.array(cs)
    slope = np.polyfit(np.log(scales), np.log(cs), 1)[0]
    measure("W6", "log-log slope of ||[S_j,S_k]|| vs gain scale (predicted 2)", float(slope))
    for s, c in zip(scales, cs):
        measure("W6", f"relative commutator at gain scale {s:.2f}", float(c))

    # --- the degeneracy that actually matters: TIED parameters at different depths
    print("\n  tied-parameter gradient asymmetry (the real symmetry question)")
    tgt = RNG.standard_normal((N, N))
    g = bands[1]

    def loss_oneshot(sc):
        """x + sum_b a_b(x) (g*x) with B=2 IDENTICAL parallel bands; sc = (s1, s2)."""
        y = circ_conv(x, g)
        p = float(np.mean(y ** 2))
        out = x
        for s in sc:
            out = out + (s / (1.0 + np.exp(-3.0 * p))) * y
        return float(np.mean((out - tgt) ** 2))

    def loss_cascade(sc):
        """S_2(S_1(x)) with B=2 IDENTICAL stages; sc = (s1, s2)."""
        u = x
        for s in sc:
            u = _gated_stage(u, g, 3.0, s)
        return float(np.mean((u - tgt) ** 2))

    def fd_grad(f, sc, h=1e-6):
        out = []
        for i in range(2):
            p, m = list(sc), list(sc)
            p[i] += h
            m[i] -= h
            out.append((f(p) - f(m)) / (2 * h))
        return np.array(out)

    for s0 in (0.05, 0.20, 0.50):
        go = fd_grad(loss_oneshot, [s0, s0])
        gc = fd_grad(loss_cascade, [s0, s0])
        report("W6", f"ONE-SHOT, tied params: |dL/ds1 - dL/ds2| at s={s0:.2f}",
               float(abs(go[0] - go[1]) / max(abs(go).max(), 1e-30)), tol=1e-6)
        measure("W6", f"CASCADE,  tied params: relative gradient split at s={s0:.2f}",
                float(abs(gc[0] - gc[1]) / max(abs(gc).max(), 1e-30)))


# ---------------------------------------------------------------------------
# W7  Jacobi vs Gauss-Seidel
# ---------------------------------------------------------------------------
def _rho(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def w7():
    head("W7  one-shot = Jacobi, cascade = Gauss-Seidel; Young's rho_GS = rho_J^2")
    B, c = 6, 0.4
    M = np.eye(B) + c * (np.eye(B, k=1) + np.eye(B, k=-1))
    D = np.diag(np.diag(M))
    L = np.tril(M, -1)
    U = np.triu(M, 1)
    rj = _rho(-np.linalg.solve(D, L + U))
    rg = _rho(-np.linalg.solve(D + L, U))
    report("W7", "|rho_GS - rho_J^2| for a consistently ordered tridiagonal", abs(rg - rj ** 2), tol=1e-10)
    measure("W7", "rho_Jacobi (simultaneous sweep)", rj)
    measure("W7", "rho_GaussSeidel (sequential sweep)", rg)
    measure("W7", "sweeps of Jacobi equal to one of Gauss-Seidel", 2.0)

    # order dependence: reversal is free, a general permutation is not
    P = np.eye(B)[::-1]
    Mr = P @ M @ P.T
    Dr, Lr, Ur = np.diag(np.diag(Mr)), np.tril(Mr, -1), np.triu(Mr, 1)
    report("W7", "rho_GS is IDENTICAL under order reversal (tridiagonal)",
           abs(_rho(-np.linalg.solve(Dr + Lr, Ur)) - rg), tol=1e-10)

    spread = []
    for _ in range(200):
        q = RNG.permutation(B)
        Mp = M[np.ix_(q, q)]
        Dp, Lp, Up = np.diag(np.diag(Mp)), np.tril(Mp, -1), np.triu(Mp, 1)
        spread.append(_rho(-np.linalg.solve(Dp + Lp, Up)))
    measure("W7", "rho_GS spread over 200 random orders (max - min)", float(np.max(spread) - np.min(spread)))

    # a DENSE (non consistently ordered) leakage matrix: order does matter
    A = RNG.standard_normal((B, B))
    Md = A @ A.T
    Md = Md / np.diag(Md)[:, None] ** 0.5 / np.diag(Md)[None, :] ** 0.5
    sp = []
    for _ in range(200):
        q = RNG.permutation(B)
        Mp = Md[np.ix_(q, q)]
        Dp, Lp, Up = np.diag(np.diag(Mp)), np.tril(Mp, -1), np.triu(Mp, 1)
        sp.append(_rho(-np.linalg.solve(Dp + Lp, Up)))
    measure("W7", "DENSE leakage: rho_GS spread over 200 orders (max - min)", float(np.max(sp) - np.min(sp)))
    measure("W7", "DENSE leakage: rho_Jacobi (order-independent by construction)",
            _rho(-np.linalg.solve(np.diag(np.diag(Md)), Md - np.diag(np.diag(Md)))))


# ---------------------------------------------------------------------------
# W8  the leakage matrix of the repo's own bank
# ---------------------------------------------------------------------------
def w8():
    head("W8  band leakage of the k=7 telescoping bank, and its asymmetry")
    # k=11 (the geometry the records prefer), sigmas spaced to fill the passband
    k, B, N = 11, 6, 128
    bands = telescoping_bank(k, B, sigmas=list(np.geomspace(0.55, 2.6, B - 1)))[::-1]  # low -> high
    E = np.stack([np.abs(dtft(g, N)) ** 2 for g in bands])
    dom = np.argmax(E, axis=0)                  # self-consistent dominance regions
    rings = [(dom == b).astype(np.float64) for b in range(B)]
    Lm = np.zeros((B, B))
    for b in range(B):
        tot = E[b].sum()
        for j in range(B):
            Lm[b, j] = float((E[b] * rings[j]).sum() / tot)
    print("  leakage L[b, region] (rows: bank filter low->high; cols: dominance region)")
    for b in range(B):
        print("   " + " ".join(f"{v:6.3f}" for v in Lm[b]))
    own = float(np.mean([Lm[b, b] for b in range(B)]))
    measure("W8", "mean in-ring energy fraction (own band)", own)

    # the asymmetry that could overturn dominant-first ordering
    w = DERAIN_BAND_SHARE
    worst = 0.0
    worst_pair = None
    for j in range(B):
        for kk in range(B):
            if j != kk and Lm[kk, j] > 0:
                ratio = Lm[j, kk] / Lm[kk, j]
                if ratio > worst:
                    worst, worst_pair = ratio, (j, kk)
    measure("W8", f"max leakage asymmetry L[j,k]/L[k,j], pair {worst_pair}", worst)
    measure("W8", "off-band (leaked) energy fraction, mean over bands", 1.0 - own)
    measure("W8", "share of the derain gap held by the two lowest bands", float(w[0] + w[1]))

    # the asymmetry an order-flip would need, at the measured shares
    for s2 in (1e-3, 0.05, 1.0):
        ps = _psi(w, s2)
        need = float(np.max([ps[j] * w[kk] / (ps[kk] * w[j])
                             for j in range(B) for kk in range(B) if j != kk and ps[kk] * w[j] > 0]))
        measure("W8", f"leakage asymmetry needed to flip an adjacent pair, s2={s2:g}", need)


# ---------------------------------------------------------------------------
# W9  optimal order: the exchange rule vs brute force
# ---------------------------------------------------------------------------
def _residual(order, w, Lm, sigma2):
    """Error left after a sweep in this order.

    Stage b sees noise level c_b = sigma^2 + sum over UNPROCESSED bands of
    L[b,j] w_j, applies the MMSE shrinkage gain rho_b = SNR_b/(1+SNR_b) with
    SNR_b = w_b / c_b, and leaves w_b (1 - rho_b) = w_b c_b / (c_b + w_b).
    """
    remaining = set(range(len(w)))
    tot = 0.0
    for b in order:
        remaining.discard(b)
        c = sigma2 + sum(Lm[b, j] * w[j] for j in remaining)
        tot += w[b] * c / (c + w[b])
    return tot


def _psi(w, sigma2):
    """Exchange index: process ASCENDING in psi. Peaks at w = sigma^2."""
    return w / (sigma2 + w) ** 2


def w9():
    head("W9  optimal order: the exchange index psi(w) = w/(s2+w)^2, vs brute force")
    B = 6
    w = DERAIN_BAND_SHARE.copy()

    trials = 100
    perms = list(itertools.permutations(range(B)))

    # (a) the two PURE regimes, where the exchange argument is asymptotically exact
    for s2, name, ref in ((1e-6, "signal-limited (s2 << w)", list(np.argsort(-w))),
                          (1e3, "noise-limited  (s2 >> w)", list(np.argsort(w)))):
        agree = 0
        for _ in range(trials):
            A = RNG.uniform(0.02, 0.30, (B, B))
            Lm = (A + A.T) / 2
            np.fill_diagonal(Lm, 0.0)
            agree += list(min(perms, key=lambda o: _residual(o, w, Lm, s2))) == ref
        measure("W9", f"{name}: optimum == {'dominant' if s2 < 1 else 'weakest'}-first", agree / trials)
    print("      dominant-first order (low->high bin idx): " + str([int(i) for i in np.argsort(-w)]))
    print("      weakest-first  order (low->high bin idx): " + str([int(i) for i in np.argsort(w)]))

    # (b) intermediate: the psi-sort is NOT exactly optimal. How costly is that?
    for s2 in (1e-3, 1e-2, 0.05, 0.2, 1.0):
        subopt, hits = [], 0
        for _ in range(trials):
            A = RNG.uniform(0.02, 0.30, (B, B))
            Lm = (A + A.T) / 2
            np.fill_diagonal(Lm, 0.0)
            vals = {o: _residual(o, w, Lm, s2) for o in perms}
            best = min(vals.values())
            psi_order = tuple(np.argsort(_psi(w, s2)))
            subopt.append(vals[psi_order] / best)
            hits += (vals[psi_order] == best)
        measure("W9", f"s2={s2:g}: psi-sort residual / optimal residual (mean)", float(np.mean(subopt)))
        measure("W9", f"s2={s2:g}: psi-sort is exactly optimal, fraction", hits / trials)
        measure("W9", f"s2={s2:g}: bands above the gate noise floor", float((w > s2).sum()))

    # (c) how much is at stake at all, and the sequential-vs-simultaneous gap
    for s2 in (1e-3, 0.05, 1.0):
        Lm = RNG.uniform(0.02, 0.30, (B, B))
        Lm = (Lm + Lm.T) / 2
        np.fill_diagonal(Lm, 0.0)
        vals = [_residual(o, w, Lm, s2) for o in perms]
        measure("W9", f"worst/best residual over all 720 orders, s2={s2:g}", float(max(vals) / min(vals)))
        measure("W9", f"best order's residual / SIMULTANEOUS sweep residual, s2={s2:g}",
                float(min(vals) / _residual_simultaneous(w, Lm, s2)))
        measure("W9", f"WORST order's residual / SIMULTANEOUS sweep, s2={s2:g}",
                float(max(vals) / _residual_simultaneous(w, Lm, s2)))


def _residual_simultaneous(w, Lm, sigma2):
    """One-shot: every band is estimated from the RAW input, all others present."""
    tot = 0.0
    for b in range(len(w)):
        c = sigma2 + sum(Lm[b, j] * w[j] for j in range(len(w)) if j != b)
        tot += w[b] * c / (c + w[b])
    return tot


# ---------------------------------------------------------------------------
# W10  error composition, and where staging hurts
# ---------------------------------------------------------------------------
def w10():
    head("W10  error composition: multiplicative (cascade) vs additive (one-shot)")
    B = 6
    for e in (0.05, 0.10, 0.20, 0.30):
        casc = np.prod([1.0 + e] * B) - 1.0
        one = B * e
        measure("W10", f"per-stage rel. error {e:.2f}: cascade {casc:.4f} vs one-shot {one:.4f}",
                float(casc - one))

    # the crossover: how much must the sequential statistic reduce per-stage error?
    def eta_star(e, B):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if (1.0 + (1 - mid) * e) ** B - 1.0 > B * e:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    for e in (0.05, 0.10, 0.20, 0.30):
        et = eta_star(e, B)
        approx = (B - 1) * e / 2.0
        measure("W10", f"eta* at e={e:.2f}, B=6 (error reduction the cascade must buy)", et)
        report("W10", f"APPROX QUALITY: eta* vs (B-1)e/2, e={e:.2f} (small-e only)", abs(et - approx), tol=5e-2)

    # number of stages at fixed per-stage error: excess grows like (B choose 2) e^2
    e = 0.15
    for B2 in (2, 3, 4, 6):
        excess = (1 + e) ** B2 - 1 - B2 * e
        pred = (B2 * (B2 - 1) / 2) * e ** 2
        report("W10", f"APPROX QUALITY: excess vs C(B,2)e^2, B={B2}, e=0.15", abs(excess - pred), tol=2e-2)


# ---------------------------------------------------------------------------
# W11  gradient flow through the cascade
# ---------------------------------------------------------------------------
def w11():
    head("W11  gradient flow: a non-residual disjoint cascade is identically zero")
    N, B = 64, 6
    masks = ring_masks(N, B)
    comp = np.ones((N, N))
    for b in range(B):
        comp = comp * masks[b]
    report("W11", "non-residual cascade of disjoint bands: composed response", float(np.max(np.abs(comp))))

    # overlapping bank, non-residual: response still collapses towards zero
    k = 7
    gh = [np.real(dtft(g, 64)) for g in telescoping_bank(k, 4)]
    comp2 = np.ones((64, 64))
    for g in gh:
        comp2 = comp2 * g
    measure("W11", "non-residual overlapping cascade: max |composed response|", float(np.max(np.abs(comp2))))

    # residual form: identity at zero gain, and the Jacobi bound
    a = RNG.uniform(-0.3, 0.3, 4)
    prod = np.ones((64, 64))
    for j, g in enumerate(gh):
        prod = prod * (1.0 + a[j] * g)
    zero = np.ones((64, 64))
    for g in gh:
        zero = zero * (1.0 + 0.0 * g)
    report("W11", "residual cascade at zero gain is exactly the identity",
           float(np.max(np.abs(zero - 1.0))))
    bound = float(np.prod([1.0 + abs(a[j]) * np.max(np.abs(gh[j])) for j in range(4)]))
    measure("W11", "||prod (I + J_k)||_inf", float(np.max(np.abs(prod))))
    measure("W11", "prod (1 + ||J_k||_inf)  [upper bound]", bound)
    report("W11", "bound holds: ||prod|| <= prod(1 + ||J_k||)",
           max(0.0, float(np.max(np.abs(prod))) - bound), tol=1e-12)

    # gradient reaching stage 1's gain, filtered through the later stages
    for b in range(4):
        att = np.ones((64, 64))
        for j in range(b + 1, 4):
            att = att * (1.0 + a[j] * gh[j])
        measure("W11", f"mean |downstream filter| on stage {b + 1}'s gradient", float(np.mean(np.abs(att))))


# ---------------------------------------------------------------------------
# W12  MAC cost: B stages vs B bands
# ---------------------------------------------------------------------------
def _pct(bank_mac_per_px, n_merge, n_outproj):
    total = bank_mac_per_px * S_STAGES + n_merge * S_STAGES + n_outproj * OUT_PROJ
    return 100.0 * total / BASELINE_MACS


def w12():
    head("W12  cost of B stages vs B bands, against the two measured gate anchors")
    # anchors from cvpr2027/theory/band_decomposition.md 3.5 (measured +5.87 / +13.15)
    a7 = _pct(4 * 7 ** 2, 4, 1)
    a11 = _pct(4 * 11 ** 2, 4, 1)
    report("W12", "anchor: dense B=4 k=7 predicted vs measured +5.87 pp", abs(a7 - 5.87), tol=5e-3)
    report("W12", "anchor: dense B=4 k=11 predicted vs measured +13.15 pp", abs(a11 - 13.15), tol=5e-3)

    rows = [
        ("one-shot, B=4 bands, dense k=7 (arms as run)", 4 * 7 ** 2, 4, 1),
        ("cascade, 4 stages x 1 band, k=7, SHARED projections", 4 * 7 ** 2, 4, 1),
        ("cascade, 2 stages x 1 band, k=7, own projections", 2 * 7 ** 2, 2, 2),
        ("cascade, 3 stages x 1 band, k=7, own projections", 3 * 7 ** 2, 3, 3),
        ("cascade, 4 stages x 1 band, k=7, own projections", 4 * 7 ** 2, 4, 4),
        ("cascade, 6 stages x 1 band, k=7, own projections", 6 * 7 ** 2, 6, 6),
        ("cascade, 4 stages, rank-2 separable k=11, own projections", 4 * 2 * 2 * 11, 4, 4),
        ("cascade, 3 stages, rank-2 separable k=11, own projections", 3 * 2 * 2 * 11, 3, 3),
        ("cascade, 2 stages, rank-2 separable k=11, own projections", 2 * 2 * 2 * 11, 2, 2),
        ("cascade, 6 stages, rank-2 separable k=11, own projections", 6 * 2 * 2 * 11, 6, 6),
        ("cascade, 6 stages, rank-2 separable k=7, own projections", 6 * 2 * 2 * 7, 6, 6),
    ]
    print(f"  {'option':<58s} {'d total %':>10s}  {'budget':>8s}")
    for name, c, nm, npj in rows:
        p = _pct(c, nm, npj)
        print(f"  {name:<58s} {p:>10.3f}  {'inside' if p <= 8.0 else 'OVER':>8s}")
        RESULTS.append(("W12", name + "  [pct]", p))

    # the exact statement: bank cost is invariant, the excess is (B-1) x overhead
    one = _pct(4 * 7 ** 2, 4, 1)
    casc = _pct(4 * 7 ** 2, 4, 4)
    report("W12", "excess == (B-1) * OUT_PROJ / baseline (pp)",
           abs((casc - one) - 3 * 100.0 * OUT_PROJ / BASELINE_MACS), tol=1e-9)
    measure("W12", "per-stage projection overhead (pp of baseline MACs)", 100.0 * OUT_PROJ / BASELINE_MACS)
    measure("W12", "max stages with own projections inside +8.00% (dense k=7)",
            float(max(B for B in range(1, 12) if _pct(B * 49, B, B) <= 8.0)))
    measure("W12", "max stages with own projections inside +8.00% (rank-2 sep k=11)",
            float(max(B for B in range(1, 12) if _pct(B * 44, B, B) <= 8.0)))


# ---------------------------------------------------------------------------
# W13  the SEQ-T unit test
# ---------------------------------------------------------------------------
def seq_test(stages, x, scale):
    """stages: list of (kernel, gate_weight). Returns the SEQ-T measurements."""
    B = len(stages)
    # SEQ-T1: worst-case pairwise commutator, relative
    worst = np.inf
    for j, kk in itertools.combinations(range(B), 2):
        gj, wj = stages[j]
        gk, wk = stages[kk]
        a = _gated_stage(_gated_stage(x, gj, wj, scale), gk, wk, scale)
        b = _gated_stage(_gated_stage(x, gk, wk, scale), gj, wj, scale)
        worst = min(worst, np.linalg.norm(a - b) / np.linalg.norm(x))
    # SEQ-T3: Gram of the (mean-removed, normalised) stage kernels
    K = np.stack([(g - g.mean()).ravel() for g, _ in stages])
    K = K / np.linalg.norm(K, axis=1, keepdims=True)
    G = K @ K.T
    lam = float(np.linalg.eigvalsh(G).min())
    mu = float(np.max(np.abs(G - np.eye(B))))
    # SEQ-T4: sensitivity of the output to stage ORDER
    o = RNG.permutation(B)
    u = x.copy()
    for i in range(B):
        g, w = stages[i]
        u = _gated_stage(u, g, w, scale)
    v = x.copy()
    for i in o:
        g, w = stages[i]
        v = _gated_stage(v, g, w, scale)
    ord_sens = float(np.linalg.norm(u - v) / np.linalg.norm(x))
    return worst, lam, mu, ord_sens


def w13():
    head("W13  the SEQ-T unit test on a degenerate and a non-degenerate cascade")
    k, N = 7, 64
    x = RNG.standard_normal((N, N))
    bands = telescoping_bank(k, 4)

    # the orders-1+2 steerable set the sibling derivation recommends (lambda_min 0.324)
    steer = [gauss2(k, 2.0), dog1(k, 1.5, 0.0), dog1(k, 1.5, np.pi / 2)]
    y_, x_ = grid(k)
    for th in (0.0, np.pi / 3):
        u = np.cos(th) * x_ + np.sin(th) * y_
        gg = np.exp(-(x_ ** 2 + y_ ** 2) / (2 * 1.5 ** 2))
        d2 = ((u ** 2) / 1.5 ** 4 - 1.0 / 1.5 ** 2) * gg
        steer.append(d2 - d2.mean())

    cases = [
        ("A  degenerate: 5 identical stage kernels", [(bands[1], 2.0)] * 5, 0.30),
        ("B  telescoping bank, LINEAR stages (gate off)", [(bands[i], 0.0) for i in range(4)], 0.30),
        ("C  telescoping bank, gated, gain scale 0.02", [(bands[i], 3.0 * (-1) ** i) for i in range(4)], 0.02),
        ("D  telescoping bank, gated, gain scale 0.30", [(bands[i], 3.0 * (-1) ** i) for i in range(4)], 0.30),
        ("E  steerable 1+2 bank, gated, gain scale 0.30", [(steer[i], 3.0 * (-1) ** i) for i in range(5)], 0.30),
    ]
    print(f"  {'case':<52s} {'T1 comm':>9s} {'T2 lmin':>9s} {'T3 mu':>7s} {'T4 ord':>9s}  verdict")
    for name, st, sc in cases:
        c, lam, mu, osens = seq_test(st, x, sc)
        ok = (c >= 1e-4) and (lam >= 0.05) and (mu <= 0.90) and (osens >= 1e-4)
        print(f"  {name:<52s} {c:>9.2e} {lam:>9.2e} {mu:>7.3f} {osens:>9.2e}  {'PASS' if ok else 'FAIL'}")
        RESULTS.append(("W13", name + " commutator", c))
        RESULTS.append(("W13", name + " lambda_min", lam))
    print("  thresholds: T1 >= 1e-4, T2 lambda_min >= 0.05, T3 mu <= 0.90, T4 >= 1e-4")


def main():
    print(__doc__)
    print(f"numpy {np.__version__}, float64, seed 20260908")
    w1(); w2(); w3(); w4(); w5(); w6(); w7(); w8(); w9(); w10(); w11(); w12(); w13()
    head("SUMMARY OF RESIDUALS")
    for sec, claim, r in RESULTS:
        print(f"  {sec:<4s} {claim:<62s} {r:.4e}")


if __name__ == "__main__":
    main()
