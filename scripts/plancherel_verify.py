"""Does a plain conv + square + average pool compute a frequency signal?

CLAIM (to prove, not assert): the power of image x inside frequency band b equals
the spatial mean-square of x band-pass filtered by g_b = IFFT(indicator_b):

    P_b(x) = (1/N) * sum_{f in band b} |X(f)|^2   ==   mean_pixels[ (g_b * x)^2 ]

This is Plancherel/Parseval per band. If it holds, then:
  depthwise-conv(g_b) -> square -> global-average-pool
is EXACTLY a per-band spectral-power estimator -- a frequency signal produced by
a normal NN, no FFT. We verify (a) the ideal identity to machine precision, and
(b) how well a FINITE k x k conv (deployable) approximates it.
"""
import numpy as np
rng = np.random.default_rng(0)
N = 64
fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.fftfreq(N)[None, :]
r = np.sqrt(fy**2 + fx**2); r /= r.max()
edges = np.linspace(0, 1, 5); edges[-1] += 1e-9
masks = [((r >= edges[i]) & (r < edges[i+1])) for i in range(4)]
assert np.allclose(sum(masks), 1.0)

print("(a) IDEAL identity: mean[(g_b * x)^2]  vs  band power from FFT")
print("    g_b = IFFT(indicator_b), full support\n")
maxrel = 0.0
for trial in range(4):
    x = rng.standard_normal((N, N))
    X = np.fft.fft2(x)
    for b, m in enumerate(masks):
        gb = np.fft.ifft2(m)                              # ideal band-pass kernel
        conv = np.real(np.fft.ifft2(np.fft.fft2(gb) * X)) # g_b * x (circular)
        lhs = np.mean(conv**2)                            # conv -> square -> pool
        rhs = np.sum((np.abs(X)**2) * m) / (N*N) / (N*N)  # band power (Parseval)
        rel = abs(lhs - rhs) / (abs(rhs) + 1e-12)
        maxrel = max(maxrel, rel)
print(f"    max relative error over 4 imgs x 4 bands: {maxrel:.2e}")
print(f"    -> {'IDENTITY HOLDS to machine precision' if maxrel < 1e-10 else 'CHECK'}")

print("\n(b) FINITE k x k conv (deployable) vs true band power, across images")
print("    truncate g_b to k x k, re-normalise, correlate its (conv^2 mean)")
print("    with the true FFT band power over 60 natural-ish images:\n")
def truncate(gb, k):
    g = np.fft.fftshift(np.real(gb)); c = N//2; r_ = k//2
    t = g[c-r_:c+r_+1, c-r_:c+r_+1].copy()
    return t
imgs = []
for _ in range(60):
    a = rng.standard_normal((N, N))
    a = np.real(np.fft.ifft2(np.fft.fft2(a) * (r < rng.uniform(0.2, 0.9))))  # varied spectra
    imgs.append(a)
for k in (5, 7, 11):
    for b, m in enumerate(masks):
        tk = truncate(np.fft.ifft2(m), k)
        est, true = [], []
        for x in imgs:
            from numpy.lib.stride_tricks import sliding_window_view
            xp = np.pad(x, k//2, mode="reflect")
            win = sliding_window_view(xp, (k, k))
            conv = np.einsum("ijkl,kl->ij", win, tk)
            est.append(np.mean(conv**2))
            X = np.fft.fft2(x); true.append(np.sum(np.abs(X)**2 * m)/(N*N)/(N*N))
        cc = np.corrcoef(est, true)[0, 1]
        if b in (0, 3):
            print(f"    k={k:<3} band{b}  corr(finite-conv power, true power) = {cc:.4f}")
    print()
