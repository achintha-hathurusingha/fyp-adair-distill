"""How well determined is the 52/48 pipeline/seed split?

fyp-6e's decomposition is right: variances add, so
    var(seed) = var(total two-seed pair) - var(same-seed pair)
giving 52.2% pipeline / 47.8% seed. They flagged the inputs as n=5 and n=6 and
said to treat it as "comparable" rather than two significant figures. This puts
a number on that.

Each |d| observation is |X1-X2| for two draws from N(0, sigma^2), so
E|d| = 1.1284 sigma with CV 0.756. Monte Carlo over the sampling distributions
of both estimates, propagated through the subtraction.
"""
import numpy as np

rng = np.random.default_rng(0)
E_TOT, N_TOT = 0.192, 6      # two-seed derain floor, 3k-18k window
E_ND, N_ND = 0.1387, 5       # same-seed pair, 3k-15k
TRIALS = 200_000

sig_tot = E_TOT / 1.1284
sig_nd = E_ND / 1.1284


def sample_mean_absdiff(sigma, n, trials):
    """n independent |d| draws, each |X1-X2| with X ~ N(0, sigma^2)."""
    d = np.abs(rng.normal(0, sigma, (trials, n)) - rng.normal(0, sigma, (trials, n)))
    return d.mean(axis=1)


mt = sample_mean_absdiff(sig_tot, N_TOT, TRIALS)
mn = sample_mean_absdiff(sig_nd, N_ND, TRIALS)
vt = (mt / 1.1284) ** 2
vn = (mn / 1.1284) ** 2
share = np.where(vt > 0, vn / vt, np.nan) * 100
neg = np.mean(vn > vt) * 100

print(f"point estimate: pipeline {100*(sig_nd**2)/(sig_tot**2):.1f}% of variance")
print()
print(f"  {'quantile':<12}{'pipeline share of variance':>30}")
for q in (2.5, 25, 50, 75, 97.5):
    print(f"  {q:>5.1f}%{np.percentile(share, q):>29.0f}%")
print()
print(f"  P(same-seed variance EXCEEDS two-seed variance) = {neg:.1f}%")
print(f"     -- i.e. the subtraction goes negative and 'seed' is unmeasurable")
print()
print("  95% interval on the pipeline share: "
      f"{np.percentile(share,2.5):.0f}% to {np.percentile(share,97.5):.0f}%")
