# FL-V1 progress (val PSNR; deltas vs S11-W24-KD s0 and S47 seed 0 at the same iteration)

| it | FL dn / dr / dh | − S11 (dn / dr / dh) | − S47 (dn / dr / dh) | clamp eng | premax | clip | flags |
|---|---|---|---|---|---|---|---|
| 3000 | 23.10 / 23.86 / 24.05 | -2.95 / -1.89 / +0.19 | -2.50 / -3.89 / +0.55 | 8.5% | 42.7 | 1.5% | layer-path behind |
| 6000 | 27.53 / 27.38 / 24.08 | -2.02 / -3.19 / -3.23 | -1.94 / -5.17 / -3.31 | 29.2% | 45.7 | 0.1% | clamp>15%, layer-path behind |

**Diagnosis at 6k** (CPU, 256² crops, 8 imgs/task; `scratchpad/fldiag/diag.py`): z saturation 0 % (NOT a dead clip);
clamp-norm outputs at ±8 ≤ 0.23 % (clamp not limiting). Path usage — haze: full 24.82 = field-only 24.84, layer-only 17.46
(decomposition physical ✓; a mean 1.16, max 1.79 < ~2.5 needed -> field under-powered/slow). Rain: field-only 24.71,
layer-only 28.24 > full 26.99 (field shrinks, a mean 0.91 -> HURTS rain, cross-talk). Noise: field-only 22.77, layer-only
25.53 < full 26.62 (field acts as a shrinkage denoiser, a mean 0.74 — the P3 take-over). => fix = v2 per-path teacher
targets (THEORY Alg. 1) + arm B (S11 body + FL head).
| 9000 | 26.90 / 28.57 / 24.81 | -3.18 / -3.47 / -3.00 | -3.08 / -5.58 / -2.91 | 37.9% | 48.8 | 0.2% | clamp>15%, layer-path behind |
| 12000 | 27.96 / 29.35 / 26.18 | -2.33 / -3.56 / -1.77 | -2.32 / -5.67 / -1.59 | 45.1% | 60.7 | 0.1% | clamp>15%, layer-path behind |
| 15000 | 28.63 / 30.68 / 26.52 | -1.81 / -2.79 / -1.67 | -1.83 / -4.85 / -1.12 | 48.6% | 73.9 | 0.1% | clamp>15%, layer-path behind |
| 18000 | 28.94 / 31.78 / 26.35 | -1.59 / -2.12 / -2.25 | -1.62 / -4.10 / -1.57 | 52.4% | 73.3 | 0.0% | clamp>15%, layer-path behind |

**STOPPED 2026-09-29 09:15 at ~18k by user decision** (checkpoint kept). Diagnosis at 18k vs arm B (S11-FL) at 9k, same
script: haze full/field-only FL-V1 26.57/26.48 vs B 27.72/27.61; noise layer-only FL-V1 26.87 vs B 29.35 with field gain
a mean 0.70 vs 0.84 (FL-V1's field compensates a weak layer path = cross-talk); clamp outputs at ±8 up to 0.41 % (dec0)
and engagement 8.5 -> 52 %, pre-max 73 (BGBlock activations grow without LayerNorm) vs 0 % in B's body.
VERDICT: the head works (B +0.26/+0.91/−0.10 vs S11 at 9k); FL-V1 fails because of its BODY (norm-free BGBlocks +
10.5M vs 16.8M params + no feature KD — confounded; arm C = BG body + direct head would separate them).
