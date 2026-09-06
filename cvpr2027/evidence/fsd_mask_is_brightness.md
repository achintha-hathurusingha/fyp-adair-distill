# FSD: the teacher's frequency mask is a brightness detector

Measured 2026-09-07, before building frequency-to-spatial distillation. FSD's premise is
that the teacher holds frequency knowledge the student lacks. That premise is testable, and
it was tested before writing any code.

## The chain of checks

**1. Is there a repaired teacher at all?** Yes -- `weights_stable/models/adair3d_freqfix.pt`
is genuinely fine-tuned after Himeth's mask repair: all 6 `rate_conv` tensors differ from
the released checkpoint, as do 572 of 581 other tensors. In the RELEASED checkpoint
`rate_conv` receives exactly zero gradient and never leaves its init, so this mattered: an
unrepaired teacher would have had nothing to distil by construction.

**2. Does the repaired mask respond to degradation?** Partly, and unevenly. On real images
from the leak-free evaluation sets, 128px crops, mean over all three `rate_conv` sites:

| input | mask rate | mean luminance |
|---|---:|---:|
| clean (control) | 0.1326 | 0.4730 |
| **noise sigma 15** | 0.1302 | -- |
| **noise sigma 25** | 0.1323 | 0.4690 |
| **noise sigma 50** | 0.1317 | -- |
| rain | 0.1479 | 0.4639 |
| haze | 0.1999 | 0.7192 |

**The mask is blind to additive white noise.** Over a 3.3x range of noise strength
(sigma 15 to 50) the rate moves 0.0015, and clean vs sigma-25 differ by 0.0001. Noise is
the degradation with the most distinctive frequency signature there is -- a flat,
all-high-frequency spectrum. A working frequency-mining module should respond to it most,
not least.

**3. Is what remains actually frequency knowledge?** No. Regressing the rate on image
statistics over 56 samples spanning clean / noise / rain / haze:

| predictor | correlation | R^2 |
|---|---:|---:|
| **mean luminance** | **+0.922** | -- |
| contrast (std) | -0.118 | -- |
| high-frequency energy fraction | -0.485 | 0.235 |
| **(mean, contrast) together** | -- | **0.861** |

**86% of the repaired mask's behaviour is explained by first-order pixel statistics**,
against 23.5% by actual spectral content. It tracks haze's luminance lift (0.719 vs 0.473
clean) and little else.

## Consequence for FSD

Distilling the teacher's mask rate would train the student to predict **mean image
brightness** -- something a single global-average-pool already computes exactly, for free,
and which carries no frequency information. FSD sourced from AdaIR's mask is dead on
arrival, and this is worth knowing before spending a training run on it rather than after.

This does not kill the user's underlying goal of giving the student frequency-level
understanding. It rules out ONE source for it. What remains:

- **The data, not the teacher.** `dfc_target()` already derives band occupancy from
  `degraded - clean` via the Plancherel identity, needing no teacher and no FFT. It ran
  (contrary to an earlier note, `dfc_last` is logged and decreasing) and was null.
- **The teacher's high/low FEATURE split** rather than the scalar rate. Even a
  brightness-driven mask produces two feature streams that may carry usable structure. Not
  yet measured; this is the one remaining teacher-sourced option.
- **No teacher at all.** DFMG gives the student its own band-power representation via
  conv-square-pool, and it is currently our best frequency result: **+0.42 dB dehaze**
  paired at seed 0, t=11.1, with a seed-2 replication running.

## Bearing on the paper

Section 5 currently argues that AdaIR's headline mechanism never executes. This extends it:
**when repaired and fine-tuned, the mechanism executes and still does not do what it
claims.** That is a stronger and more interesting statement than a bug report, because it
is about the design rather than the implementation.

Attribution: the mask defect and its repair are Himeth's (independent track). The analysis
of the REPAIRED module's behaviour above is ours. Per the standing rule, these results are
not to be volunteered to that track.
