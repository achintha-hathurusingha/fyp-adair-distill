# S0.4 — Is input-adaptive band gating worth building?

> ## WITHDRAWN 2026-09-02 - THE CLOSURE BELOW IS NOT SUPPORTED
>
> **The route is REOPENED.** Everything from "S0.4f / S0.4g - THE ROUTE IS
> CLOSED" onward rested on a **confounded holdout** and its conclusion does not
> hold. The premise, the identity checks and the DC decomposition are unaffected.
>
> **The defect.** Alpha was fitted on each image's TOP half and scored on the
> BOTTOM. Rain100L scenes are sky-above / ground-below: top and bottom halves
> differ in luminance at **Cohen d = 0.80** (even/odd rows, run as a control,
> differ at |d| <= 0.15). Both arms were fitted on the top, but only the
> **adaptive** alpha is image-specific, so it inherits a *per-image* luminance
> mismatch when applied to the bottom, while the pooled static alpha averages its
> mismatch away across 100 images. **The design penalised the arm under test.**
> Independent evidence: a pooled alpha of <= 24 parameters over 100 images drops
> **0.305 dB** across the split, which no amount of overfitting can explain.
>
> **Corrected measurements.** Adaptive minus static, DC pinned, both arms fitted
> on the held-out half:
>
> | design | radial B=4 | radial B=24 | oriented B=4 | oriented B=24 |
> |---|---:|---:|---:|---:|
> | top/bottom *(confounded)* | +0.104 | +0.091 | +0.149 | +0.304 |
> | interleaved rows | +0.412 | +0.666 | +0.800 | +1.264 |
> | vertical strips W=32, guard 4 | +0.397 | +0.647 | +0.739 | +1.044 |
> | vertical strips W=64, guard 4 | +0.388 | +0.625 | +0.627 | +0.894 |
>
> **Every design that removes the luminance shift clears the +0.20 build bar**,
> the most conservative by 2x. Only the confounded one falls below it.
>
> **Why vertical strips.** Residual autocorrelation is strongly anisotropic
> because streaks are near-vertical (93 deg): vertical correlation is 0.954 at
> 1 px and reaches 0.10 only at **23 px**, while horizontal is 0.032 at 4 px and
> 0.001 at 8 px. So column-wise strips decorrelate almost immediately while every
> strip still spans sky and ground. Interleaved *rows* split along the worst axis
> (0.954 at 1 px) and leak; a checkerboard cannot reach independence at any block
> size affordable on a 321-row image.
>
> **What is converged and what is not.** Radial is converged - spread 0.043
> (B=4) and 0.048 (B=24) across strip widths, and guard-insensitive (0.003-0.009
> between guard 0 and 4), so boundary leak is negligible. **Oriented is NOT
> converged**: it falls monotonically with strip width (B=24: 1.215 / 1.044 /
> 0.894) and is still falling at W=64. Guard is irrelevant, so this is not
> boundary leak - most likely the independence distance is
> **band-geometry-dependent**, since narrow angular wedges are elongated
> directional filters whose spatial support exceeds the strip width. **No oriented
> figure here should be treated as a converged estimate.**
>
> **Status: S3.4 REOPENED on radial geometry, unresolved on oriented.** Still an
> oracle with ground-truth access, still one corpus, and still bounding what is
> *available* rather than *reachable* by a predictor.
>
> Scripts: `s0_4h_matched.py`, `s0_4i_interleaved.py`, `s0_4j_strips.py`.


**CPU-only, run 2026-09-01 alongside three GPU arms. No GPU contention.**

## Why this exists

Reparameterization forces linearity, and linearity forces **staticness**: a merged
linear filter cannot depend on its input. So S0.1's linear ceiling bounds the whole
model class the static block belongs to — S3.3 was built to detect an effect
bounded by its own noise floor. This measures whether *adaptivity* escapes that.

## The premise, verified not assumed

A band-constant spectral mask **is** an input-gated bank of fixed filters:

```
IFFT( M(x) ⊙ FFT(x) )  =  Σ_b α_b(x) · (g_b ⊛ x),    g_b = IFFT(1_band_b)
```

`max|LHS − RHS| = 1.776e-15`; the radial masks partition the plane exactly once
(coverage 1..1). The `g_b` are **fixed** — all input dependence is B scalars, so
restoring `α_b(x)` costs nothing in exportability.

## S0.4b — the headline result [measured]

α fitted on each image's **top half**, scored on the **bottom half**. Image-level
properties (rain density, streak contrast) survive that split; per-pixel noise
does not. Rain100L, n=100, both arms held out.

| B | input | STATIC | HOLDOUT | in-sample | **hold−static** | surviving |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25.333 | 25.862 | 26.236 | 26.548 | **+0.375** | 55% |
| 8 | 25.333 | 26.022 | 26.465 | 26.918 | **+0.443** | 49% |
| 16 | 25.333 | 26.102 | 26.605 | 27.149 | **+0.503** | 48% |
| 24 | 25.333 | 26.112 | 26.621 | 27.205 | **+0.510** | 47% |

**Adaptivity is a real image-level signal, not fitted noise.** ~half the in-sample
gap survives; +0.510 at B=24 is **2.7×** the 0.192 derain seed floor.

**This contrast is the robust number** — same basis, scale, corpus and split, both
arms held out. Any error in either arm's absolute calibration is common to both
and cancels.

### Design finding: prefer SMALL B

The *surviving fraction* falls as B grows — 55% at B=4, 47% at B=24. The marginal
band is increasingly fitted noise. B=4 keeps 55% of its gap for **1/6 the
parameters**, and small B is also where the op count is lowest. This argues for
the cheap end of the band table in any deployed gate.

## The ceiling paradox, and its resolution [measured]

S0.4's static arm scored **+0.789 dB** on RainTrainL held-out, against S0.1's
stated full linear ceiling of **+0.22 dB** on real rain — a *more constrained*
family apparently beating its own bound by 3.6×.

Ruled out by direct measurement:

| candidate | test | verdict |
|---|---|---|
| corpus | ran S0.1's own RainTrainL | **not the cause** (+0.750 in-sample) |
| holdout | ran S0.1's 150/50 split | **not the cause** (+0.789, *higher*) |
| resolution | `oriented_ceiling.py:82` uses `PATCH=128` centre crops | **partial** — 128-crop gives +0.53, native +0.789 |

**The actual cause — neither family is a subset of the other.**
`oriented_ceiling.py:133` applies its response **mean-preserved**:

```python
mu = x.mean()
out = real(ifft2(fft2(x - mu) * resp)) + mu
```

S0.1's filter has arbitrary complex response per frequency but **DC pinned** — it
cannot move the image mean. The band-gain family has a **free α₀ containing DC**
but only B piecewise-constant real steps. Neither contains the other, so
"a subset cannot beat its superset" never applied. **Both measurements are
correct; they bound different families.**

### Consequence for S3.4's criterion

**+0.22 is the wrong reference for `AdaptiveBandGate`.** Its sigmoid gates scale
every band including the lowest, so it does *not* pin the mean — it is not in
S0.1's family. The correct reference is the static band-gain ceiling at
**deployment resolution**: **+0.789 dB**. That makes the bar **harder**, not
easier, and any S3.4 gate must beat the best *static* member of its own family,
not a mean-preserved filter measured on 128×128 crops.

## The caveat that governs all of it

**Every number here is an oracle with ground-truth access.** A deployed gate
predicts α from the degraded image alone — no GT, no residual. These bound what
is **available**, never what is **reachable**. Nothing measured says any of the
+0.510 is capturable by a predictor.

---

## S0.4f / S0.4g — THE ROUTE IS CLOSED [measured]

The +0.510 headline above was measured with **DC free**, so α₀ could move the
image mean. S0.4e decomposed the static arm and found the mean worth **+0.371 of
its +0.789**. That matters because a trained network does **not** need a band gate
to shift brightness — StudentV3 has 1×1 convs and biases throughout.

So both experiments were repeated with **DC pinned** to S0.1's mean-preserved
convention, everything else identical (holdout on each image's top half, same
corpus, same B).

### Adaptive advantage (holdout − static), DC pinned

| B | radial, free | **radial, pinned** | **oriented, pinned** |
|---:|---:|---:|---:|
| 4 | +0.375 | **−0.055** | **−0.042** |
| 8 | +0.443 | **−0.044** | **−0.066** |
| 16 | +0.503 | **−0.032** | **+0.016** |
| 24 | +0.510 | **−0.046** | **−0.001** |

**The entire +0.510 was mean-shift.** With DC pinned the advantage is zero and
slightly negative at every band count and both geometries. The negative sign is
the right shape: with no per-image signal to exploit, fitting α per image on half
an image is a *noisier* estimate than the global optimum over 100 images.

Pre-registered before S0.4g ran — `≥+0.20` returns S3.4, `+0.10–0.20` unresolved,
`<+0.10` closes. **All four oriented cells landed under +0.10.**

### The finding is the dissociation, not the null

| | B=24 |
|---|---:|
| orientation helps the **static** filter | 25.874 vs 25.652 = **+0.222** |
| orientation adds **adaptively** | −0.001 vs −0.046 = **nothing** |

**Orientation is corpus-level here, not per-image.** A fixed filter can exploit
the corpus's mean streak angle; there is no per-image orientation *variation* to
gate on. The mechanism is in S0.1: real RainTrainL is **circular sd 13.2°**, too
narrow for adaptation to buy anything.

Corroboration, not identity: S0.1's `oriented4 − iso` (+0.274/+0.278/+0.281) is
oriented vs isotropic **kernels**; this is oriented vs radial **bands**. Different
quantities, both orientation-aware minus orientation-blind, both landing in
+0.22–0.28.

### Consequences

- **The adaptive band gate is dead.** It would spend ~98k params and a
  GAP–FC–sigmoid path re-deriving a degree of freedom the network already has.
- **The oriented block (S3.1) is MARGINAL, not dead** — it is a *static* mechanism
  whose value S0.1 already bounded. Resolvability, not efficacy, is now the open
  question: at 2 seeds the 90k late-window resolution is ±0.188, so the block is
  detectable only if training realises ~68% of a closed-form oracle it cannot
  attain. That fraction is the argument anyone must win before proposing it again.
- **Scope.** Closed on corpora whose rain is **near-vertical and narrow**. S4.3's
  rotated-rain condition (0/22.5/45/67.5/90°) has wide per-image orientation *by
  construction*, and that is where the question legitimately reopens — the same
  boundary S0.1 set for the bank itself.

**Total GPU cost of closing this route: zero.**

## Scripts
`s0_4_adaptive_band_oracle.py` · `s0_4b_holdout.py` · `s0_4c_crosscorpus.py` ·
`s0_4d_resolution.py` · `s0_4f_dcpinned.py` · `s0_4g_oriented.py`
