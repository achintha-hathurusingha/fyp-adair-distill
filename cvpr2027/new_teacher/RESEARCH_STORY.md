# A new frequency-domain all-in-one restoration model — research story (RECONCILED)

**Standalone SOTA model, GPU-only, judged on clean/decontaminated numbers.**
Synthesised by session fyp-96 from: the repo evidence (devon), a general-SOTA lit review, and
a deep frequency-domain lit review. Both reviews converged independently.

---

## The headline (two wedges the field just handed us)

1. **The flagship frequency mechanism is inert.** AdaIR's (ICLR'25) frequency mining floors to
   0 at 128px training resolution — proven 6× — yet it is cited as SOTA. The field's headline
   "frequency restoration" mechanism does nothing.
2. **The leading 2026 frequency paper optimises the wrong curve.** DFC-IR (arXiv 2605.17506,
   Eq.4-5) represents each degradation by a *ratio* R_b = |residual|²_b / |degraded|²_b
   (normalised), giving haze=low, **rain=mid**, noise=high. But PSNR = MSE = ∫ the ABSOLUTE
   error spectrum (Parseval), and by that measure rain=88% low-band, haze=99% low-band
   (Stage 0/0c below, clean Rain100L). The ratio DFC weights suppresses exactly the low bands
   that hold the recoverable dB. **This is not a contradiction — it is a definitional critique:
   both curves are real, but only the absolute curve tracks recoverable dB, and DFC guides the
   model by the other one.** This is the core justification for the SER loss (weight by absolute
   residual energy, not ratio).

   **Quantity note (important):** the repo's earlier 75.2%-low figure is the *student-minus-
   teacher* MSE excess (a distillation-capacity quantity, `scripts/error_spectrum.py`). Stage 0
   below measures the *degradation residual* (degraded − clean) — the quantity that matters for
   a standalone model and the one comparable to DFC-IR. They agree in direction (low-band),
   which is corroboration, not the same measurement.

---

## Stage 0 RESULTS (measured 2026-09-23, model-free, CPU, Parseval-exact 6-bin radial)

`cvpr2027/new_teacher/stage0_degradation_bands.py` — degradation-residual radial-band spectrum.

| Degradation | b0 | b1 | b2 | b3 | b4 | b5 | low-two (b0+b1) | resid PSNR |
|---|---|---|---|---|---|---|---|---|
| derain (Rain100L, demo/leaked set) | 63.4 | 25.1 | 8.5 | 2.5 | 0.5 | 0.0 | **88.5%** | 24.44 dB |
| dehaze (SOTS-clean, disjoint) | 98.5 | 0.8 | 0.4 | 0.2 | 0.1 | 0.0 | **99.3%** | 14.62 dB |
| denoise σ15 | 6.1 | 12.9 | 21.4 | 30.0 | 23.7 | 5.9 | 19.1% | 29.55 dB |
| denoise σ25 | 6.9 | 12.9 | 21.3 | 29.7 | 23.5 | 5.8 | 19.8% | 25.22 dB |
| denoise σ50 | 9.3 | 12.6 | 20.7 | 28.9 | 22.8 | 5.7 | 21.9% | 19.60 dB |

**Findings:** rain and haze are low-band degradations (88.5% / 99.3% low-two); noise is
broadband, mid-peaked (flat PSD × annulus area). The three degradations have distinct spectral
signatures → degradation-conditioned band weighting (SER loss, Stage 1) is empirically
justified, and the physics low-band amplitude operator (Stage 3) is strongly supported by
haze being ~99% low-band. **Caveats:** derain used the leaked `demo` set (fine for measuring
the rain signal, but re-run on clean Rain100L for the paper figure); DFC-IR head-to-head needs
their exact binning.

## Stage 0b RESULTS (measured 2026-09-23, AdaIR teacher, GPU, 40 imgs/task, 128px)

`cvpr2027/new_teacher/stage0b_restoration_error_bands.py` — where the BEST current model STILL
fails, by band (restoration error = teacher_out − clean).

| Task | b0 | b1 | b2 | b3 | b4 | b5 | low-two | high-two | teacher PSNR |
|---|---|---|---|---|---|---|---|---|---|
| derain  | 52.8 | 33.6 | 9.6 | 3.1 | 0.8 | 0.0 | **86.4%** | 0.8% | 33.68 dB |
| dehaze  | 98.8 | 0.7 | 0.3 | 0.2 | 0.1 | 0.0 | **99.4%** | 0.1% | 26.09 dB |
| denoise | 15.8 | 26.2 | 26.4 | 21.3 | 9.2 | 1.0 | 42.1% | 10.2% | 32.91 dB |

**THE UNIFYING RESULT — headroom is low/low-mid; high frequencies are solved.**
- High-two error ≈ 0% (rain/haze), ~10% (noise): the best model has already nailed fine detail;
  nothing to win in high bands.
- Dehaze error is **99.4% in the single lowest band**, and dehaze is the weakest task (26.1 dB)
  → the physics low-band amplitude path (Stage 3) targets exactly where 99% of the error is.
- Derain error stays **86% low-band** even after the best model → low-band rain is unsolved.
- Denoise error shifts DOWN after restoration (b1+b2 = 53%): high-freq noise is removed cleanly,
  low-mid error remains.

**Design consequence:** spend capacity and loss weight on the LOW / LOW-MID bands, not high
frequencies. Stages 1–3 all do this; the measurements now justify the architecture rather than
motivate it post-hoc.

## Stage 0c RESULTS (measured 2026-09-23, CPU, clean sets, B=12 radial bins)

`cvpr2027/new_teacher/stage0c_dfc_vs_absolute.py` — ABSOLUTE residual-energy share vs DFC-IR's
RATIO (|r|²/|y|²), side by side, to settle the DFC comparison on clean data.

| Task (clean) | ABSOLUTE \|r\|² low/mid/high | peak | DFC RATIO low/mid/high | peak |
|---|---|---|---|---|
| derain (Rain100L, n=100) | **88 / 12 / 1** | b0 | 43 / 39 / 18 | b2 |
| dehaze (SOTS-clean, n=100) | **99 / 1 / 0** | b0 | 27 / 33 / 40 | b11 |
| denoise (BSD68 σ25, n=68) | 20 / 51 / 30 | b7 | 7 / 34 / 59 | b11 |

**Resolution of the DFC question:** DFC's "rain=mid / noise=high" is the *ratio* curve; our
"rain=low / haze=low" is the *absolute* curve. Both are correct measurements of different
quantities. Rain=low now holds on the **clean, leak-free Rain100L** (88%), not just the demo
set. **The paper's edge (Parseval):** recoverable dB follows the absolute curve; DFC's ratio
emphasises mid/high bands holding ~1% of the recoverable dB for rain/haze. The SER loss weights
by absolute residual energy — diverging from DFC exactly where the dB is.

**Thesis:** *All-in-one degradations are asymmetric in the Fourier domain — haze and (per our
data) rain corrupt mainly the low-band AMPLITUDE, noise corrupts PHASE broadband. A restorer
should (a) weight its spectral objective by the MEASURED per-degradation error concentration,
(b) use a band operator that actually executes at training resolution, and (c) process
amplitude and phase asymmetrically with a physics-anchored low-band amplitude path.*

Nobody ships this. Every frequency model in the field (AdaIR, DFPIR, DFC-IR, ClusIR, StarIR)
modulates frequency *magnitude* uniformly-ish; none weights by measured error structure, none
decouples amplitude from phase in all-in-one, none has a phase objective.

## What clears our own failed-attempts list (guardrails)

- Not magnitude-only loss (kept phase). Not uniform complex spectral loss (that is an isometry
  of spatial L1 by Parseval → redundant; the *non-uniform, error-weighted* term breaks the
  isometry — that break IS the contribution). Not fixed pyramid gates or oriented dictionaries
  (free learnable, large support). Not explicit degradation classifier+FiLM (condition the
  *loss/prior*, leave the network free). Not raw capacity (capacity paired with a signal).

## Positioning vs the frequency frontier

| Model | Frequency mechanism | The gap it leaves |
|---|---|---|
| AdaIR (ICLR'25) | radius-mask freq mining | **inert at 128px** |
| DFPIR (CVPR'25) | CLIP-prompt freq perturbation | prompt≈implicit classifier; freq role superficial |
| **DFC-IR (2026)** | Degradation Frequency Curve (energy per ring) | **generic freq-consistency loss; claims rain=mid (we contest); no error-weighting** |
| ClusIR (2025) | Degradation-Aware Freq Modulation | magnitude modulation; current dehaze SOTA ~32.85 |
| StarIR (TPAMI'26) | Star-op spatial×freq fusion | magnitude-domain multiplicative fusion |
| FECNet/UHDRes | amplitude/phase split | **single-task only — never all-in-one** |

## The de-risked arc (3 stages, each a standalone contribution)

### Stage 0 — Re-measure per-degradation residual bands (headline figure + self-check)
No training. Recompute the radial residual-energy profile for noise/rain/haze cleanly, because
(i) DFC-IR disputes our rain result and (ii) this lab's own rule is that single measurements
flip — verify before building on it. Output: the figure that anchors the paper AND either
confirms or kills the low-band premise. **Do this first.**

### Stage 1 — Spectral Error Reweighting (SER) loss  [safe, loss-only, fast]
A degradation-conditioned, band-error-weighted **complex** spectral loss:

    L_SER = Σ_ω  w_deg(‖ω‖) · | F_pred(ω) − F_target(ω) |²

where `w_deg(·)` is the fixed radial profile from Stage 0 (rain→low bands, noise→broadband,
haze→low band). Degradation label is known at train time, so `w_deg` is conditioning on the
*loss*, never injected into features. Keep real+imag (phase preserved).

- **Why it beats L1:** a *uniform* w is an isometry of spatial L1 (Parseval) → redundant (this
  is exactly why our prior complex loss was null). A *non-uniform, error-matched* w is not
  expressible as L1 → a new gradient signal. Optional phase-isolating variant:
  `L_phase = Σ w_deg(ω)·|A_t|^γ·(1−cos Δφ)`, γ<1, whose phase-gradient survives where the
  spatial loss's `∝A_pA_t sinΔφ` vanishes (small-amplitude / high-freq structure).
- **Test:** drop into a frozen strong backbone (Restormer/AdaIR/NAFNet-XL); report ΔPSNR vs L1
  and vs Focal Frequency Loss on the 3-task benchmark; ablate uniform-vs-error weights to
  *demonstrate* non-redundancy. Absorbs minura's in-flight `weighted_spectrum_loss` branch.
- Novelty×Feasibility ≈ 3.5 × 5. The guaranteed win.

### Stage 2 — Resolution-Robust Adaptive Band Operator  [the mechanism + narrative device]
Replace pixel-radius masks with **learned soft band boundaries in normalized/continuous radial
coordinates** → active at 128px (fixes AdaIR's inertness), low-band-priority bidirectional
modulation, band weights free/data-driven (no degradation label). The "flagship mechanism was
dead; here is the live one" framing. Headline ablation: train@128 vs @256 showing the operator
is non-inert (measure effective band width). Novelty×Feasibility ≈ 4 × 4.

### Stage 3 — Amplitude/Phase-Asymmetric architecture + physics low-band operator  [high ceiling]
The full model. Shared **phase-preserving trunk** + an **amplitude-restoration branch** with a
learnable low-band multiplicative gain that mimics inverse atmospheric transmission
(`I = J·t + A_∞(1−t)`), *reused* for haze (amplitude attenuation) and low-band derain residual.
Degradation inferred implicitly; phase branch gated by a signal statistic (amp/phase
disagreement), acting on noise, quiet on haze. GPU-teacher extras: scale the backbone freely,
add a band-routed MoE (route by band = signal property, not degradation), and ×8 self-ensemble
+ tiled TTA (free ~0.1–0.2 dB). Novelty×Feasibility ≈ 4.5 × 3 — highest dehaze upside.

**Recommended:** ship Stage 1 as the anchor, fold in Stage 2 for the AdaIR-inertness story,
pursue Stage 3 for the dehaze-headroom win. Any one stage is a paper contribution; together
they are the model.

## The competitive bar (clean)

- **Denoise** (CBSD68 color σ15/25/50; not contaminated): leader ~34.25 (DACG-IR); AdaIR 34.12/31.45/28.19.
- **Derain** (Rain100L; not contaminated but saturated ~38–39): leader ~39.28 (DACG-IR). Low headroom
  → add Rain100H / real rain to have room to show a win.
- **Dehaze** (SOTS-outdoor; CONTAMINATED): published leader ClusIR ~32.85. On the clean disjoint-424
  split, AdaIR=30.07, HOGformer=31.04, MoCE-IR=31.00. **The 2026 leaders have no clean-split number
  → re-score ClusIR/DFC-IR/DACG-IR/SE-SymUNet on disjoint-424 = the honest bar + a free audit
  extension to 2026.** This is where the real headroom and the dehaze contribution live.

## Eval protocol (must match): RGB all-3-ch, no crop, [0,1] float, skimage PSNR, **SSIM 7×7 uniform**
(not 11×11 Gaussian), center-crop to ×16. Multi-seed ≥3 every load-bearing arm (the project's
#1 rule — single-pair results repeatedly flipped sign here).

## Primary risks
1. **Stage 0 may contradict us, not DFC-IR.** If rain error isn't low-band, Stage 1's rain
   weighting and Stage 3's rain-reuse weaken. Hence Stage 0 is first and gates the rest.
2. **Rain has phase structure** (oriented streaks) — the "rain=amplitude" simplification is
   partial; the phase branch must handle rain, not only noise.
3. **Noise corrupts phase broadband** — verify the phase branch helps denoise, not fights it.
4. **DFC-IR proximity** — must beat a magnitude-curve baseline head-to-head in ablation.
5. FFT on large maps is memory-heavy — fine for a GPU teacher, but budget it.
