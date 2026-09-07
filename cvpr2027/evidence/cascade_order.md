# Does sequential band-by-band degradation removal have an empirical basis?

**Measured 2026-09-08.** Script: `scripts/cascade_order_probe.py` (re-runnable, read-only
w.r.t. `runs/`; loads no checkpoint). Raw numbers: `cvpr2027/evidence/cascade_order.json`.

## Answer, up front

**No.** The bands are **exactly separable**, to 7 decimal places, on every task, on every
image. A cascade that removes one band at a time cannot reach any state a one-shot gated
block cannot reach in a single step. Ordering is therefore not a design choice with
consequences — it is a sort key, and it carries no information the band energies do not
already carry.

The measurement that decides it (§2) came back at **1.000000 ± 1.6e-07**. That is not a
weak null; it is the strongest null this project has produced.

Two secondary findings matter more than the null itself:

- **The order our error spectrum implied is wrong on denoise.** Low-to-high is the *worst*
  of the three orders tested on denoising, at every stage count, on all three sigmas
  (§4). It is right on derain and dehaze. Any "low bands first" claim generalised across
  tasks is contradicted by our own data.
- **The nonlinear headroom is real but is mostly not band-shaped.** A spatially varying
  oracle gain with **no frequency decomposition at all** captures 10.32 of the 11.80 dB of
  dehaze headroom and 2.24 of 3.48 dB on derain (§5). The thing worth building is spatial
  adaptivity, not a band cascade. Denoising is the one task where the band split does the
  work — and it is also the task where the bands are least concentrated, so staging it is
  the least natural.

## Data

Leak-free evaluation sets only. The `demo` roots (which inflate derain by +1.08 dB and
dehaze by +4.57 dB) are not touched by this script.

| set | root | images |
|---|---|---|
| denoise | `data/test/denoise/bsd68`, noise synthesised at eval, filename-seeded, σ ∈ {15,25,50} | 68 × 3 = **204** |
| derain | `data/test/derain/rain100L` (`input/` + `target/`) | **100** |
| dehaze | `data/test/dehaze/sots_clean` (`input/` + `target/`) | **424** |

**728 image-conditions total.** Bands: 6, radial, equal-width in Nyquist-normalised radius,
edges at 0/0.167/0.333/0.5/0.667/0.833/1.0 — the *identical* definition used by
`scripts/error_spectrum.py`, so §1 and §4 are directly comparable to the student-minus-teacher
excess measured there. PSNR is the project's AdaIR convention (clip to [0,1], round to uint8,
RGB, no border crop). All spreads below are ±1 s.d. across images unless stated.

---

## 1. Band-wise structure of the degradation itself

Fraction of residual energy ‖degraded − clean‖² per band, mean ± s.d. (%):

| task | b0 (lowest) | b1 | b2 | b3 | b4 | b5 (highest) |
|---|---:|---:|---:|---:|---:|---:|
| denoise σ15 | 5.2 ± 1.4 | 13.0 ± 0.2 | 21.6 ± 0.3 | **30.2 ± 0.5** | 24.0 ± 0.4 | 5.9 ± 0.1 |
| denoise σ25 | 5.4 ± 1.8 | 13.0 ± 0.3 | 21.6 ± 0.4 | **30.2 ± 0.6** | 23.9 ± 0.5 | 5.9 ± 0.1 |
| denoise σ50 | 6.3 ± 2.6 | 12.9 ± 0.4 | 21.4 ± 0.6 | **29.9 ± 0.8** | 23.7 ± 0.7 | 5.9 ± 0.2 |
| derain | **62.7 ± 6.4** | 25.0 ± 3.4 | 8.8 ± 2.4 | 2.8 ± 1.2 | 0.6 ± 0.3 | 0.0 ± 0.0 |
| dehaze | **98.4 ± 1.3** | 0.9 ± 0.7 | 0.4 ± 0.4 | 0.2 ± 0.2 | 0.1 ± 0.1 | 0.0 ± 0.0 |

Three qualitatively different pictures:

- **Dehaze is a one-band degradation.** 98.4% of the residual sits in b0, with a tight
  spread (p05–p95 = 95.9–99.6%). Haze is a near-DC brightness/contrast offset in this
  decomposition. Staging six removal steps for a degradation that lives in one band is
  five wasted stages.
- **Derain is two-band.** b0+b1 = 87.7%. Genuinely concentrated, and the per-image spread
  (b0 p05–p95 = 51.6–71.0%) is wide enough that a *fixed* stage allocation would be
  mis-sized for a substantial fraction of images.
- **Denoise is deliberately flat.** White Gaussian noise has flat power per frequency, so
  the per-band share follows band *area*: the radial bands are annuli, and b3 (the widest
  annulus fully inside the sampling square) carries the most. The spread is
  ±0.5% — i.e. this is a geometric constant of the band layout, not a property of the
  images. There is nothing to stage: **no band is special, because the degradation has no
  frequency structure to exploit.**

So concentration exists on two of three tasks — but concentration alone does not justify
staging. Staging is justified only if removing one band *changes what the best removal of
the next band is*. That is §2.

---

## 2. THE KEY MEASUREMENT — separable or entangled?

For each band b, the oracle scalar gain g_b\* minimising MSE when applied to that band of
the degraded image. Applied **alone** (all other bands at gain 1) versus **all together**.

| task | Σ individual (dB) | joint (dB) | ratio (dB) | **MSE-drop ratio** | max re-opt Δg |
|---|---:|---:|---:|---:|---:|
| denoise σ15 | 2.8235 ± 0.6791 | 3.9504 | 1.360 | **1.000000 ± 5.3e-08** | 2.4e-07 |
| denoise σ25 | 3.6123 ± 0.5496 | 5.7708 | 1.566 | **1.000000 ± 3.8e-08** | 2.4e-07 |
| denoise σ50 | 4.5430 ± 0.3446 | 8.1799 | 1.785 | **1.000000 ± 4.1e-08** | 2.4e-07 |
| derain | 1.2126 ± 0.5119 | 1.3297 | 1.075 | **1.000000 ± 1.6e-07** | 3.0e-07 |
| dehaze | 2.3220 ± 1.2576 | 2.3660 | 1.018 | **1.000000 ± 1.3e-07** | 1.2e-06 |

The MSE-drop ratio is 1.000000 at the 5th *and* 95th percentile on all five conditions —
not a mean hiding a spread. **The individual MSE reductions sum exactly to the joint
reduction.** The bands do not interact.

This is not an accident of our data, and it should not be re-measured hopefully on a
different dataset. Bands have disjoint frequency support, so by Parseval

  ‖ Σ_b g_b X_b − Y ‖² = Σ_b ‖ g_b X_b − Y_b ‖²

with **no cross terms**. The objective is a sum of B independent one-dimensional quadratics.
g_b\* depends on band b only, for any starting image, any degradation, any B. The empirical
part of the measurement is that this survives the real pipeline — clipping to [0,1] and
uint8 rounding, which are nonlinear — and it does: the greedy re-optimisation (§3) re-derives
each remaining band's gain against the *current* reconstruction at every stage, and the
largest drift from the one-shot gain across all 728 images and all stages is **1.2e-06**.

### The trap: the dB ratio is superadditive and means nothing

Read the "ratio (dB)" column alone and denoising looks like the strongly entangled task
(1.79× at σ50) and dehaze like the separable one (1.02×). That reading is wrong. dB is a
log of MSE, and for fractional reductions a, b:

  log(1/(1−a)) + log(1/(1−b)) < log(1/(1−a−b))

always. The joint gain in dB *must* exceed the sum of individual gains in dB, with zero band
interaction, purely because (1−a)(1−b) > 1−a−b. The script confirms the size of this
artefact directly: for denoise σ25 the dB predicted by treating the bands as fully
independent and compounding their MSE drops is 3.4610, and the actual joint is 5.7668 —
the whole 1.566× "interaction" is arithmetic. The gap is largest where the *total* fraction
of MSE removed is largest (denoise σ50 removes the most), which is exactly the log's
signature and the opposite of what an entanglement story would predict.

**Stated loudly, because it would have been an easy false positive:** anyone measuring
this in dB would have concluded that denoise bands interact 1.79× and built the cascade.

### Consequence

A cascade of B band-gain stages has exactly the same reachable set as one gated block with
B gains, and reaches it with the same parameters. Staging adds latency, adds B−1 intermediate
activations to keep on an NPU, and buys nothing. **For any linear band operator the cascade
idea is closed.**

---

## 3. Order, and how many stages

Greedy: apply the best single band, re-optimise the remaining bands on the residual, repeat.
Because §2 holds, re-optimisation is a no-op and greedy degenerates to *sorting bands by
their MSE drop*. The order is therefore fully determined in advance by §1-type statistics —
it is not something the cascade discovers.

Modal greedy order and cumulative PSNR (dB) after k stages:

| task | order | k=0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| denoise σ15 | b3→b4→b2→b5→b1→b0 | 24.830 | 25.877 | 27.090 | 27.893 | 28.437 | 28.750 | 28.780 |
| denoise σ25 | b3→b4→b2→b5→b1→b0 | 20.535 | 21.823 | 23.331 | 24.697 | 25.533 | 26.258 | 26.306 |
| denoise σ50 | b3→b4→b2→b1→b5→b0 | 15.001 | 16.531 | 18.179 | 20.175 | 21.644 | 23.071 | 23.181 |
| derain | b0→b1→b2→b3→b4→b5 | 25.523 | 26.251 | 26.672 | 26.810 | 26.846 | 26.853 | 26.853 |
| dehaze | b0→b1→b2→b3→b4→b5 | 15.860 | 18.121 | 18.179 | 18.207 | 18.222 | 18.226 | 18.226 |

Per-image agreement on the first stage: dehaze picks b0 in **424/424** images, derain picks
b0 in **92/100** (b1 in the other 8), denoise picks b3 in 36/68 (σ15), 61/68 (σ25), 68/68
(σ50). The full greedy sequence equals low→high in **99.5%** of dehaze images and **92%** of
derain images, and in **0%** of denoise images at every sigma.

**Effective stages, against our reproducibility floors** (derain 0.192/0.160/0.108,
denoise 0.121/0.116/0.066, dehaze 0.166/0.088/0.203 by iteration window) — how many stages
until the remainder to the joint optimum falls below the floor:

| task | joint optimum | shortfall after 1 stage | after 2 | after 3 | stages that matter |
|---|---:|---:|---:|---:|---|
| dehaze | 18.226 | 0.105 | 0.047 | 0.019 | **1** |
| derain | 26.853 | 0.602 | 0.181 | 0.043 | **2–3** |
| denoise σ25 | 26.306 | 4.483 | 2.975 | 1.609 | **6 (all)** |

Dehaze needs one gain. Derain needs two, maybe three. Denoise needs every band and gets no
concentration benefit at all. **There is no common stage count**, which by itself rules out
a fixed-depth cascade shared across the three degradations — the all-in-one setting this
project actually targets.

Note also what "greedy reaches the joint optimum in fewer degrees of freedom" would have to
mean here: it does not. Greedy after k stages uses k of the B gains and is exactly the
best k-subset — no better than picking those k gains directly in a one-shot block.

---

## 4. Does the order our error spectrum implies actually win?

Our student-minus-teacher MSE excess on derain was 20.1 / 55.1 / 15.5 / 7.9 / 1.3 / 0.1 %
(lowest band first), 75% in the two lowest bands, implying low-to-high. Tested explicitly
against high-to-low, cumulative PSNR (dB) after k stages:

| task | order | k=1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---:|---:|---:|---:|---:|---:|
| derain | low→high | **26.246** | **26.672** | **26.810** | **26.846** | **26.853** | 26.853 |
| | high→low | 25.524 | 25.530 | 25.557 | 25.655 | 26.020 | 26.853 |
| dehaze | low→high | **18.121** | **18.179** | **18.207** | **18.222** | **18.226** | 18.226 |
| | high→low | 15.860 | 15.862 | 15.870 | 15.887 | 15.922 | 18.226 |
| denoise σ25 | low→high | 20.567 | 20.784 | 21.479 | 23.102 | 25.397 | 26.306 |
| | high→low | **20.820** | **21.992** | **23.831** | **25.426** | **26.243** | 26.306 |
| denoise σ50 | low→high | 15.049 | 15.465 | 16.435 | 18.508 | 21.701 | 23.181 |
| | high→low | **15.336** | **16.585** | **18.710** | **21.104** | **23.066** | 23.181 |

- **Derain and dehaze: low-to-high wins decisively** at every stage count, and matches greedy
  almost exactly (derain low→high is within 0.006 dB of greedy at every k). The
  error-spectrum expectation is confirmed on the task it was measured on.
- **Denoise: low-to-high loses at every stage count, on all three sigmas** — by 1.21 dB at
  k=2, 2.35 dB at k=3 (σ25). High-to-low wins, and greedy (mid-out, b3 first) beats both.
  **This contradicts the expectation and must not be smoothed over:** the derain error
  spectrum is a fact about *derain*, and generalising "low bands first" to the all-in-one
  setting would order the denoise stages backwards.

All three orders converge to the identical joint optimum at k=B, as §2 requires. Order
affects only the *partial* sums — i.e. it matters only if you intend to truncate the
cascade, and then it must be task-conditional, which is a degradation classifier, not a
cascade.

---

## 5. The ceiling, and where the nonlinear headroom actually is

### First, a correction on what "the oracle is worth +0.68/+0.87 dB" means

The linear band oracle measured **here** is applied to the *degraded input* and is worth
+1.330 ± 0.630 dB derain, +2.366 ± 1.287 dB dehaze, +5.771 ± 1.702 dB denoise σ25. These are
**not** the +0.68 dB dehaze / +0.87 dB derain figures in `DECISIONS.md`, which are the oracle
filter applied on top of a *model output*. They are not comparable and should not be quoted
against each other. The input-side numbers look larger only because the input is much further
from clean: the oracle-filtered derain input reaches 26.85 dB while the teacher reaches
38.64 dB. **A global band-gain filter is not a restoration method** — it recovers less than a
third of what the teacher recovers on derain — and its ceiling is not the interesting number.

What §2 does establish, and what is baseline-independent, is that the separability proof
holds for *any* starting image, including a model output. So the +0.68/+0.87 ceiling on the
model-output side is equally un-improvable by staging.

### Nonlinear headroom: per-patch oracle band gains

The one thing a cascade could offer that a linear block cannot is a *nonlinear* stage. To
size that, an oracle whose band gains vary **spatially** (least-squares optimal gains per
p×p patch) versus the single global gain per band:

| task | patch | gain vs degraded | over global band gains | **1-band spatial (no band split)** | bands add | dof/img |
|---|---:|---:|---:|---:|---:|---:|
| denoise σ25 | 64 | 6.273 ± 1.728 | 0.513 ± 0.287 | 0.293 ± 0.274 | **5.980 ± 1.729** | 210 |
| | 32 | 6.514 ± 1.744 | 0.743 ± 0.401 | 0.365 ± 0.357 | **6.149 ± 1.746** | 900 |
| | 16 | 6.792 ± 1.779 | 1.021 ± 0.492 | 0.418 ± 0.393 | **6.374 ± 1.777** | 3600 |
| derain | 64 | 1.891 ± 0.700 | 0.570 ± 0.216 | 1.213 ± 0.409 | 0.678 ± 0.415 | 210 |
| | 32 | 2.448 ± 0.786 | 1.119 ± 0.300 | 1.578 ± 0.509 | 0.870 ± 0.447 | 900 |
| | 16 | 3.481 ± 0.941 | 2.151 ± 0.447 | **2.241 ± 0.644** | 1.240 ± 0.523 | 3600 |
| dehaze | 64 | 8.158 ± 2.163 | 5.858 ± 2.296 | **7.447 ± 2.208** | 0.711 ± 0.290 | 333 |
| | 32 | 9.925 ± 2.388 | 7.601 ± 2.558 | **8.902 ± 2.446** | 1.023 ± 0.356 | 1428 |
| | 16 | 11.803 ± 2.586 | 9.437 ± 2.777 | **10.320 ± 2.632** | 1.483 ± 0.463 | 5895 |

"1-band spatial" is the control: **one** spatially varying scalar gain per patch, with the
frequency decomposition removed entirely (1/6 the degrees of freedom). It is the number that
says whether the headroom is *band-shaped* or merely *spatial*.

- **Dehaze: the headroom is spatial, not spectral.** A per-patch scalar gain with no bands at
  all gets 10.32 of the 11.80 dB. Adding a 6-band split on top adds 1.48 dB for 6× the
  parameters. This is what a transmission/airlight map is, and it says the mechanism to build
  for haze is spatial modulation, not band staging.
- **Derain: mostly spatial too.** 2.24 of 3.48 dB from the band-free spatial gain; the band
  split adds 1.24 dB. Rain is spatially localised streaks, and locality buys more than the
  frequency split does.
- **Denoise: genuinely spectral.** Spatial-only gets 0.42 dB; the band split adds 6.37 dB.
  This is the one task where frequency processing is clearly the right primitive — and it is
  also (§1) the task with no band concentration and (§3) the task needing all six stages.
  The task where bands matter is the task where staging them makes least sense.

**Honest caveat on these numbers.** This is an oracle with 210–5895 free parameters *per
image*, fitted against the true clean target. It is an upper bound on what any spatially
adaptive mechanism could reach, not an achievable gain; halving the patch size monotonically
raises it, which is the signature of a bound growing with degrees of freedom, not of a
mechanism getting better. The dehaze spread (±2.6 dB at p=16) is twice the ±1.301 dB
cross-seed band for that task, so per-image variation here dwarfs anything we could
resolve. Report it as "where the headroom lies", never as "dB available".

---

## Verdict

**Does sequential band removal have an empirical basis in our data? No.**

1. The bands are exactly separable (MSE-drop ratio 1.000000 ± 1.6e-07 over 728
   image-conditions; greedy re-optimisation drift ≤ 1.2e-06). A cascade of band-gain stages
   is provably equivalent to a one-shot gated block. This follows from Parseval on disjoint
   supports and survives clipping and uint8 quantisation — it will not change with more data,
   more bands, or a different backbone.
2. The apparent 1.02–1.79× superadditivity in dB is the logarithm, not band interaction.
   Do not build on it.
3. **Order** is not discovered by staging — it is a sort by band energy, known in advance.
   Where truncation is contemplated: low→high for derain and dehaze (greedy agrees in 92% /
   99.5% of images), but **mid-out / high→low for denoise, where low→high is the worst
   order tested**. There is no single order for the all-in-one setting.
4. **Stages:** dehaze 1, derain 2–3, denoise 6. No common depth.
5. **PSNR actually available:** nothing, from linear staging, beyond what the existing
   one-shot block already reaches. The real headroom is spatially varying gain — and the
   control shows it is 87% (dehaze) and 64% (derain) capturable **without any band
   decomposition**. If effort goes anywhere, it should go to a spatially conditioned gain
   for haze/rain, and the frequency split should be kept for denoising, where it is worth
   6.37 dB of oracle headroom against 0.42 for spatial-only.

**Recommendation: do not build the cascade.** The two things this measurement says are worth
building are (a) spatial conditioning of the existing gains, and (b) task-conditional band
emphasis — because the correct band ordering is opposite on denoise to what it is on
derain/dehaze, which is a fact about the *degradation*, not the architecture.

## Reproducing

```bash
# devon, ~9 min on CPU (deliberately not GPU: keeps the training arms unaffected)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adair-distill
cd /home/minura/fyp-adair-distill
python scripts/cascade_order_probe.py            # writes cvpr2027/evidence/cascade_order.json
python scripts/cascade_order_probe.py --limit 4 --sigmas 25 --out /tmp/smoke.json   # smoke test
```
