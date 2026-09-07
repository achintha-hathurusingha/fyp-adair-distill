# Fact-check — `freq_report.html` ("The Frequency Investigation")

Checked 2026-09-08 against `git log` (348 commits), `reports/`, `cvpr2027/`, and the JSON
evidence on devon (`/home/minura/fyp-adair-distill`). Adversarial pass: the goal was to
find what is wrong.

**Headline:** the arithmetic is overwhelmingly sound — most figures reproduce verbatim from
the record. The failures are concentrated in **attribution** (three "X caused Y" claims the
record assigns to a different cause), **axis/label errors** in two figures, and **one
counting error** that inverts a conclusion. Nine items need fixing before this is shown to
anyone.

Legend: **C** = confirmed · **W** = wrong · **U** = unverifiable · **O** = overstated /
missing caveat the record explicitly carries.

---

## Masthead

| # | claim | verdict | source / correct value |
|---|---|---|---|
| M1 | 45 frequency commits | **U** | No inclusion rule is stated and none is recoverable. 201 commits fall in 2026-08-29…09-08. A subject-keyword scan (`freq\|fft\|band\|dfmg\|spectr\|mask\|dfc\|orient\|plancherel\|wavelet\|cascade\|sbg\|steerable\|laplacian\|lfw\|gctx`) returns **55**; removing clearly-unrelated hits (cached-teacher steps `1c7c2cd`/`f3c0b6f`, `268ad97` DERAIN-ONLY, `6578d44` W50 prereg) gives ~50. Several genuinely frequency commits carry no keyword in the subject (`8984edc` the error-spectrum decomposition; `3c528a8` the LF-loss throughput), so a body-inclusive count is higher still. 45 is in the right region but is not reproducible as stated. |
| M2 | 11 days | **C** | 2026-08-29 → 2026-09-08 inclusive = 11 calendar days, with commits on every one (`git log --date=short`, per-day counts 21/8/13/42/21/16/8/20/20/28/4). |
| M3 | 6 blocks built | **C, with a caveat** | The six (DFMG v1 `cdd8eeb`; DFMG-V2/BANK `6f43df7`; S12-SBG `a552927`; SteerableBandGate `fcb5ac3`; S18/S18B-GCTX `8984edc`/`ae2ec9c`; S20-FCASCADE `d67afb5`) all exist. But the set is arbitrary: it **excludes** `LaplacianFrequencyGate` (built, then deleted before training — `negative_results.md` A1) and the S3.1/S3.2 reparameterisable oriented block (`667b4f7`, "built and gated", abandoned mid-run), and it **includes** GCTX, which the record frames as the *spatial* retarget **away from** the frequency line (`8984edc`: "The band-gate line is dropped"). |
| M4 | **0 survived** | **W (premature)** | **S18B-GCTX is training on devon right now** — `runs/s18b_gctx/S18B-GCTX/S18B-GCTX_seed0_20260908_010636/`, GPU occupied (6.9 GB). S20-FCASCADE was committed 2026-09-08 with `prog_weight` set to 0.0 (`0130800`) and has no result. If both count among the six, at most **4 of 6** are settled. Defensible restatements: "6 built, 4 settled, 0 survived" or "0 of the 4 that have results". |

---

## §0 — Why frequency at all

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 0.1 | mask half-width `h//128 * rate` floors to zero under 256 px | **C** | `negative_results.md` A1: `(h // 128 * rate).int()`, `rate ≈ 0.5`; AdaIR trains on 128 px patches. |
| 0.2 | FFT/IFFT round-trip 2.4e-07 | **C** | `negative_results.md` A1; `DECISIONS.md` B3. |
| 0.3 | module reduces to `torch.abs()` | **C** | `negative_results.md` A1. |
| 0.4 | `rate_conv` gets exactly zero gradient | **C** | `DECISIONS.md` B3 (`rate_conv` emits 0.4997–0.5004 after 149 epochs); `theory/band_decomposition.md` V12: `max|∂M/∂τ| = 0.0000e+00` at h=64. |
| 0.5 | **released checkpoint reproduces the published table to four decimals on all three tasks** | **W** | `DECISIONS.md` B3: **31.2534 / 38.6412 / 31.0626 against published 31.2533 / 38.64 / 31.06.** Denoise agrees to 3 dp and *differs in the 4th*; derain and dehaze are published to **2 dp only**, so a four-decimal comparison is not possible. The record's own phrasing is **"to within 0.01 dB"** (`151fb0d`, GATE G3). Same overstatement recurs in §6's "What survives" table ("reproduces the published table **exactly**"). |
| 0.6 | repaired mask worth +0.056 dB | **C** | `dehaze_dataset_comparison.md:148`; `full_report/fyp_full_report.tex:248` — mask-on/off ablation, 372 held-out images, Wilcoxon p = 4.1e-8, +0.244 concentrated on dehaze. The checkpoint is genuinely fine-tuned (`fsd_mask_is_brightness.md` §1). **Disambiguate:** `negative_results.md` A1 gives a *different* number for a *different* experiment — "the fix is worth ~0.00 dB; every arm landed within 0.02 dB of baseline" (repaired-and-retrained arms). Both are in the record; the report should say which it means. |
| 0.7 | Table 7 does not reproduce: fixed 28.738 > full 28.674; learned worst at 27.953 | **C** | `research_plan/SESSION_CONTEXT.md:497–498` (TEST18, all five variants retrained from scratch). 27.953 is indeed below the no-AFLB baseline of 28.572. |
| 0.8 | deleting the branch costs 0.10 dB | **C** | `SESSION_CONTEXT.md`: AdaIR-minus-frequency 28.572 vs full 28.674. |
| 0.9 | "Six tests confirmed it, including retraining all five variants" | **C** | `SESSION_CONTEXT.md`; `negative_results.md` Part B (TEST01–06R). |
| 0.10 | — | **O (omission)** | The report never mentions the 2026-09-07 finding (`3d4d064`, `cvpr2027/evidence/fsd_mask_is_brightness.md`) that the **repaired** mask is 86% explained by mean luminance + contrast (r = +0.922 with mean luminance) and is blind to white noise. That is a stronger version of §0's own thesis and it also rhymes with §2's brightness confound; leaving it out is a missed strengthening, not an error. |

---

## §1 — The premise test

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 1.1 | blind spectral degradation ID 93.6%, chance 33.3%, clean control exactly at chance | **C** | `fd42000` (same-scene, scene-grouped CV, `scripts/spectral_samescene.py`); `afl_conditioning_assessment.md:105`. |
| 1.2 | FFT 90.7 / hand Laplacian 89.0 / learned converter 88.3 / direct label head 97.0 | **C (verbatim)** | `1ec5938`, scene-disjoint test, chance 33.3%. |
| 1.3 | "beating even the FFT ceiling by 6.3 points" | **O** | Number correct, but the same commit carries the caveat the report drops: *"the FFT row is a linear probe on a fixed feature while DIRECT is a trained CNN, so those two are **not capacity-matched**."* Calling 90.7 "the FFT ceiling" and reporting that the control beat it is exactly the comparison the source disclaims. The **matched** comparison (converter 88.3 vs direct 97.0, identical backbone/data/optimiser) is the one the conclusion rests on, and the report does state that correctly. |
| 1.4 | converter spectrum reconstruction r = 0.672 | **C** | `1ec5938` ("per-sample r = 0.672"). |
| 1.5 | kernel fidelity: denoise −0.12/−0.05/−0.02, dehaze −0.01/+0.02/+0.00, derain −1.62/−0.24/−0.13 at 3/7/11 | **C** | `freq_spatial_review/review.md` §1 table; `f05bf09`. 300 paired crops fitted, 80 held-out. |
| 1.6 | ceilings +5.01 denoise / +0.68 dehaze / +0.87 derain | **C as numbers, contested as a baseline** | `review.md` §1 "full-filter gain"; `f05bf09`. **Three problems, see 1.7–1.9.** |
| 1.7 | (baseline) | **O / QUESTION** | The record contradicts itself about what these are measured on. `research_plan/plan.md` C3 (2026-09-01): *"best achievable linear filter over the **degraded input**"*. `cvpr2027/evidence/cascade_order.md` §5 (2026-09-08, newest): *"These are **not** the +0.68 dB dehaze / +0.87 dB derain figures in DECISIONS.md, which are the oracle filter applied on top of a **model output**. They are not comparable and should not be quoted against each other."* The input-side band oracle it measured is +1.330 derain / +2.366 dehaze / +5.771 denoise σ25. The report picks one reading silently, and its figure puts the (input-side) kernel-truncation columns and the ceiling column in one picture. → **QUESTION 1**. |
| 1.8 | (corpus) | **O** | `freq_to_spatial.py` runs on **same-scene *synthetic*** degradations (`add_noise`/`add_haze`/`add_rain`), 128 px crops. `s0_1_oriented_ceiling.md`'s scope correction says `add_rain`'s screen composite imposes a luminance anti-correlation (−0.466 vs Rain100L's −0.085, d = 2.74) that *specifically handicaps the larger model*, and that on the real benchmark **the full linear ceiling is +0.22 dB on Rain100L, not +0.87**. This cuts the report's way (the true ceiling is *lower*), but the figure should not present +0.87 as a benchmark quantity. |
| 1.9 | **"Two of the three cross-seed noise bands we later measured are wider than this ceiling"** | **W** | Cross-seed bands: **denoise ±0.041, derain ±0.378, dehaze ±1.301** (`two_paper_plan.md:1295-96`, `evidence/dehaze_floor_reaudit.md:18-19`). Ceilings: +5.01 / +0.87 / +0.68. **Only dehaze (1.301 > 0.68) is wider — one of three, not two.** `DECISIONS.md:633` and `lit/frequency_blocks_review.md:72` say so explicitly: *"dehaze is unmeasurable in principle and **derain is the only task where a frequency block can be demonstrated**."* (Note: commit `8984edc` loosely says both are "below what two seeds can resolve" — the record is internally inconsistent here, but 0.378 < 0.87 settles it.) |
| 1.10 | "It took another eight days and five more blocks to act on that" | **C-ish** | Aug 30 → Sep 8 is 9 days; "five more blocks" after DFMG-as-first is consistent with M3's list. Low risk. |

---

## §2 — The geometry, and a confound caught in time

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 2.1 | table values +0.104/+0.091/+0.149/+0.304; +0.412/+0.666/+0.800/+1.264; +0.397/+0.647/+0.739/+1.044; +0.388/+0.625/+0.627/+0.894 | **C (verbatim)** | `reports/reparam_gate/s0_4_adaptive_band_gate.md`, "Corrected measurements" table (DC pinned, both arms fitted on the held-out half). |
| 2.2 | **the four columns are "B=4 / B=8 / B=16 / B=24"** | **W** | The source's four columns are **radial B=4 \| radial B=24 \| oriented B=4 \| oriented B=24** — two geometries × two band counts, *not* a B sweep. The report's chart axis is mislabeled, and consequently its headline **+1.264 is "oriented B=24", not "B=24"**. (A genuine B=4/8/16/24 sweep does exist — S0.4b: +0.375/+0.443/+0.503/+0.510 — but that is the *DC-free, confounded* top/bottom design.) |
| 2.3 | **"recovers a far larger genuine gain, 0.305 dB across the split, which no amount of overfitting explains"** | **W (misattribution)** | Number is real, meaning is inverted. Source: *"Independent evidence: a pooled alpha of ≤ 24 parameters over 100 images **drops** 0.305 dB across the split, which no amount of overfitting can explain."* That is the **static** arm's PSNR **loss** between top and bottom halves, offered as independent proof that the split carries a domain shift. It is not the size of the recovered adaptive gain. The report has spliced the source's trailing clause onto a different subject. |
| 2.4 | +0.20 build bar | **C** | `s0_4_adaptive_band_gate.md`: "Every design that removes the luminance shift clears the +0.20 build bar, the most conservative by 2x." |
| 2.5 | **"the gain saturates by B=8 and extra bands buy almost nothing"** | **W** | No source says this. `s0_4` §"Design finding: prefer SMALL B" argues for small B because the **surviving fraction** falls 55% → 47% as B goes 4 → 24 (marginal bands are increasingly fitted noise) and because op count is lowest there. The **raw gain rises monotonically with B in every table** (+0.375→+0.510 confounded; +0.412→+1.264 interleaved). "Saturates" in this project is a statement about kernel size k (+0.384 at k=11 vs +0.385 at k=15), not about B. |
| 2.6 | ceiling paradox +0.789 native / +0.53 at 128-crop / +0.22 stated ceiling | **C** | `s0_4_adaptive_band_gate.md:107–117`. |
| 2.7 | **"The cause was resolution"** | **W (misattribution)** | The source lists resolution as **"partial"** and names a different cause: *"**The actual cause — neither family is a subset of the other.**"* S0.1's filter is DC-pinned (`oriented_ceiling.py:133` mean-preserves); the band-gain family has a free α₀ containing DC. S0.4e then measured the mean worth **+0.371 of the +0.789** (static DC-free +0.789 vs static DC-pinned +0.374 — `plan.md:1270`), i.e. the DC difference dominates. The report's closing sentence ("Two numbers had been compared that never measured the same thing") is right; the stated cause is the secondary one. |
| 2.8 | (missing caveats) | **O** | Two the source states in bold and the report omits: (a) *"Every number here is an **oracle with ground-truth access** … These bound what is **available**, never what is **reachable**."* (b) *"**Oriented is NOT converged**: it falls monotonically with strip width (B=24: 1.215 / 1.044 / 0.894) and is still falling at W=64. **No oriented figure here should be treated as a converged estimate.**"* — which is precisely the +1.264 and +0.800 the report headlines. The overall status in the record is *"S3.4 REOPENED on radial geometry, **unresolved on oriented**"*, not the report's "Now you believe it." |
| 2.9 | geometry 98.3 oriented / 97.5 radial / 93.3 square | **C** | `SESSION_CONTEXT.md:507`; `plan.md:55`; dims matched at 24; degradation-ID, whole gain on rain. |
| 2.10 | 49 of 49 taps at k=7 | **C** | `s0_1_oriented_ceiling.md` random-support table. |
| 2.11 | oriented within 0.013 dB of the unconstrained oracle; random support far behind | **C** | Same table: oriented4−full is −0.001/−0.005/−0.013 at k=11/15/21 while random−full loses 0.862/0.857/2.048. |

---

## §3 — DFMG, built FFT-free

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 3.1 | Plancherel residual 1.97e-16 | **C** | `dfmg_novelty.md:28` (`scripts/plancherel_verify.py`); repeated in `negative_results.md`, `theory/sequential_band_removal.md:126`. |
| 3.2 | export gate: 6 operator types, +0.30% parameters | **C** | `dfmg_novelty.md:52` — Gate-G1 ops = Conv, GlobalAveragePool, Mul, Relu, Sigmoid, Add; 22,184 params for two gates on a 7.45M student. |
| 3.3 | "zero new ONNX op types" (same caption line) | **U** | The measured Gate-G1 statement is *"ALL SUPPORTED, zero UNKNOWN/CAUTION on qnn/tflite/tensorrt"*. "Zero new ONNX op types **against the baseline's 28**" is the **SteerableBandGate's** measurement (`fcb5ac3`), not DFMG's. Probably true for DFMG (its six ops are all in the baseline histogram) but it is not a measurement anyone made. |
| 3.4 | v1: +0.230 derain, +0.381 dehaze, denoise flat, closes 0.203 dB of the mean teacher gap | **C** | `0c35e29` verbatim. |
| 3.5 | v1 clean re-score 30.589 / 35.268 / 28.707 / 31.522 | **C (exact)** | `reports/arm_rescores.json` → 30.58948 / 35.26787 / 28.70740 / 31.52159. |
| 3.6 | "logged at the time as promising, not established: n = 1" | **C** | `0c35e29`: "PROMISING NOT ESTABLISHED - n=1". |
| 3.7 | "a power is one number per band — it discards phase entirely" | **C** | `theory/band_decomposition.md`: P_b is exactly phase-invariant (randomising phase at fixed \|X̂\| moves every band power by 3.43e-16). |

---

## §4 — The collapse

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 4.1 | v2 derain −0.18 to −0.26 over six consecutive checkpoints, stopped at 24k | **C** | `a989a47` verbatim ("opposite sign to v1 (+0.386 at 24k)"). |
| 4.2 | `build_config` silently drops unknown top-level keys → DFC loss inert | **C** | `e8f994b`; `negative_results.md` A4. |
| 4.3 | bank-only arm came out bit-identical to v2 | **C** | `e8f994b`: "Caught because BANK (dfc=0) was bit-identical to V2 (dfc=0.05)". |
| 4.4 | fresh control moved derain +0.230 → −0.060 | **C** | `acb5aba`; arithmetic checks in `arm_rescores.json` (35.26787 − 35.32773 = −0.0599). |
| 4.5 | original control OOM-killed at 39k, resumed on different hardware | **C** | `d9fcb37`. |
| 4.6 | "so the basis bank **alone caused** the regression" | **C as the record's own wording, but n=1** | `e8f994b` says exactly this. Note it rests on **one arm, one seed, stopped at 24k, six checkpoints**, against a single fresh control. Worth a hedge given the report's own thesis about single-pair claims. |
| 4.7 | "**Dehaze survived both controls** (+0.381, +0.404) and was, at that point, the real effect" | **C for 2026-09-04, but the report skips the first supersession** | `acb5aba` says exactly this. **However:** on 2026-09-05 `fe82b2f` corrected it — three replicates gave **+0.404 / +0.184 / +0.410**, one *inside* the floor, so *"the previously reported +0.404 / 2× floor is corrected to a mean of +0.333 with the per-run magnitude unestablished."* The **same day** `afb847c`/`DECISIONS.md` B2 re-audited the 90k dehaze floor from **0.203 to ~0.561**, which alone puts +0.404 inside the floor. The report jumps straight from 09-04 to the 09-07 seed-2 reversal. The "at that point" hedge saves it from being a live superseded claim, but the bolded "Dehaze survived both controls" reads as a standing statement and the n=3 correction should be in the timeline. |

---

## §5 — The reckoning

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 5.1 | seed 0 dehaze +0.4196, t = +11.1, 12/13 | **C** | `DECISIONS.md` 2026-09-07 table; `fc4114f`. (t = 11.1 is the block-of-4 statistic; naive t = 7.2. The report using 11.1 matches the record's own headline.) |
| 5.2 | seed 2 dehaze −0.4198, t = −23.3, 13/13 | **C** | `fc4114f`; `DECISIONS.md`. |
| 5.3 | two-seed mean −0.0001 | **C** | Same. |
| 5.4 | same-seed runs agree to 0.000000 dB over 23 iterations, launched four days apart | **C** | `DECISIONS.md` 2026-09-07 §1; `0f3d7af`. |
| 5.5 | final-weight re-score reproduces the flip at +0.404 then −0.301 | **C** | `b244ad6`: *"dehaze +0.404 at seed 0 and −0.301 at seed 2, derain −0.060 then +0.270. Two routes, one conclusion."* |
| 5.6 | layout bug: `weight[b*C:(b+1)*C]` wrong vs `weight[b::B]` correct | **C** | `8f42ffc`; `DECISIONS.md` 2026-09-07. |
| 5.7 | "1 distinct filter of 4" | **C** | Same: measured on a freshly constructed gate at **C=8, B=4, K=7**. |
| 5.8 | **"verified on 6 of 6 channels"** | **U / likely W** | The record's test used **C=8**, and its wording is *"4 distinct filters of 4 on **every channel inspected**"* with no count. `git log --all -S'6 of 6'` returns nothing; the string appears nowhere in the repo. Either the channel count is 8 or the "6 of 6" came from somewhere outside the record. → **QUESTION 3**. |
| 5.9 | **"Gram eigenvalue 1.17e-15 rising to 0.538 after the fix"** | **W (misattribution)** | The pair **1.167e-15 → 0.5379** is real, but it is *old DFMG vs the* ***SteerableBandGate*** — a different block built on **orders-1+2 steerable atoms** (`fcb5ac3` item 1), not the layout fix. That same commit states: *"Fixing the band/channel layout is necessary but **NOT sufficient**."* And `theory/band_decomposition.md:49` is explicit: *"after the band/channel index fix the bank's Gram **still** has λ_min = 7.77e-16 — rank 3, not 4."* (The tabulated pair at k=11 is 7.77e-16 → 3.24e-01, `band_decomposition.md:381`, V15.) **The layout fix does not raise the Gram eigenvalue; the steerable redesign does.** As written the report credits a fix with a property it demonstrably does not have. |
| 5.10 | S17 at width 24: denoise −0.0146, derain −0.1990, dehaze −0.7520, all 13/13 | **C** | `872dd29`; `DECISIONS.md`/`two_paper_plan.md` S17 entry (block-of-4 t = −22.6 / −25.3 / −30.3; final-weight re-score agrees at −0.016 / −0.192 / −0.804). |
| 5.11 | "Every DFMG arm ever run — v1, v2, DFC, and the width-24 retry — trained a degenerate block" | **C** | `8f42ffc` names exactly B0V3-DFMG seeds 0 and 2, DFMG-DFC, DFMG-V2, S17-W24-DFMG. (Correctly omits `B0V3-DFMG-BANK`, which the record says *"may be unaffected — not yet verified"*.) |
| 5.12 | **"The stronger the host model, the more the degenerate block cost it."** | **O (causal claim from 2 points)** | The record states this as an *interpretation* — *"That is a coherent picture"* — over two data points: a 2-seed coin flip at width 16 and a **single-seed** paired test at width 24. Presented in the report as a demonstrated law. Same class of error the report itself indicts elsewhere. |

---

## §6 — The autopsy

| # | claim | verdict | source / correct value |
|---|---|---|---|
| 6.1 | derain gap by band 20.1 / 55.1 / 15.5 / 7.9 / 1.3 / 0.1 % | **C** | `evidence/cascade_order.md` §4; `8984edc`; `scripts/error_spectrum.py`. |
| 6.2 | 75% in the two lowest bands | **C** | 20.1 + 55.1 = 75.2. |
| 6.3 | 1.4% above b3 | **C** | 1.3 + 0.1 = 1.4. |
| 6.4 | **the fourth bar is labelled "b3–b5" and shows 7.9%** | **W (label)** | 7.9% is **b3 alone**; b3+b4+b5 = **9.3%**. As drawn the four bars sum to 98.6%. Either relabel the bar "b3" (and add a 1.4% sliver for b4–b5) or change the number to 9.3%. |
| 6.5 | AFENet ~69% in the lowest of three bands over 1000+ pairs, attributed to accumulation | **C as to content, O as to framing** | `lit/sequential_band_removal.md:800-819`. Two caveats the record states and the report drops: (a) the 69% is **read off a bar chart** — *"the ordering and rough ratio are trustworthy and the third decimal is not"*; (b) the report calls it **"Independently corroborated"**, while the source says the opposite in bold: *"**No paper decomposes a student-teacher gap by band, so nothing directly corroborates our figure** — AFENet measures degradation energy (rainy vs clean), we measure residual model error (student vs teacher). Agreement in direction between two different quantities is **convergence, not duplication**."* This is a different-quantity comparison dressed as corroboration. |
| 6.6 | separability ratio 1.000000 ± 1.6e-07 | **C** | `cascade_order.md` §2 (derain row; all five conditions read 1.000000, at the 5th and 95th percentile). |
| 6.7 | the same ratio in dB reads 1.02–1.79 | **C** | 1.018 (dehaze) … 1.785 (denoise σ50). |
| 6.8 | denoise σ25 compounding predicts 3.461 dB vs actual joint 5.767 | **C** | `cascade_order.md` §2: 3.4610 predicted, 5.7668 actual. |
| 6.9 | MSSNet 31.59 vs 31.58 | **C** | `lit/sequential_band_removal.md:344, 905` — MSSNet-Single (4 stages, one scale) 31.59 vs MSSNet-Multi-Small (6 stages, 3 scales) 31.58, parameter-matched. |
| 6.10 | PT-MWRN +0.03 dB, "the closest published analogue" | **C** | `lit/sequential_band_removal.md` §4.3 title and rows 891/910. |
| 6.11 | linear cascade expressivity 0.37% | **C** | `0130800`: *"re-fitting the one-shot's gains recovers the cascade's effective filter to 0.37% mean relative residual."* |
| 6.12 | per-patch spatial oracle captures 10.32 of 11.80 dB dehaze | **C** | `cascade_order.md` §5, patch 16. The report's framing ("where the headroom lies") matches the source's explicit instruction; the oracle caveat (5,895 free params/image, bound rises as patch shrinks) is not quoted but the report does not misuse it. |
| 6.13 | cross-seed bands ±1.301 dehaze / ±0.378 derain | **C** | `dehaze_floor_reaudit.md:18-19`; `two_paper_plan.md:1295-96`. (Denoise is ±0.041 — see 1.9.) |
| 6.14 | separable-mask identity 5.551e-16 | **C** | `theory/sequential_band_removal.md:127`; `a552927`. |
| 6.15 | oriented atoms rank 2 at 1.14e-16 | **C** | `theory/band_decomposition.md:35`; `two_paper_plan.md:1728`. |
| 6.16 | "the released checkpoint reproduces the published table **exactly**" | **W** | Same as 0.5 — the record says "to within 0.01 dB". |
| 6.17 | "Six blocks were built and none survived" | **W (premature)** | See M4. |

---

## Retraction audit (asked for specifically)

The report **does** handle the two headline retractions correctly and in narrative order:
derain +0.230 → −0.060 (§4) and dehaze +0.42 → two-seed null (§5). No superseded figure is
presented as the current verdict. Three softer issues:

1. **The n=3 dehaze correction is skipped** (item 4.7): +0.404 / +0.184 / +0.410 → mean
   +0.333 with per-run magnitude unestablished (`fe82b2f`, 2026-09-05), plus the 90k dehaze
   floor re-audit from 0.203 to ~0.561 the same day (`DECISIONS.md` B2). Both landed
   *between* the report's §4 and §5.
2. **`+0.056` needs its experiment named** (item 0.6) — the record holds two different
   "what the repaired mask is worth" numbers.
3. **`+0.85 dB` is correctly avoided.** `two_paper_plan.md` §E flags that figure as naming
   two different quantities; the report never uses it. Good.

## "X caused Y" audit (asked for specifically)

Three claims where the record supports only correlation, a different cause, or one seed:

- **§2 "The cause was resolution"** (2.7) — record names DC-pinning as the actual cause and
  resolution as partial.
- **§5 "Gram eigenvalue … after the fix"** (5.9) — record says the fix explicitly does *not*
  do this; the steerable redesign does.
- **§5 "The stronger the host model, the more the degenerate block cost it"** (5.12) — two
  points, one of them single-seed; the record calls it "a coherent picture".

Borderline, worth a hedge: **§4 "the basis bank alone caused the regression"** (4.6) — the
record's own wording, but n=1 at 24k.

## Baseline-mismatch audit (asked for specifically)

- **The known instance is present and unflagged** (1.7): +0.68/+0.87 vs input-side
  +1.330/+2.366/+5.771. `cascade_order.md` §5 says in terms that they "are not comparable
  and should not be quoted against each other", and the record disagrees with itself about
  which side +0.68/+0.87 sit on.
- **A second instance**: the AFENet 69% is degradation energy (rainy vs clean); ours is
  student-minus-teacher model error. The report calls it corroboration (6.5).
- **A third, milder**: §1's 93.6% and 90.7% are two different experiments on two different
  feature sets, presented adjacently as "the spectrum".

---

# MUST-FIX, by severity

1. **§1 deep box — "two of the three cross-seed noise bands are wider than this ceiling."**
   Only **one** is (dehaze, ±1.301 > +0.68). Derain ±0.378 < +0.87 and denoise ±0.041 <
   +5.01. The record's conclusion is the opposite of the report's: *"derain is the only task
   where a frequency block can be demonstrated."* This inverts a load-bearing claim.
2. **§5 — "Gram eigenvalue 1.17e-15 rising to 0.538 after the fix."** The rise belongs to
   the SteerableBandGate's orders-1+2 steerable atoms, not the layout fix; after the layout
   fix λ_min stays 7.77e-16 (rank 3, not 4). Credits a one-line index fix with a property it
   does not have.
3. **§2 — "The cause was resolution."** The record says resolution is *partial* and the
   actual cause is that neither filter family contains the other (DC pinned vs free α₀),
   with the mean worth +0.371 of the +0.789.
4. **§2 chart — the four columns are not B=4/8/16/24.** They are radial-4 / radial-24 /
   oriented-4 / oriented-24. The headline +1.264 is *oriented B=24*, which the same source
   says is **not converged** and must not be read as an estimate.
5. **§2 — "0.305 dB across the split" is the static arm's PSNR *drop*, not the recovered
   gain.** The clause "which no amount of overfitting explains" belongs to the drop.
6. **§0 and §6 — "reproduces the published table to four decimals / exactly."** The
   published values are 31.2533 / 38.64 / 31.06; ours are 31.2534 / 38.6412 / 31.0626. Use
   the record's own phrasing: **"to within 0.01 dB"**.
7. **§2 — "the gain saturates by B=8."** Not in the record; the raw gain rises monotonically
   to B=24. The record's reason for small B is the falling *surviving fraction* (55%→47%)
   and op cost.
8. **Masthead — "0 survived."** S18B-GCTX is training on devon as of this check and
   S20-FCASCADE has no result. Restate as "0 of the settled arms", or exclude GCTX and the
   cascade from the six.
9. **§6 chart — the "b3–b5" bar shows 7.9%.** That is b3 alone; b3–b5 is 9.3%.

**Should-fix (accuracy of framing, not of arithmetic):**

10. §6 — "Independently corroborated" for AFENet; the source says nothing corroborates the
    figure and that the two quantities differ.
11. §1 — restore the capacity-matching caveat on FFT-vs-direct (90.7 vs 97.0).
12. §1 — say that +5.01/+0.68/+0.87 are on synthetic same-scene degradations at 128 px, and
    that the Rain100L linear ceiling is +0.22 dB.
13. §2 — restore the two omitted caveats: GT-access oracle (bounds *available*, not
    *reachable*) and "oriented is NOT converged".
14. §4 — add the 2026-09-05 n=3 dehaze correction (+0.333 mean, one replicate inside floor)
    and the dehaze floor re-audit 0.203 → 0.561.
15. §5 — soften "the stronger the host model, the more it cost it" to the record's "a
    coherent picture" (2 points, one single-seed).
16. §5 — "verified on 6 of 6 channels" has no source; the record's gate was C=8.
17. §3 — "zero new ONNX op types" is the SteerableBandGate's measurement, not DFMG's.
18. §0 — say which experiment the +0.056 comes from (mask-on/off on 372 held-out images),
    since `negative_results.md` A1 carries a different ~0.00 dB figure for the retrained arms.

---

# QUESTIONS (parent session to answer — I did not guess)

1. **Which baseline was intended for +0.68 / +0.87?** `plan.md` C3 (09-01) says "best
   achievable linear filter over the **degraded input**"; `cascade_order.md` §5 (09-08,
   newest) says they are "the oracle filter applied on top of a **model output**" and that
   the input-side figures (+1.330 / +2.366 / +5.771) are not comparable. Both cannot be
   right. Which is the intended reading, and should §1's figure state it?
2. **What inclusion rule produced "45 frequency commits"?** I can reproduce 55 by subject
   keyword over the 11-day window, ~50 after removing clearly-unrelated hits, and more if
   commit bodies count. Give me the rule and I will state the exact number.
3. **Where does "verified on 6 of 6 channels" come from?** The record's fresh-gate test is
   C=8, B=4, K=7 and says only "every channel inspected". `git log --all -S'6 of 6'` is
   empty. Should this read 8 of 8, or 4 distinct of 4?
4. **Do GCTX and the progressive cascade belong inside the "6 blocks built"?** The record
   frames GCTX as the *spatial* retarget away from the frequency line (`8984edc`), and S18B
   is still training. If they count, "0 survived" is premature; if they do not, the count is
   4 (or 6 if LaplacianFrequencyGate and the S3.1 reparam block are added instead).
5. **§2's chart — was the intent a geometry comparison (as measured) or a B sweep?** If a B
   sweep is wanted, the only B=4/8/16/24 table in the record is S0.4b (+0.375/+0.443/
   +0.503/+0.510), which is the DC-free, top/bottom-confounded design — i.e. the one the
   section is arguing against.
6. **Is the report meant to be current as of 2026-09-08?** If so, §6's "the line is now
   closed" sits alongside a live S18B-GCTX arm and a just-committed S20-FCASCADE; a
   one-line "what is still running" note would remove the tension.

---

*Sources are file paths and commit hashes in `/home/minura/fyp-adair-distill`. Nothing was
modified; this file is the only artefact written.*
