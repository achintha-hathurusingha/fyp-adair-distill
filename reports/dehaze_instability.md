# Why dehaze is our noisiest measurement

Diagnosis run 2026-09-08 on devon, read-only. No training was started, stopped or touched
(`S11-W32-KD` on devon and `S11-W24-KD-LONG` on qbits were both left alone; `pkill` was not used).
All model evaluation used `/home/minura/venvs/sots-audit/bin/python`; nothing was installed.
Scratch scripts are `/tmp/dehazediag_*.py`, raw outputs `/tmp/dehazediag_*.json`.

**Provenance check passed before anything else was believed.** My harness reproduces, to the
digit, every published number for the checkpoints it re-scores: S11-W24-KD seeds 0/1/2 dehaze
`30.3717 / 29.8106 / 29.8130`, derain `36.2222 / 36.0584 / 36.1418`; B0V3 seeds 0/1/2 dehaze
`28.3038 / 29.1672 / 28.3266`; AdaIR teacher `31.4568`(s25) / `38.6412` / `30.0719`. Everything
below is measured on the same path that produced those.

---

## VERDICT

**Dehaze PSNR is dominated by a smooth low-frequency veil in the residual, and the run-to-run
variance is variation in that veil — not in dehazing quality.** 78.3 % of the dehaze residual's
energy sits in 64x64 block means (derain 3.8 %, denoise 0.5 %); removing the smooth part of the
residual is worth **+7.58 dB** on dehaze and **+0.14 dB** on derain. **The number that settles it:
across 6 independent checkpoints (2 architectures x 3 seeds) a checkpoint's dehaze PSNR is
predicted by its mean per-image global brightness error at r = −0.9905**, and de-veiling removes
**82 %** (S11-W24-KD) / **55 %** (B0V3) of the cross-seed dehaze variance while removing **0 %** of
derain's. Your hypothesis is confirmed in mechanism but **wrong in one part and not a student
defect**: PSNR is *not* more brightness-sensitive on dehaze than on derain — our models simply make
**14x larger** global errors there — and the **AdaIR teacher is worse than our student** (+2.71 dB
recoverable vs +2.29 dB), so this is a property of the task and of RESIDE, not of our distillation.

---

## 1. THE DECISIVE TEST — per-image global offset and affine correction

`runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth`, iteration 90,000,
16,632,387 parameters (counted from the checkpoint), raw weights, `strict=True`, the locked
`src/eval/evaluate.py` + `ADAIR_DEFAULT` path. For every image: (a) PSNR as normally computed,
(b) PSNR after `pred + b` with `b = mean(clean − pred)`, (c) PSNR after least-squares `a·pred + b`.

| set | n | (a) raw | (b) +global offset | (c) +global affine | gain (b) | gain (c) |
|---|---:|---:|---:|---:|---:|---:|
| **sots_clean** | 424 | **30.3717** | **32.6618** | **33.4369** | **+2.2901** | **+3.0652** |
| rain100L | 100 | 36.2222 | 36.2739 | 36.2833 | +0.0517 | +0.0611 |
| bsd68 s15 | 68 | 33.7951 | 33.7964 | 33.7978 | +0.0013 | +0.0028 |
| bsd68 s25 | 68 | 31.1580 | 31.1596 | 31.1603 | +0.0016 | +0.0023 |
| bsd68 s50 | 68 | 27.9232 | 27.9272 | 27.9296 | +0.0040 | +0.0064 |

**One scalar per image is worth 2.29 dB on dehaze, 0.05 dB on derain and 0.002 dB on denoise —
a 44x / 1,400x ratio.** The hypothesis is confirmed.

**Distribution of the gain, not just the mean** (dehaze, n=424): mean +2.2901, **median +1.5041**,
IQR 3.1972, range **[−0.0096, +9.9709]**. So it is not a handful of images: the *median* image
gains 1.5 dB from a single constant. Exact MSE decomposition `MSE = var(r) + mean(r)²` gives the
**DC fraction of MSE**: dehaze mean **0.3285**, median 0.2823, Q1 0.0885, Q3 0.5388, **max 0.8977**
(one image where 90 % of the error is a constant); derain 0.0117; denoise-s25 0.0003.

**The optimal offset, in real units.** Dehaze median |b| = 0.01509 = **3.85/255**, mean b =
**+0.01946** (the model is systematically *too dark*), range [−0.0363, +0.1133] = [−9.3, +28.9]/255.
Derain median |b| = 0.00105 = **0.27/255**. Denoise-s25 = **0.07/255**. Optimal gain `a`: dehaze
0.9840 ± 0.0453, derain 0.9991 ± 0.0044.

Per-channel offsets (3 numbers instead of 1) add only +0.017 dB over the single global scalar on
dehaze, so this is a **luminance** error, not a colour cast.

### 1b. It is a smooth veil, not only a constant

I extended the correction to a per-channel k x k block-mean field of the residual (`lf-k`), i.e.
remove all residual structure coarser than k pixels:

| set | raw | +offset (1 px scale = whole image) | lf128 | lf64 | lf32 | residual energy in 64px block means |
|---|---:|---:|---:|---:|---:|---:|
| **sots_clean** | 30.3717 | 32.6618 | **35.7721** | **37.9563** | **39.8308** | **0.7830** |
| rain100L | 36.2222 | 36.2739 | 36.2871 | 36.3591 | 36.5015 | 0.0383 |

**+7.58 dB on dehaze vs +0.14 dB on derain at 64 px.** Nearly four-fifths of what our dehaze PSNR
measures is a smooth veil. Block-mean energy fractions at 16 px: dehaze 0.8845, derain 0.1242,
denoise 0.0266.

### 1c. It is NOT our student's defect — the teacher is worse, and the haze itself is affine

Same harness, `weights_stable/models/adair3d.ckpt`, and an "identity" row where the hazy input
itself is scored as the prediction:

| model | set | raw | +offset | +affine | gain (offset) | mean b |
|---|---|---:|---:|---:|---:|---:|
| **AdaIR teacher** | sots_clean | 30.0719 | 32.7771 | 33.3863 | **+2.7052** | +6.46/255 |
| AdaIR teacher | rain100L | 38.6412 | 38.7095 | 38.7275 | +0.0683 | −0.11/255 |
| AdaIR teacher | bsd68 s25 | 31.4568 | 31.4575 | 31.4579 | +0.0007 | +0.03/255 |
| **identity (hazy in)** | sots_clean | 15.8599 | 20.7528 | **28.9792** | +4.8930 | −35.6/255 |
| identity (rainy in) | rain100L | 25.5234 | 26.2060 | 26.5114 | +0.6826 | −5.7/255 |

Two consequences.

1. A 28.7M-parameter published teacher leaves **more** recoverable global error than our 16.6M
   student does. This is intrinsic to dehazing on RESIDE, not something distillation introduced.
2. **An oracle 2-parameter global affine fit applied to the raw hazy input scores 28.98 dB on
   `sots_clean`** — 1.39 dB below our fully trained 16.6M student and *above* every B0V3 seed
   (28.30 / 29.17 / 28.33). Of the student's +14.51 dB over the hazy input, **+13.12 dB is
   reachable by two global numbers per image.** That is the physics: `I = J·t + A(1−t)`, and for a
   scene of roughly uniform depth that is exactly a global affine map. Dehaze PSNR on SOTS is
   mostly a global-constant estimation contest.

---

## 2. THE CAUSAL LINK TO CROSS-SEED VARIANCE

Six checkpoints, all at iteration 90,000, all clean-regime: S11-W24-KD seeds 0/1/2 and B0V3 seeds
0/1/2 (`runs/b0v3_s0_clean`, `runs/b0v3` seed1, `runs/b0v3_s2`).

### 2a. Cross-seed SD under each metric

| arm | set | SD raw | SD +offset | SD lf128 | SD lf64 | SD lf32 | variance removed (lf128) |
|---|---|---:|---:|---:|---:|---:|---:|
| **S11-W24-KD** | dehaze | **0.3232** | 0.1906 | **0.1373** | 0.1337 | 0.1177 | **82.0 %** |
| S11-W24-KD | derain | 0.0819 | 0.0864 | 0.0883 | 0.0861 | 0.0846 | −16 % (none) |
| S11-W24-KD | denoise s25 | 0.0115 | 0.0115 | — | — | — | ~0 % |
| **B0V3** | dehaze | **0.4920** | 0.3722 | **0.3319** | 0.3367 | 0.2968 | **54.5 %** |
| B0V3 | derain | 0.2553 | 0.2477 | 0.2450 | 0.2457 | 0.2439 | 6 % |
| B0V3 | denoise s25 | 0.0322 | 0.0322 | — | — | — | ~0 % |

The global-constant term alone removes **65.2 %** (S11-W24-KD) and **42.8 %** (B0V3) of the
cross-seed dehaze *variance*. Extending to the full smooth veil at 128 px takes it to **82.0 %** and
**54.5 %**. On derain and denoise, both corrections remove **nothing** — confirming this is a
dehaze-specific mechanism and not an artefact of the correction method.

### 2b. The single strongest number in this document

| checkpoint | mean b (dehaze) | mean \|b\| | dehaze PSNR |
|---|---:|---:|---:|
| S11-W24-KD seed 0 | +4.96/255 | 0.02248 | 30.3717 |
| S11-W24-KD seed 1 | +6.07/255 | 0.02600 | 29.8106 |
| S11-W24-KD seed 2 | +5.92/255 | 0.02557 | 29.8130 |
| B0V3 seed 0 | +8.02/255 | 0.03230 | 28.3038 |
| B0V3 seed 1 | +6.53/255 | 0.02740 | 29.1672 |
| B0V3 seed 2 | +7.79/255 | 0.03176 | 28.3266 |

**corr(mean |b|, dehaze PSNR) over all six checkpoints = −0.9905.** Within S11-W24-KD: −0.9942.
Within B0V3: −0.9971. The same correlation on derain is −0.5474 and *changes sign* between the two
arms (+0.5902 / −0.9099); on denoise −0.5321, also sign-inconsistent. Only dehaze shows it, and it
is nearly deterministic. n = 6 (and n = 3 within arm), so read this as a very strong descriptive
association, not an estimated coefficient.

**Be precise about what this licenses.** `mean |b|` *predicts* the seed's dehaze PSNR almost
perfectly, but *removing* the constant only removes 65 % / 43 % of the variance (§2a). `mean |b|`
is a proxy for the whole smooth-veil error, of which the exact global constant is the largest but
not the only part. The defensible statement is: **the run-to-run variation in dehaze PSNR is
variation in the learned global/low-frequency light level, and about 80 % of it can be removed by
correcting that.**

### 2c. Why PSNR converts small brightness wobble into large dB — and the part of the hypothesis that is WRONG

Exact (modulo clipping), from the stored per-image `mse_raw` and `b`:
`MSE(δ) = (mse_raw − b²) + (b − δ)²` for a uniform brightness shift δ applied to every prediction.

| set-mean PSNR change, δ = | −2/255 | −1/255 | −0.5/255 | 0 | +0.5/255 | +1/255 | +2/255 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sots_clean | −0.9381 | −0.4045 | −0.1834 | 0 | +0.1418 | +0.2400 | +0.3067 |
| rain100L | −0.9256 | −0.1851 | −0.0064 | 0 | −0.1726 | −0.4990 | −1.4449 |
| bsd68 s25 | −0.4057 | −0.1126 | −0.0316 | 0 | −0.0194 | −0.0886 | −0.3607 |

**PSNR is roughly as sensitive to a global brightness shift on derain as on dehaze** (±2/255 costs
about 1 dB on both). So "PSNR is extremely sensitive to a global brightness offset" is true but is
*not* what makes dehaze special. What makes dehaze special is that **the models actually make
errors of that size on dehaze and do not on the other tasks** — median |b| 3.85/255 vs 0.27/255
(derain, 14x smaller) and 0.07/255 (denoise, 52x smaller). Note also that dehaze sits on a *slope*
(+0.24 dB is still available at +1/255) whereas derain sits at its minimum: the dehaze models are
not at the brightness optimum, so any wobble moves the score first-order.

---

## 3. PER-IMAGE DISTRIBUTION — is the dehaze mean carried by a few catastrophic images?

**No.** The spread is uniformly enormous, not outlier-driven. (S11-W24-KD seed 0.)

| set | n | mean | SD across images | median | IQR | min | max | mean dropping worst 5 % | shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **sots_clean** | 424 | 30.3717 | **5.1813** | 30.7588 | 7.5812 | 16.5977 | 42.1752 | 30.9655 | **+0.5938** |
| rain100L | 100 | 36.2222 | 3.4425 | 36.4529 | 4.4449 | 21.8430 | 44.1175 | 36.6402 | +0.4180 |
| bsd68 s25 | 68 | 31.1580 | 2.2933 | 30.9171 | 2.4611 | 26.5676 | 39.7028 | 31.4063 | +0.2483 |

Dropping the worst 5 % moves dehaze by +0.594 dB — larger than derain's +0.418, but not by the
kind of factor that would signal an outlier problem, and rain100L's single worst image (`rain-024`
at 21.84, 7.9 dB below the next worst) is the more classic outlier pattern of the two. This is
**not** the derain-specialist failure mode again (a +0.254 mean carried by one image at +10.83).
Worst dehaze images: `0335_1_0.2` 16.60, `0093_0.8_0.08` 18.36, `1945_0.9_0.12` 18.57,
`0150_0.8_0.16` 18.62, `0145_0.8_0.12` 18.73. Best: `1880_0.9_0.08` 42.18, `0287_0.95_0.08` 41.47.

The consequence of SD = 5.18 dB across 424 images is that the set mean is a fragile *level*: the
image-level SE is 0.25 dB. But since the eval set is fixed across seeds, that does **not** by itself
create cross-seed variance — see §5 for why the paired test that removes it is still not a fix.

---

## 4. HAZE DENSITY — the set spans a wide range, but beta does NOT predict PSNR strongly

All 424 filenames parse as `<scene>_<A>_<beta>`. A in {0.8, 0.85, 0.9, 0.95, 1.0};
beta in {0.08, 0.12, 0.16, 0.2}.

| beta | n | mean PSNR | SD | median | range |
|---:|---:|---:|---:|---:|---|
| 0.08 | 126 | 32.674 | 5.021 | 33.604 | [18.36, 42.18] |
| 0.12 | 105 | 30.362 | 4.879 | 30.655 | [18.57, 40.90] |
| 0.16 | 90 | 29.410 | 5.163 | 29.161 | [18.62, 38.76] |
| 0.20 | 103 | 28.405 | 4.651 | 28.386 | [16.60, 38.77] |

corr(beta, PSNR) = **−0.3100**; corr(A, PSNR) = +0.0584. **R² of PSNR ~ 1 + beta + A = 0.0970**;
adding the clean image's mean luminance takes it only to 0.1997.

**So: the set does span a 4.27 dB difficulty range across beta buckets, but beta explains under
10 % of the per-image variance — the within-bucket SD (~5 dB) is larger than the between-bucket
span.** Haze density is a real but minor part of the story; it is not the reason the mean moves.
It matters for a different reason: the eval set is **not a balanced factorial** (126/105/90/103
across beta; 116/91/93/57/67 across A), so any comparison against a differently-composed dehaze
subset — including published SOTS-500 figures — is comparing different difficulty mixtures.

**Train/test haze distributions differ, and this is verified at source.** `Train/Dehaze/synthetic`
is a perfect 5 x 7 factorial: A in {0.8, 0.85, 0.9, 0.95, 1.0} x beta in
{0.04, 0.06, 0.08, 0.1, 0.12, 0.16, 0.2}, exactly 2,061 images per cell = 72,135. The test set uses
only 4 of those 7 beta values and **excludes the two easiest (0.04, 0.06), which are 28.6 % of all
dehaze training presentations**, plus 0.1.

---

## 5. EXPOSURE — passes per unique scene

Verified at source, not assumed. `src/train/train.py:1006` sets
`length = total_iters x accum x micro_bs = 90,000 x 2 x 16 = 2,880,000`;
`MultiTaskTrainDataset` splits that into equal per-task streams, `stream_length = 960,000`
(printed directly by my instantiation of the real dataset). `BalancedTaskBatchSampler` gives each
task 16/3 = 5.33 slots per micro-batch, so **960,000 presentations per task** — the figure in the
brief is confirmed. Item counts read from the constructed dataset: denoise 5,144, derain **200**,
dehaze 72,135.

| task | unique training scenes | presentations | passes per unique scene |
|---|---:|---:|---:|
| denoise | 5,144 clean images | 960,000 | **186.6** |
| derain | **200** pairs (`Train/Derain` is 200 `input/` + 200 `target/`, not 400 pairs) | 960,000 | **4,800** |
| dehaze | **2,061** clean scenes (72,135 hazy = 2,061 x 35) | 960,000 | **465.8** (13.31 per hazy *file*) |

**Plainly: denoise is the most under-trained per unique scene (186.6 passes), not dehaze.** Derain
is the most over-exposed by a factor of 26 (4,800 passes over 200 pairs). Dehaze sits in between.
The brief's ratio claim is confirmed exactly — 72,135 / 2,061 = 35.000, and the 35 is the
A x beta factorial, so **dehaze's corpus is 35x redundant and contains only 2,061 unique scenes**;
but that does not make it the least-exposed task.

`_listed_images` behaviour is **confirmed**: no arm's config passes a `list` key for dehaze
(`dehaze: {input: Train/Dehaze/synthetic, target: Train/Dehaze/clear}` in both
`runs/s11_w24_kd/.../config.yaml` and the live `runs/s11_w32_kd/.../config.yaml`), so
`_listed_images` returns `_list_images(input_dir)` — the whole 72,135-file directory.
Pairing is `src/data/datasets.py:resolve_pair_target`: for dehaze, target =
`target_dir / f"{stem.split('_')[0]}.png"` with a cross-suffix fallback (needed here, since
`Train/Dehaze/clear` ships `.jpg`). So **35 hazy files share one clean target**, and the same rule
is used by training and by evaluation — one function, no divergence.

---

## 6. THE EVALUATION REGIME — validation *is* the final re-score set, at full resolution

* The live `S11-W32-KD` config's `eval.val_tasks` reads `test/denoise/bsd68`,
  `test/derain/rain100L`, `test/dehaze/sots_clean` — **identical** to the clean re-score roots in
  `scripts/rescore_clean.py`. Same for `s11_w24_kd`. No leak, and no validation/re-score mismatch.
  (Note the corollary already recorded elsewhere: because validation runs on the test sets,
  `best.pth` is model selection on test — `last.pth` is the honest checkpoint, and everything here
  uses `last.pth`.)
* Validation runs **full images**, not crops: `PairedTestDataset` centre-crops to a multiple of 16
  and evaluates at native resolution (`trainer.py` comments this explicitly). No resize anywhere.
* **Dehaze images are a different and far more heterogeneous size.** Raw `sots_clean` inputs have
  **72 distinct sizes**, all 550 px wide with heights from ~309 to ~736 (most common 550x413, 228 of
  424); after the base-16 crop that is **28 distinct shapes**, mean 251,510 px. rain100L and bsd68
  are uniformly 481x321 / 321x481 -> 480x320, **153,600 px**. Dehaze images are 1.64x larger on
  average and span portrait and landscape; the other two sets do not vary at all.
* **Training patches are 128x128; dehaze evaluation is on ~544 x ~500 images.** This matters only
  for dehaze, because dehaze is the only task whose solution needs a *global* estimate. I measured
  it directly: for each image, forward the full image and forward the central 128x128 crop, then
  score both on the same central region.

| set | mean b (full-image forward) | mean b (128px-crop forward) | mean \|b\| full -> crop | PSNR full -> crop |
|---|---:|---:|---:|---:|
| sots_clean | +5.62/255 | +8.03/255 | 0.02837 -> 0.03988 (+41 %) | 31.2894 -> 29.1913 (**−2.098**) |
| rain100L | −0.33/255 | +0.13/255 | 0.00198 -> 0.00443 (+124 %) | 35.7108 -> 34.8886 (−0.822) |

  The global level the model outputs genuinely depends on how much of the image it can see — it is
  computed from global context, not locally. **Adversarially: the *relative* growth is larger for
  derain (+124 %) than dehaze (+41 %), so field-of-view sensitivity is not itself dehaze-specific.**
  What is dehaze-specific is that the absolute error is 14-20x bigger at both extents, so the same
  relative wobble costs an order of magnitude more dB. The honest conclusion is that the global
  constant is a *context-dependent, weakly-constrained* quantity that training (128 px crops only)
  never pins down at evaluation scale.

---

## 7. GRADIENTS — verified at source, and the brief's framing needs one correction

The quoted per-task gradient norms are real: `reports/derain_arm_design.md` section 2a, S11-W24-KD
seed 0 `last.pth`, raw weights, CPU, eval() mode, GT Charbonnier only, patch 128, 20 batches x 5
images. I re-ran the same protocol independently (20 x 5, same checkpoint, GPU):

| task | recorded (derain_arm_design.md) | CV | my replication | CV |
|---|---|---:|---|---:|
| denoise | 0.05815 ± 0.03821 | **0.657** | 0.04677 ± 0.01988 | 0.425 |
| derain | 0.08009 ± 0.01024 | 0.128 | 0.08257 ± 0.01455 | 0.176 |
| dehaze | **0.47281 ± 0.22998** | 0.486 | **0.44083 ± 0.19919** | 0.452 |

**Magnitude reproduces (dehaze ~5.3x derain). The CV framing does not survive.** In the recorded
table *denoise* has the highest CV (0.657), and in my replication denoise (0.425) and dehaze
(0.452) are indistinguishable. Denoise is by far our *most* stable task in PSNR (cross-seed SD
0.0115 dB). **Gradient CV therefore does not explain PSNR instability and should not be cited as
evidence for it.**

What the gradient *does* say, and it supports the veil story:

* **Where the dehaze gradient lives** (my measurement, fraction of squared-gradient energy):
  dehaze `intro` **50.6 %** + `ending` **30.5 %** = **81.1 % in the first and last convolutions** —
  exactly the layers that set global input/output scale. Denoise: `ending` 74.4 %, `intro` 9.2 %.
  Derain: `ending` 92.8 %. This matches the recorded per-group table, where `intro` is 53.9x larger
  for dehaze than for derain.
* **DC-matched target test.** Re-taking the gradient against `clean − mean(clean − pred)` (the same
  target with the global offset already satisfied) drops the **dehaze** gradient norm from 0.44083
  to 0.20453 — a **53.6 %** reduction. Denoise drops 12.5 %. **Over half the dehaze gradient's
  magnitude is the global constant.**
* **On training crops** (the real `MultiTaskTrainDataset`, patch 128, 20 x 5 per task):
  `|mean residual| / rms(residual)` = **0.5734** for dehaze, 0.1196 derain, 0.0236 denoise. Squared,
  that is **32.9 % of dehaze training MSE being one constant** — independently matching the 32.85 %
  DC fraction measured on `sots_clean`. The veil is present during training, not just at test.
* **Which branch?** `strip_pool` carries **~0.0 %** of the gradient energy for every task in my
  measurement (1.4 % of the dehaze norm in the recorded per-group table), so `use_strip_pool` is
  **not** the source. `use_dcp_prior` cannot be ablated on a trained checkpoint: it changes
  `intro` from a 4->C to a 3->C convolution, so the weights do not load. That ablation requires a
  retrain — **not established either way**.

**One of my own numbers is invalid and I am flagging it rather than reporting it.** The DC-matched
gradient for *derain* came out 5.2x *larger*, which is an artefact of Charbonnier's `eps=1e-3`:
**55.9 %** of derain training residuals are below eps, i.e. in the quadratic near-zero-gradient
regime, and adding a constant pushes them into the linear regime. Dehaze has only 5.7 % of pixels
below eps, so its −53.6 % is not affected. Ignore the derain cell.

Two mechanistic contributors worth recording while we are here:

1. **Loss/metric mismatch.** Training minimises Charbonnier (~L1) and we report PSNR (~L2). L1
   targets the conditional median and puts no special weight on getting the global mean right;
   L2/PSNR punishes exactly that. The two disagree most on a uniform offset — the error dehaze
   actually makes.
2. **KD propagates the bias.** `trainer.py:926`, `kd_weight = 1.0`, unmasked: half the dehaze pixel
   loss is Charbonnier against the teacher's output, and the teacher's own dehaze output carries a
   **+6.46/255** mean global offset (§1c). We are teaching the student to reproduce a DC-biased
   target with the same weight as the ground truth.

---

## 8. CONTAMINATION — re-established at source, with a correction to the stated figure

`scripts/make_sots_clean.py` exists and I re-ran its set arithmetic directly against the data:

* SOTS-outdoor: **500 hazy images**, **492 clear scenes**.
* `reports/reside_required_clear.txt`: **2,061** OTS clear stems.
* Name collisions between them: **75 scenes** (the script's docstring says 75, and reports content
  verification at 64x64 normalised cross-correlation, all 75 at 1.0000).
* Those 75 scenes account for **76 hazy images**, which is where `reports/sots_overlap_audit.json`'s
  `overlap.n = 76` comes from.

**So the brief's "76 of 492 scenes" conflates two counts. It is 75 of 492 *scenes*, equal to
76 of 500 *hazy images*.** The rest of the finding stands: `sots_overlap_audit.json` records
PromptIR at 30.595 on the full 500, 34.766 on the 76 overlapping, **29.848 on the 424 disjoint** —
a 4.92 dB memorisation gap and 0.75 dB of inflation.

**`sots_clean` IS the deduplicated set, and I verified it independently:** 424 input symlinks +
417 target symlinks into `data/dehaze/RESIDE/SOTS/outdoor/`, and the intersection of its scene
stems with the 2,061 OTS stems is **0**. (424 = 417 scenes + 7 scenes that carry two hazy variants:
0051, 0076, 0086, 0108, 0253, 0287, 0320.) Also confirmed: `bsd68` = 68 images, `rain100L` = 100
input / 100 target.

---

## WHAT THIS MEANS FOR HOW WE MEASURE DEHAZE

### The one thing to stop doing

**Stop reporting a dehaze PSNR delta from one seed per cell.** Using the pooled cross-seed
SD from our only two 3-seed arms (σ_dehaze = 0.4163, σ_derain = 0.1896, σ_denoise = 0.0263), the
seeds per arm needed to resolve an effect at 80 % power, α = 0.05 two-sided, are:

| effect to resolve | seeds/arm, dehaze | derain | denoise |
|---|---:|---:|---:|
| 0.30 dB | **30** | 7 | 1 |
| 0.50 dB | **11** | 3 | 1 |
| 1.00 dB | **3** | 1 | 1 |

The live `S11-W32-KD` arm's dehaze delta of −0.51 dB at 18k is **0.87 SE** of a single-draw
difference. Its derain delta of +0.44 is 1.64 SE. Neither is a result yet, and the dehaze one will
not become one at n = 1 no matter how many checkpoints it drifts across.

### 1. Report the dehaze error as two numbers, always

Every dehaze row should carry **PSNR** and **PSNR-after-per-image-global-offset**, and the gap
between them. That gap is the veil term. It costs one extra scalar per image, it is exactly
reproducible, and it tells the reader (and us) whether a claimed dehaze gain is a real dehazing
gain or a brightness-calibration gain. Concretely: of B0V3 seed 1's notorious +0.86 dB over its
siblings, +0.65 dB survives DC correction and +0.57 dB survives lf128 — so **that outlier is mostly
real**, which we did not previously know. Conversely, if a future arm's dehaze gain vanishes under
the correction, it is a brightness artefact and should not be claimed.

### 2. Do NOT switch the primary metric to DC-corrected PSNR

I tested this and it does not work, and I would rather say so than recommend it. Comparing the
S11-W24-KD arm against B0V3 (3 seeds each), effect / pooled-cross-seed-SD:

| metric | dehaze effect | pooled SD | effect/SD |
|---|---:|---:|---:|
| PSNR raw | +1.3993 | 0.4163 | **3.36** |
| PSNR +global offset | +1.0006 | 0.2957 | 3.38 |
| PSNR lf128 | +0.9301 | 0.2540 | 3.66 |

The correction removes noise, but it removes real signal too — part of what KD and capacity buy on
dehaze *is* better global light estimation. It is a diagnostic, not a replacement.

### 3. Add SSIM as a co-primary for dehaze — it is the only change that measurably helps

Same comparison, using the `ssim_dehaze` / `ssim_derain` already stored in
`reports/arm_rescores.json` and `reports/clean_eval_rescore.json`:

| metric | effect (S11-W24-KD − B0V3, 3-seed means) | pooled cross-seed SD | effect/SD |
|---|---:|---:|---:|
| dehaze **PSNR** | +1.3993 | 0.4163 | **3.36** |
| dehaze **SSIM** | +0.005500 | 0.0012466 | **4.41** |
| derain PSNR | +0.8369 | 0.1896 | 4.41 |
| derain SSIM | +0.0064667 | 0.0015547 | 4.16 |

**Under SSIM, dehaze is no longer our noisiest task — it is exactly as discriminative as derain.**
SSIM's local luminance normalisation is largely blind to the global veil that PSNR spends 78 % of
its dynamic range on. Caveat, stated plainly: this rests on 2 arms x 3 seeds, so treat the 3.36 ->
4.41 improvement as indicative and re-check it when a third 3-seed arm exists.

### 4. Use paired per-image tests only INSIDE a seed-matched design — never instead of seeds

The paired per-image SE is small: 0.075 dB on dehaze (n=424), 0.037 on derain, 0.003 on denoise,
giving a nominal 0.21 dB MDE on dehaze. **That is a trap.** Applied between two seeds of the *same
arm*, the same test returns t = **+6.85** (S11-W24-KD s0 vs s1, dehaze) and t = **−11.73** (B0V3 s0
vs s1) — overwhelming "significance" for pure seed noise. It correctly measures "are these two
weight vectors different on these images"; it says nothing about whether the *treatment* is better.
Use it to compare seed-matched pairs (arm-A-seed-k vs arm-B-seed-k) and aggregate across k.

### 5. Sign fraction is a better companion statistic than the mean

The seed differences are broad, not outlier-driven — worst 10 % of images carry only ~30 % of total
|d| in every set, and the sign fraction moves with the effect (0.625 for the +0.56 dB dehaze seed
gap; 0.940 for B0V3's +0.51 derain gap). Report **median difference and fraction-of-images-improved**
alongside the mean. Had we done this for the derain specialist's +0.254 (one image at +10.83,
median −0.023), it would have failed instantly.

### 6. Do not quote our dehaze PSNR against the literature

`sots_clean` is 424 of 500 images (§8), and it is not a balanced haze-parameter factorial (§4),
while training excludes nothing and covers 3 beta values the test set never uses. Our dehaze
numbers are comparable to each other and to nothing else. `make_sots_clean.py` already says this;
it should be repeated on every table that carries a dehaze column.

### 7. Two cheap follow-ups the evidence actually supports

* **A global-mean loss term.** The residual's per-image mean is 57 % of its RMS on training crops
  and 33 % of training MSE. Adding `λ·|mean(pred) − mean(clean)|` per sample is ~3 lines, costs
  nothing, and directly attacks the term that carries 80 % of the seed variance. It is testable in
  one arm.
* **Train dehaze at a larger patch, or add a full-image global-statistics pass.** The model's
  global level is demonstrably field-of-view dependent (§6) and it only ever trains at 128 px.

---

## WHAT I COULD NOT VERIFY

1. **Whether `use_dcp_prior` contributes to the dehaze gradient magnitude — UNVERIFIED.** The DCP
   channel changes `intro` from a 4-channel to a 3-channel input convolution, so the trained
   weights cannot be loaded with it disabled. A disable-and-remeasure ablation requires a retrain,
   which was out of scope here. `use_strip_pool` I *can* exclude: ~0.0 % of gradient energy.
2. **My DC-matched gradient number for derain is invalid** (Charbonnier `eps` regime artefact,
   §7). The dehaze and denoise cells are unaffected.
3. **The dehaze train-vs-test PSNR gap is confounded and I am not quoting it as a generalisation
   gap.** Training crops score 36.81 dB and `sots_clean` 30.37, but the two differ in crop size
   (128 px scores 2.10 dB *worse* than full-image, §6) *and* in beta distribution (training includes
   0.04/0.06/0.1, the test set does not, §4). I did not disentangle them.
4. **All cross-seed statistics rest on n = 3 within two arms.** Every σ used here comes from
   S11-W24-KD and B0V3 and is transferred to everything else. That transfer is an assumption.
   The correlation r = −0.9905 is over 6 points.
5. **The SSIM recommendation is from 2 arms x 3 seeds.** It is the best evidence available but it
   is not a validated metric study.
6. **I did not check whether the live `S11-W32-KD` arm shows the same DC signature.** Reading a
   checkpoint that is being written concurrently was judged not worth the risk to a live run; the
   §2 conclusions come from six finished 90k checkpoints instead. The W32-vs-W24 iteration-matched
   deltas quoted in §"stop doing" are read from the two runs' `history.json` at matched iterations
   (3k–18k) and are in-training validation numbers, not re-scores.
7. **I did not touch qbits.** `S11-W24-KD-LONG` contributed nothing to this document.
8. **Clipping shifts the dehaze gain slightly and I am quoting the clipped convention.** All PSNR
   values use the locked `ADAIR_DEFAULT` convention, which clips both images to [0,1]; the
   offset/affine corrections are fitted on unclipped values and then scored through that clipping.
   I also computed `clip=False`. On derain and denoise the two agree to ≤0.007 dB everywhere. On
   dehaze they do not: set means differ by 0.028 dB (raw), **0.137 dB (offset)** and 0.048 dB
   (affine), with per-image differences up to 1.51 dB — an offset correction can push pixels past
   1.0, and clipping then recovers some of them for free. **The headline gain is therefore +2.18 dB
   unclipped and +2.29 dB clipped.** No conclusion changes, but the exact figure is
   convention-dependent and only on dehaze, which is itself another symptom of how close that task
   sits to the top of the range.
