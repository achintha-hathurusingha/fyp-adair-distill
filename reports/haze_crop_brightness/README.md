# Why crops hurt dehazing, and why haze outputs are too dark

2026-10-05. Inference-only diagnostics on the final 90k EMA checkpoints of
**S11-W24-KD** and **S48-ENCKD** (and the AdaIR teacher), on all 500 SOTS-outdoor
images: the 424 leak-free validation images, plus 76 images that turned out to be
**pixel-identical copies of OTS training images** (same scene, same airlight, same
haze level). Nothing was trained or changed.

Scripts: `diag.py` (crop mechanism, seen/unseen scenes, brightness scaling),
`diag_thumb.py` (thumbnail statistics for tiles), `diag_teacher.py` (AdaIR).
Results: `results*.jsonl`, `summary.md`, `summary.json`.

## 1. The crop effect travels through the network's whole-image averages

S11 computes **whole-image averages** in 40 places: the channel attention (SCA) of
all 36 NAFNet blocks plus 2 streak gates take a per-channel mean over the entire
feature map, and 2 strip-pooling gates take full-row and full-column means. A crop
changes every one of those averages.

Test: score the same central 128x128 region (16-aligned) while changing only the
input, and **transplant** the averages: run the crop, but replace each average with
the value the same network computed on the full image.

| S11, 424 unseen validation images | PSNR | darker than target (/255) |
|---|---:|---:|
| full image | 31.33 | +5.5 |
| 256 crop | 30.72 | +7.3 |
| 256 crop + full-image averages | **31.31** | +5.6 |
| 128 crop | 29.23 | +8.1 |
| 128 crop + full-image averages | 30.86 | +5.8 |
| 128 crop + full-image channel means only | 30.34 | +6.8 |
| 128 crop, mirror-padded to 256 (no border effect) | 29.30 | +7.0 |
| full image + the 128 crop's channel means | 29.94 | +7.0 |

- Transplanting the averages recovers **97% of the 256-crop loss** and **78% of the
  128-crop loss**. S48 is the same (98% / 79%). All validation deltas have
  scene-bootstrap 95% intervals that exclude zero (`summary.md`).
- Doing the reverse (full image, but the 128 crop's channel means) reproduces
  **two-thirds of the 128-crop loss** on its own.
- Mirror-padding recovers ~0%: **border/padding artifacts are not the cause**.
  The ~20% left at 128 is genuine local context.

So the averages are where the network keeps its **scene-level estimate of how much
haze and how bright the airlight is**. A crop gives it a different estimate, so it
dehazes with the wrong strength and the output comes out darker.

On the 76 training copies the 256 crop is instead **+1.0 dB better** than the full
image; transplanting full-image averages takes that gain away. The network
recognises its training scenes best from averages computed over regions similar to
its 128-pixel training crops.

**Thumbnail shortcut fails.** Giving a 256 tile the channel means from a 256x256
downscaled copy of the whole photo makes it *worse* (S11 30.13 vs 30.72 dB): the
averages depend on image scale. A tile-consistent deployment needs training, not an
inference trick.

## 2. Unseen scenes are dark because the model memorised its training scenes

OTS has 72,135 hazy images but only **2,061 clean scenes**, each seen 35 times with
the same target.

Controlled test: apply **identical homogeneous haze** `I = J*t + A*(1-t)` to clean
targets of 75 scenes that are in OTS training and 417 that are not.

| model | scenes | t=0.5, A=0.9 | t=0.7, A=0.8 | t=0.6, A=1.0 |
|---|---|---:|---:|---:|
| S11 | seen (75) | 33.47 dB (+2.3) | 34.01 (+4.2) | 33.83 (+2.8) |
| S11 | unseen (417) | 28.67 (+6.5) | 30.08 (+7.5) | 29.18 (+5.8) |
| S48 | seen (75) | 33.21 (+2.5) | 33.83 (+4.3) | 34.85 (+1.1) |
| S48 | unseen (417) | 28.90 (+6.4) | 30.14 (+7.7) | 30.03 (+4.6) |

**About 4.5 dB better on scenes it trained on, under the same haze**, and much less
dark. The seen scenes are not easier: their hazy inputs are slightly *harder*
(input PSNR 11.96 vs 12.30 dB, darker scenes). On the real SOTS images the same
split shows: S11 34.49 dB / 0.5/255 dark on the training copies vs 30.42 dB /
4.9/255 dark on unseen scenes.

## 3. On unseen scenes the model leans on a fixed, bright airlight

- **Brightness scaling fails.** Multiplying the hazy input by 0.8 is physically the
  same scene with clean `0.8*J` and airlight `0.8*A`, so the output should scale by
  0.8. S11's output scales by **0.74** and ends **11.0/255 too dark** instead of
  3.9 (S48: 0.75, 10.8). PSNR against the scaled target drops 3.7 dB.
- **Darkness tracks the true airlight** (S11, unseen): A=0.8 -> +7.5/255,
  A=0.85 -> +3.8, A=0.9 -> +4.4, A=0.95 -> +4.2, A=1.0 -> +3.0 (S48: +8.2 ... +2.6).
  Scenes with the darkest airlight are over-corrected the most; thicker haze is
  slightly darker too (beta 0.08 -> +3.8, beta 0.2 -> +5.4). On the training copies
  every airlight level is within about 2/255.
- A global affine fit `output = a*input + b` shows S11 subtracting more airlight
  than the target needs (median b = -0.432 vs -0.392).

Training airlight is always 0.8-1.0, so the model learned "airlight is bright"
instead of estimating it from the image.

## 4. The teacher has the same problem

AdaIR (also trained on OTS), same tests on a subset (`summary_extra.md`):

| AdaIR teacher | PSNR | darker than target (/255) |
|---|---:|---:|
| SOTS, unseen scenes (100 random) | 29.97 | +6.9 |
| SOTS, training copies (76) | **36.59** | +0.8 |
| homogeneous haze t=0.6, A=1.0, unseen (100) | 29.56 | +5.0 |
| homogeneous haze t=0.6, A=1.0, seen (75) | **34.55** | +1.1 |

Input x0.8: output scales by 0.77 (ideal 0.80), 9.7/255 too dark instead of 5.5.
The teacher memorised OTS scenes even more (6.6 dB gap on real SOTS) and has the
same bright-airlight prior. **The cause is the OTS training data** (2,061 scenes,
airlight always 0.8-1.0), shared by teacher and students, not our distillation.
Distilling AdaIR's haze outputs passes the same prior on but did not create it.

## 4b. S41 and its dehaze-specialist teacher

S41 = S11 with AdaIR's **dehaze specialist** (`adair-single-dehaze.ckpt`) as the
haze response target. Like-for-like (same 100 unseen SOTS images, same 76 training
copies, same 100 unseen scenes under identical haze t=0.6/A=1.0):

| model | SOTS unseen | dark | SOTS training copies | identical haze, unseen | seen | gap | x0.8 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| S11 | 30.64 | +4.8 | 34.49 | 29.86 | 33.83 | 4.0 | 0.74 |
| S48 | 30.20 | +5.1 | 34.57 | 30.64 | 34.85 | 4.2 | 0.74 |
| **S41** | **30.97** | **+3.6** | 34.54 | **31.04** | 34.32 | **3.3** | 0.73 |
| AdaIR all-in-one (S11/S48 haze teacher) | 29.97 | +6.9 | 36.59 | 29.56 | 34.55 | 5.0 | 0.77 |
| AdaIR dehaze specialist (S41 haze teacher) | 31.09 | +2.4 | 34.38 | **32.20** | 33.67 | **1.5** | 0.72 |

- The all-in-one teacher memorised OTS the most (best on training copies, worst on
  unseen scenes). The specialist generalises far better and is nearly unbiased in
  brightness on new scenes. It trained much less on the same images (50 vs 150
  epochs, stopped at 21% of its schedule; `cvpr2027/evidence/specialist_exposure_audit.md`),
  which plausibly limited memorisation.
- S41 inherits part of that: best student on unseen haze, least dark, smallest gap.
  It still trails its teacher by ~1.2 dB on unseen haze.
- Every model, including the specialist, fails the x0.8 scaling test, so the bright
  airlight assumption comes from the data's narrow airlight range, not the teacher.
- S41's crop mechanism is the same (averages explain 97% / 79% of the 256 / 128 loss).

## 4c. S54 (256 crops + dehaze specialist, S48 continuation), final 30k, seed 0

Same tests (`results_s54.jsonl`, `summary_s54.md`, `results_real_haze.jsonl`):

| model | SOTS unseen, full frame (dark /255) | 256 input vs full | 128 input vs full | identical haze: unseen / seen (gap) | x0.8 ratio | O-HAZE | NH-HAZE |
|---|---:|---:|---:|---:|---:|---:|---:|
| S11 | 30.42 (+4.9) | -0.60 | -2.09 | 29.18 / 33.83 (4.66) | 0.74 | 16.31 | 12.17 |
| S48 | 30.29 (+5.1) | -0.49 | -1.64 | 30.03 / 34.85 (4.82) | 0.75 | 16.45 | 12.21 |
| S41 | 30.91 (+3.7) | -0.45 | -1.91 | 30.53 / 34.32 (3.79) | 0.74 | 16.15 | 12.10 |
| **S54** | **31.34 (+3.6)** | **-0.15** | -1.93 | **30.68** / 34.68 (4.00) | 0.75 | 16.38 | 12.16 |
| S53 (256 crops only) | 30.74 (+5.3) | -0.26 | -1.71 | 29.39 / 34.34 (4.95) | 0.76 | 16.54 | 12.22 |
| S56 (new hazy scenes) | 29.22 (+6.3) | -0.26 | -1.36 | 29.13 / 34.82 (5.69) | 0.74 | **16.61** | **12.34** |
| AdaIR teacher | 29.97* | | | 29.56 / 34.55 (4.99)* | 0.77* | 16.22 | 12.15 |

(*AdaIR on the 100-image subset, `summary_extra.md`.) S53/S56: `summary_s53_s56.md`.
S54's haze gain over S53 (+0.60, smaller gap, less dark) is the specialist teacher;
256 crops alone mainly halve the 256-input penalty. S56's new scenes made SOTS haze
worse and the seen/unseen gap LARGER (5.69): unseen scenes did not improve, seen ones
did; only real haze moved, slightly (+0.16 / +0.13 dB over S48).

(256/128 columns: same central 128x128 region, crop input minus full-image input.)

- Best student on unseen synthetic haze, and at the NPU's 256x256 input the gap to
  full-image inference shrank from ~0.5 to 0.15 dB: training on 256 crops fixed most of
  the crop sensitivity at the deployment size (128 inputs unchanged, as expected).
- NOT fixed: brightness scaling (0.75 for every model), the seen/unseen gap (4.0 dB),
  and real haze. On O-HAZE / NH-HAZE every student is ~16.2-16.5 / ~12.1-12.2 dB and
  16-20/255 too BRIGHT (real haze under-removed) - a different failure from the
  synthetic-haze darkness, untouched by any recipe so far.

## 5. What to do

1. **Exposure/airlight augmentation for haze (no inference cost).** Multiply the
   hazy input *and* the clean target by one random gain (e.g. 0.5-1.0, plus a
   small per-channel tint). That is physically exact: the same scene and haze
   under a different exposure/airlight. It removes the "bright airlight" shortcut
   and makes each scene appear in many brightness versions, which is harder to
   memorise. Distillation: compute the teacher on the unscaled input and scale its
   output by the same gain; mask feature KD for those samples (the trainer already
   supports per-sample KD masks).
2. **Larger haze crops (256).** The network's haze estimator lives in its
   whole-image averages, and those were trained on 128x128 crops. 256 crops give
   4x more context and match the 256x256 NPU input.
3. **More scenes.** Synthesize haze on new clean images (e.g. the 4,744 WED images
   already in the denoise set, with a monocular depth model). This attacks
   memorization directly and should help real haze (O-HAZE/NH-HAZE are 16 / 12 dB).
4. **Airlight supervision (training only).** OTS filenames carry A and beta; a small
   head on the pooled features can be taught to predict them, then dropped.
5. **Tile-consistent deployment (later).** A learned global branch that produces
   the averages from a thumbnail, trained with (tile, thumbnail) pairs.

Judge every fix on unseen scenes: SOTS validation, the seen/unseen homogeneous gap,
the x0.8 scaling ratio, crop sensitivity, O-HAZE/NH-HAZE, with rain/noise guards
and a matched continuation control.
