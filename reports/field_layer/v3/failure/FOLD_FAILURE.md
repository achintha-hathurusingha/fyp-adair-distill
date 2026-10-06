# FOLD-NAF: where it failed (2026-09-30)

FOLD-NAF (FOLD-Net macro + S11 NAFBlock, `configs/train/fold_naf.yaml`, qbits) was stopped at 39k. The
pre-registered kill rule (dehaze < 28.10 at 18k) fired at 18k (27.32); it ran on unattended overnight.
S11-FL (arm B, its control) was stopped at 69k by the same decision. Checkpoints kept on qbits:
`/var/tmp/minura/fyp-fold/runs/qbits/FOLD-NAF/*/last.pth` (39k), `/var/tmp/minura/fyp-flb/runs/qbits/S11-FL/*/last.pth` (69k).

## 1. It fails on dehaze only, and it is a plateau, not instability

FOLD-NAF − S11-FL at matched iterations (validation, dn / dr / dh):

| it | 3k | 6k | 9k | 12k | 18k | 24k | 30k | 39k |
|---|---|---|---|---|---|---|---|---|
| denoise | +1.32 | +0.24 | −0.05 | −0.06 | −0.08 | −0.08 | −0.07 | −0.05 |
| derain | +0.47 | +0.28 | −0.14 | −0.18 | −0.31 | −0.35 | −0.34 | −0.25 |
| **dehaze** | −0.03 | +0.03 | −0.49 | −0.47 | **−0.96** | −1.11 | −1.30 | **−1.15** |

Dehaze stops improving after 12k (27.3–27.8) while S11-FL climbs to 28.8. No instability: clamp engagement 0 %
throughout (S11-FL ~30 %), no non-finite steps, grad norm 0.15–0.2.

## 2. The field+layer head itself costs dehaze (also in arm B)

S11-FL (S11 body + FL-V1 head) − S11-W24-KD (same body, direct head), matched iterations:

| it | 12k | 24k | 39k | 60k | 69k |
|---|---|---|---|---|---|
| dn / dr / **dh** | +0.26 / +0.95 / **−0.09** | +0.19 / +0.73 / **−0.52** | +0.13 / +0.51 / **−0.22** | +0.10 / +0.34 / **−0.71** | +0.09 / +0.32 / **−0.52** |

The layer path pays off on derain (and slightly denoise), shrinking with training. The field path, which carries
100 % of the dehaze output, is worse than a direct head at every step. FOLD then lost a further ~1.15 dB.

## 3. Checkpoint diagnostics (CPU, 85 full-size SOTS-clean images; `diag.py`, output `diag_output.txt`)

| | FOLD-NAF @39k | S11-FL @69k | S11 @90k |
|---|---|---|---|
| PSNR | 27.03 | 30.41 | 31.24 |
| error in the field (1/16 low-pass) band | 95 % | 95 % | 94 % |
| brightness bias mean(Ĵ − J) | **−0.036** | −0.015 | −0.015 |
| PSNR gain from a per-image per-channel DC fix | **+3.17** | +2.37 | +2.18 |
| PSNR gain from a per-image per-channel affine fix | +4.10 | +3.55 | +3.04 |
| field-only / layer-only PSNR | 27.10 / 16.11 | 30.14 / 16.06 | — |
| mean field gain ā (GT-derived target 1.39) | 1.47 (+10 %) | 1.35 | — |
| field at a_max / d saturated | 0 % / 0 % | — | — |
| drop when the global gain/offset head is zeroed | **0.07 dB** | — | — |
| noise: field gain ā / PSNR | 0.94 / 29.16 | 0.80 / 29.37 | — / 29.33 |
| rain: PSNR | 35.90 | 36.59 | 36.40 |

Reading:
- The layer is idle on haze (as designed); the field is the whole dehaze output and its error is a per-image
  brightness/contrast error (too dark, over-amplified), 2.4× S11-FL's.
- **The global token, added for exactly this error, is unused** (0.07 dB). A constant offset is already representable
  by the local field, so extra capacity was never the limit; the model cannot *estimate* the right per-image level.
- The band-limited gain gradient did what it was built for (noise gain 0.80 → 0.94, no shrinkage) but bought nothing:
  denoise PSNR is lower.
- Ruled out: instability, field saturation, gain range, low-frequency leak into the layer, high-frequency error.

## 4. Part of the darkening is a train-crop vs full-image mismatch (`diag2.py`, output `diag2_output.txt`)

39 SOTS test images, same pixels, whole image in one forward vs 128×128 tiles (the training patch size):

| | full | tiled-128 | gain from the whole image |
|---|---|---|---|
| FOLD-NAF | 26.09, bias −0.040 | 25.68, bias −0.026 | **+0.41** |
| S11-FL | 29.32, bias −0.022 | 27.80, bias −0.021 | +1.52 |
| S11 | 30.06, bias −0.021 | 28.10, bias −0.023 | +1.96 |

On 40 RESIDE-OTS training images every model is unbiased (FOLD −0.005, S11-FL +0.004, S11 0.000).
- At the training patch size FOLD's brightness is normal; only at full resolution does it get darker (−0.014 more),
  while the others do not move. FOLD's new global operators (GAP + **GMP** token, strip pooling inside the field) are
  its only extent-dependent parts; a global max grows with image size.
- FOLD barely uses full-image context (+0.4 dB vs +1.5–2.0). S11's context operators — full-resolution dark-channel
  input channel at the stem and strip pooling in the body — are absent from the FOLD body; its replacement context
  lives only at 1/16 inside the field.

## 5. Not established

- Body vs head inside FOLD: FOLD-NAF differs from S11-FL in both (NAF body without priors, and the new head).
  §4 points at the body's missing context plus the GMP token, but no single-variable run separates them.
- The per-path targets: the plateau began at 9–12k while they were still active (weight 0.5 → 0 by 20k); dehaze did
  not recover after 20k. No evidence either way.
- All numbers are seed 0; the S11 dehaze seed spread is 0.56 dB at 90k.
- Teacher brightness bias on the same images: see §6.

## 6. Teacher check (`diag3.py`, output `diag3_output.txt`)

The AdaIR teacher on the same 39 SOTS images (cropped to a multiple of 16): PSNR 29.42, **bias −0.029**.
- The teacher itself is too dark on SOTS-clean. Response KD (weight 1.0) pulls every student toward it; the GT term
  pulls back: S11 and S11-FL settle at −0.021 / −0.022, between the truth (0) and the teacher.
- FOLD-NAF (−0.040) is darker than the teacher: its extra darkening is its own, not inherited.
- Candidate mechanism (hypothesis, untested): FOLD's per-path targets (`fl_targets`) are built from the TEACHER output
  and train the field specifically, so from 0 to 20k the field got a second, field-only pull toward the teacher's
  dark level, on top of response KD. The dehaze plateau began at 9–12k, inside that window.

## 7. What to keep, drop and change (evidence-mapped)

| | evidence | verdict |
|---|---|---|
| layer path + exact high-pass projector | S11-FL derain +0.3 … +0.95 over S11 at matched steps | keep |
| S11 body context: full-res dark-channel input, body strip pooling | +1.5–2.0 dB from full-image context vs +0.4 for FOLD's body | keep (restore) |
| packed compose, a−1 INT8 trick | NPU cost; no quality signal | keep |
| global gain/offset head (GAP+GMP) | 0.07 dB when removed; GMP is size-dependent | drop GMP; drop the head |
| band-limited gain gradient | stops noise shrinkage, no PSNR gain | drop (or ablate) |
| per-path targets from the teacher | inherit the teacher's −0.029 bias into the field (hypothesis) | drop, or build from GT |
| field reads only the 1/16 bottleneck | the direct head, which wins dehaze at every step, reads full-res decoder features | **change: late field readout** |
