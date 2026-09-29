# Where the residual degradation remains: results of diagnostics D1–D4

2026-09-26. Plan: [`lit_review.md`](lit_review.md) §6. Script: `scripts/residual_diagnostics.py`. All tables: [`diagnostics_summary.md`](diagnostics_summary.md). Per-image data: `diagnostics.json`.

## Setup
- **Models:** AdaIR all-in-one teacher; S11-W24-KD seeds 0/1/2 (raw final weights). On derain only, also S21-DLW (derain loss weight 4) and S22-DR1T (derain-only student).
- **Test sets:** full leak-free sets. BSD68 at σ = 25 (68 images), Rain100L (100), SOTS-clean (424).
- **Hardware:** devon GPU, hard-capped at 3.5 GB; 62 of 1,696 large-image forwards fell back to CPU.

**Gate passed exactly.** Every model reproduces its recorded clean score to 4 decimals:
- teacher: denoise 31.4568, derain 38.6412, dehaze 30.0719
- S11 seed 0: 31.1580 / 36.2222 / 30.3717
- seeds 1 and 2: derain 36.0584 / 36.1418, dehaze 29.8106 / 29.8130

Our MSE-PSNR equals the harness PSNR on every image, so every decomposition below splits exactly the quantity the benchmark scores.

**How to read "dB if matched".** It is the mean PSNR gain if the student's error in that part (band, region or stratum) were replaced by the teacher's. It is exact per part, but values do not add across parts. Seed SD is taken over the 3 student seeds.

---

## Derain: gap 2.500 dB (seed SD 0.082)

| Question | Answer | Numbers |
|---|---|---|
| **Where in the image?** (D1) | **on the rain, not the background** | rain > 8/255, dilated 1 px (34.8 % of pixels): **+1.96 to +2.05 dB** if matched. Rain-free rest (65 %): +0.24 to +0.32. Streak cores > 24/255 (7.8 % of pixels): +0.95 to +1.07 |
| **What scale?** (D2) | 2–16 px; no veil | L1 (2 px) +0.48, L2 (4 px) +0.51, L3 (8 px) +0.40, L4 (16 px) +0.24, coarser +0.22. Global gain + offset is worth only 0.06 dB |
| **What orientation?** (D2) | **vertical structure**, the streak direction | V holds 67 % of the excess, **+1.29 dB** if matched. H +0.27, diagonal +0.21 |
| **What content?** (D3) | textured regions | textured tercile: 80 % of excess, **+1.68 dB**. Flat: 0.6 % |
| **What kind of error?** (D2 regression, D4) | mostly *not* leftover rain | student leaves 7 % of the rain intensity on streak cores (teacher 4 %). But rain-proportional error explains only 6–31 % of error energy per band, and only 6–15 % in the vertical bands that dominate. The student erases about 2× more real vertical texture than the teacher (β ≈ −0.03 to −0.06 vs −0.01 to −0.03). SSIM deficit is structural (s 0.977 vs 0.985; l, c ≈ 1) |

**Why.** Same metric, rain-region gap (dilated mask) vs background gap:

| Model | Rain-region gap | Background gap |
|---|---:|---:|
| S11-W24-KD | 1.96–2.05 | 0.24–0.32 |
| S21-DLW (loss weight 4) | 1.59 | 0.21 |
| S22-DR1T (derain only) | **0.70** | 0.24 |

**Reading:**
- The derain gap is the student failing to separate near-vertical rain streaks from vertical texture in textured regions. It both under-removes rain and gets the texture under and around streaks wrong.
- Task interference costs almost exactly this rain-region performance: removing the other tasks cuts the rain-region gap from ~2.0 to 0.7 dB. The rain-free background is near teacher level in every model.
- This rejects two earlier explanations:
  - a low-frequency accumulation veil (none exists in Rain100L, and none shows in the residual)
  - background over-fitting as the main multi-task gap (only ~0.25 dB)

## Denoise: gap 0.312 dB (seed SD 0.012)
- **Scale:** fine. L1 (2 px) holds 50 % of the excess (+0.14 dB), L2 +0.08, L3 +0.04.
- **Orientation:** isotropic; H and V are equal.
- **Content:** textured tercile holds 67 % (+0.22 dB); flat only 9 % (+0.03).
- **Error type:** the student leaves slightly more noise at every scale and smooths fine texture slightly more (β at L1/L2 more negative than the teacher's).
- **Reading:** a small, very stable capacity-type deficit in fine texture.

## Dehaze: PSNR gap 0.073 dB (seed SD 0.323), tied
- **The veil.** For both models, 95–96 % of the error energy is at ≥ 16 px, and a per-image gain + offset is worth 3.2–3.3 dB.
  - **All the seed-to-seed noise lives there**: the coarse band's "dB if matched" is −0.06 ± 0.32.
  - After removing the gain + offset, 88–90 % is still coarse (a spatially varying veil). There the student equals the teacher (+0.00 ± 0.20).
- **The real deficit is fine detail.** L1–L4 (2–16 px) together give about **+0.09 dB**, reproducible to SD ≤ 0.003 per band.
  - It is haze-attenuated fine contrast not fully restored: R² 0.35–0.76, and the student leaves more of it than the teacher. For haze, d and g are nearly collinear at fine scales, so only their combined effect is interpretable.
  - It is largest in dense haze: that is the only stratum where the student is behind after veil removal (+0.07 dB).
- **SSIM** shows the same thing: the student's deficit is structure (s 0.992 vs 0.994; c·s 0.989 vs 0.992), while luminance is equal.
- **Reading:** dehaze PSNR differences between runs are coarse-brightness noise. The student's reproducible deficit is a small fine-detail contrast loss, visible in SSIM.

---

## S13-DW: the derain sampling weight, tested against the diagnosis

S13-DW is S11's recipe with derain's batch share raised from ⅓ to ½ (sampler weight 2.0). It is paired against S11-s0: same seed 0, identical otherwise. Its recorded clean scores reproduce exactly (derain 36.569, dehaze 29.564).

Each cell below is the dB S11-s0 would gain if its error in that part were S13-DW's.

| Task | PSNR change | Where it lands |
|---|---:|---|
| derain | **+0.347** | **all in the rain region** (+0.350; rest of image −0.000). Mostly vertical structure (V +0.20, H +0.05, D +0.04), spread over 2–16 px (L1 +0.09, L2 +0.09, L3 +0.07, L4 +0.04, coarser +0.04). SSIM 0.9753 vs 0.9733 |
| denoise | −0.031 | fine texture (L1 −0.014, L2 −0.011): small but ~2.5× the denoise seed SD |
| dehaze | **−0.808** | almost all coarse (≥ 16 px: −0.79), the band that carries ±0.32 dB of seed noise. After veil removal still −0.30 (coarse −0.26 plus fine detail −0.06 in total, the latter well above its seed SD). SSIM 0.9722 vs 0.9749 |

**Reading:**
- Raising derain's sampling share improves exactly the residual the diagnostics located: rain regions, vertical detail, 2–16 px. It recovers ~0.35 of the ~2.0 dB rain-region gap.
- It pays for this mainly in dehaze's coarse haze estimate, plus small real fine-detail losses on dehaze and denoise. One seed cannot settle the size of the coarse dehaze cost, because that band is where dehaze seed noise lives.
- This motivates a loss-side version: add gradient to the same subbands on derain samples, *without* taking batch share from dehaze. That is the S47 arm.

## What this implies (ties to `lit_review.md` §5)
1. **Derain, the only large gap:** target the rain regions, not frequency bands or veils.
   - Candidates:
     - rain-mask or uncertainty up-weighted loss (UDL-style, up-weight only)
     - task balancing that restores derain's gradient share (TUR / gap-keyed sampling)
     - more examples of vertical texture with and without rain: additive, orientation-diverse rain on textured backgrounds
   - All are training-only, so deployment cost is zero.
   - Consistent with this, the low-frequency loss (S19) and brightness loss (S26) were negative, and so were the frequency blocks.
2. **Dehaze:** stop judging on PSNR differences below ~0.6 dB. Report veil-removed PSNR and SSIM alongside. The real target is ~0.1 dB of fine detail in dense haze.
3. **Denoise:** a small fine-texture capacity gap; no action indicated.
4. **Evaluation:** make the rain-region / background split and the veil-removed dehaze score standing metrics for every new arm (the script does both in ~20 min on a 3.5 GB GPU budget).
