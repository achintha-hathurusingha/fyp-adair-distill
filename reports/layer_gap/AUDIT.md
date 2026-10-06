# AdaIR ↔ student layer gap audit

## Protocol and sanity gate

The frozen AdaIR `all_in_one` checkpoint and four students were evaluated with the trainer's dataset builder. Student parameters came from checkpoint EMA, as in `rescore_all.py`; S54 is a 30k continuation of S48. The SOTS GT haze-score threshold ≤0.15 is provisional; it selects 91 of 424 images. All PSNRs are per-image means under `ADAIR_DEFAULT`.

| Model | Rain100L | BSD68 σ25 | Full SOTS | Gate |
|---|---:|---:|---:|---|
| S48 | 37.133943 | — | 30.293599 | PASS |
| teacher | 38.641244 | 31.456817 | 30.071875 | PASS |

## A1. Output gap budget

Negative ΔPSNR means the student trails AdaIR. Haze uses only the provisional clear-GT subset; all other sets are complete.

| Model | Rain100L | BSD σ15 | BSD σ25 | BSD σ50 | Clear-GT SOTS |
|---|---:|---:|---:|---:|---:|
| teacher | 38.641 | 34.117 | 31.457 | 28.187 | 33.193 |
| S48 | 37.134 | 33.791 | 31.152 | 27.908 | 32.300 |
| S47 | 37.243 | 33.797 | 31.156 | 27.908 | 32.123 |
| S11 | 36.224 | 33.795 | 31.157 | 27.923 | 32.781 |
| S54 | 37.097 | 33.812 | 31.171 | 27.923 | 33.053 |

| Student | Rain ΔPSNR | Rain extra low/mid/high error | Rain streak error share | σ25 ΔPSNR | σ25 extra low/mid/high | Clear-GT haze ΔPSNR | Haze DC error share |
|---|---:|---|---:|---:|---|---:|---:|
| S48 | -1.507 | 18.1% / 66.9% / 15.0% | 73.9% | -0.305 | 10.8% / 39.2% / 50.0% | -0.894 | 27.8% |
| S47 | -1.399 | 22.6% / 67.0% / 10.4% | 67.9% | -0.300 | 10.9% / 40.5% / 48.6% | -1.071 | 29.1% |
| S11 | -2.418 | 20.1% / 59.4% / 20.5% | 79.8% | -0.299 | 10.8% / 39.5% / 49.7% | -0.412 | 25.5% |
| S54 | -1.544 | 16.6% / 65.6% / 17.9% | 77.3% | -0.286 | 10.5% / 38.9% / 50.7% | -0.140 | 23.6% |

### Full radial error budget

| Student | Set | ΔPSNR | Student low/mid/high error | Teacher low/mid/high error | Signed Δ band energy, low/mid/high |
|---|---|---:|---|---|---|
| S48 | derain | -1.507 | 27.6%/56.1%/16.3% | 31.1%/52.1%/16.8% | +749/+2776/+622 |
| S48 | denoise15 | -0.326 | 6.1%/34.6%/59.3% | 5.8%/34.3%/59.8% | +95/+373/+499 |
| S48 | denoise25 | -0.305 | 7.3%/37.1%/55.7% | 7.0%/36.9%/56.0% | +182/+656/+838 |
| S48 | denoise50 | -0.279 | 10.0%/41.9%/48.1% | 9.7%/41.9%/48.4% | +481/+1337/+1373 |
| S48 | dehaze | -0.894 | 90.8%/5.5%/3.6% | 92.5%/4.4%/3.1% | +5580/+1037/+555 |
| S47 | derain | -1.399 | 28.1%/57.3%/14.5% | 31.1%/52.1%/16.8% | +1365/+4053/+627 |
| S47 | denoise15 | -0.319 | 6.1%/34.7%/59.2% | 5.8%/34.3%/59.8% | +93/+377/+471 |
| S47 | denoise25 | -0.300 | 7.3%/37.1%/55.6% | 7.0%/36.9%/56.0% | +179/+662/+795 |
| S47 | denoise50 | -0.279 | 10.0%/42.0%/48.0% | 9.7%/41.9%/48.4% | +486/+1377/+1345 |
| S47 | dehaze | -1.071 | 91.7%/5.0%/3.3% | 92.5%/4.4%/3.1% | +7509/+772/+391 |
| S11 | derain | -2.418 | 27.5%/54.5%/18.0% | 31.1%/52.1%/16.8% | +1094/+3237/+1118 |
| S11 | denoise15 | -0.322 | 6.1%/34.6%/59.3% | 5.8%/34.3%/59.8% | +94/+362/+495 |
| S11 | denoise25 | -0.299 | 7.3%/37.1%/55.7% | 7.0%/36.9%/56.0% | +177/+648/+815 |
| S11 | denoise50 | -0.264 | 10.0%/42.0%/48.0% | 9.7%/41.9%/48.4% | +488/+1303/+1264 |
| S11 | dehaze | -0.412 | 90.8%/5.5%/3.7% | 92.5%/4.4%/3.1% | -862/+621/+332 |
| S54 | derain | -1.544 | 28.0%/55.0%/17.0% | 31.1%/52.1%/16.8% | +508/+2010/+547 |
| S54 | denoise15 | -0.305 | 6.1%/34.6%/59.3% | 5.8%/34.3%/59.8% | +84/+347/+473 |
| S54 | denoise25 | -0.286 | 7.2%/37.0%/55.7% | 7.0%/36.9%/56.0% | +164/+609/+793 |
| S54 | denoise50 | -0.264 | 9.9%/41.9%/48.1% | 9.7%/41.9%/48.4% | +423/+1272/+1330 |
| S54 | dehaze | -0.140 | 89.7%/6.1%/4.2% | 92.5%/4.4%/3.1% | -6345/+621/+402 |

### Paired image uncertainty

| Student | Rain ΔPSNR 95% CI | σ25 ΔPSNR 95% CI | Clear-GT haze ΔPSNR 95% CI |
|---|---:|---:|---:|
| S48 | [-1.750, -1.203] | [-0.345, -0.268] | [-1.321, -0.469] |
| S47 | [-1.649, -1.072] | [-0.342, -0.263] | [-1.452, -0.699] |
| S11 | [-2.683, -2.089] | [-0.338, -0.263] | [-0.858, +0.045] |
| S54 | [-1.793, -1.237] | [-0.323, -0.251] | [-0.586, +0.310] |

Intervals use 10,000 paired image bootstrap resamples. Spectral band energies are summed over image pixels and colour channels, so their signed student−teacher differences weight large images more heavily than mean per-image PSNR. A negative value means the student has less total error energy in that band; S54's haze total is lower even though its mean PSNR is 0.140 dB lower. The compact percentage columns above are used only for rain and σ25, whose three signed differences are positive. Rain streak pixels are `max_RGB |input−GT| > 8/255`, dilated 3×3. Denoise texture is the top 30% of 7×7 local GT variance. Haze DC is the spatial mean error per colour channel; residual is the remainder.

### Region error

| Model | Rain streak MSE | Rain rest MSE | σ25 texture MSE | σ25 flat MSE | Haze DC / residual fraction |
|---|---:|---:|---:|---:|---:|
| teacher | 0.000545849 | 7.93871e-05 | 0.00131941 | 0.000595888 | 30.2% / 69.8% |
| S48 | 0.00070522 | 0.000132476 | 0.00143275 | 0.000623697 | 27.8% / 72.2% |
| S47 | 0.000728774 | 0.000183045 | 0.00143088 | 0.000622721 | 29.1% / 70.9% |
| S11 | 0.000826265 | 0.000111342 | 0.00143043 | 0.000623117 | 25.5% / 74.5% |
| S54 | 0.000685451 | 0.00010699 | 0.0014272 | 0.000621106 | 23.6% / 76.4% |

## A2–A3. Stage alignment, readout and activation

The complete 11×11 CKA matrices are in `cka_exact_*.json`: 40 centred 256×256 crops per task, teacher pooled or bilinearly enlarged to each student stage's resolution, then both pooled to 8×8 for 2,560 matched rows. Stage energy and probes are in `representations_*.json`. Ridge fits on the first 20 images and tests on the last 20. The `native_readout_*.json` pass uses 512 sampled rows per fitting image, then all native-resolution stage pixels on test images, following `diag_decoder.py`. Channel effective rank is the covariance participation ratio, averaged per image. `dec3` and `pre_ending` resolve to the same S48 tensor because no module separates the last gate from `ending`.

| S48 stage | Teacher level | Rain CKA | σ25 CKA | Haze CKA | Rain clean readout S/T | Rain degradation readout S/T | Rain rank S/T |
|---|---|---:|---:|---:|---:|---:|---:|
| intro | encoder_level1 | 0.916 | 0.941 | 0.912 | 26.3/25.9 | 26.4/25.9 | 1.7/1.7 |
| enc0 | encoder_level1 | 0.962 | 0.990 | 0.977 | 26.1/25.9 | 26.3/25.9 | 1.8/1.7 |
| enc1 | encoder_level2 | 0.880 | 0.963 | 0.869 | 26.9/25.2 | 28.4/28.6 | 2.6/2.8 |
| enc2 | encoder_level3 | 0.844 | 0.820 | 0.750 | 27.7/24.8 | 32.5/31.0 | 3.8/3.8 |
| enc3 | latent | 0.659 | 0.889 | 0.615 | 28.1/22.4 | 36.1/32.7 | 4.7/7.1 |
| middle | latent | 0.674 | 0.903 | 0.566 | 26.3/22.4 | 36.9/32.7 | 9.4/7.1 |
| dec0 | decoder_level3 | 0.420 | 0.727 | 0.627 | 16.7/20.6 | 32.8/31.3 | 6.7/5.3 |
| dec1 | decoder_level2 | 0.837 | 0.890 | 0.692 | 19.9/18.9 | 33.4/32.3 | 5.0/3.8 |
| dec2 | decoder_level1 | 0.755 | 0.809 | 0.892 | 19.5/20.3 | 34.0/34.9 | 3.4/3.4 |
| dec3 | refinement | 0.939 | 0.734 | 0.971 | 14.2/13.7 | 34.9/37.7 | 1.5/1.8 |
| pre_ending | refinement | 0.939 | 0.734 | 0.971 | 14.2/13.7 | 34.9/37.7 | 1.5/1.8 |

### Feature spectrum (Rain100L crops)

| S48 stage / AdaIR level | S48 low/mid/high | AdaIR low/mid/high | S48 energy / AdaIR energy |
|---|---|---|---:|
| intro / encoder_level1 | 83.0%/11.9%/5.1% | 91.7%/5.3%/3.1% | 0.0315 / 0.00553 |
| enc0 / encoder_level1 | 73.4%/16.3%/10.2% | 91.7%/5.3%/3.1% | 0.0185 / 0.00553 |
| enc1 / encoder_level2 | 59.1%/16.0%/24.9% | 60.1%/18.2%/21.7% | 0.106 / 0.0176 |
| enc2 / encoder_level3 | 60.3%/15.4%/24.3% | 50.7%/23.5%/25.9% | 0.921 / 0.268 |
| enc3 / latent | 55.9%/20.7%/23.4% | 41.2%/32.5%/26.3% | 4.1 / 9.46 |
| middle / latent | 18.7%/36.1%/45.2% | 41.2%/32.5%/26.3% | 8.43 / 9.46 |
| dec0 / decoder_level3 | 40.8%/26.3%/32.9% | 38.6%/31.6%/29.8% | 0.926 / 1.46 |
| dec1 / decoder_level2 | 62.9%/14.0%/23.1% | 56.7%/20.2%/23.1% | 1.12 / 0.0966 |
| dec2 / decoder_level1 | 51.6%/20.5%/27.9% | 51.3%/8.1%/40.6% | 0.695 / 0.00176 |
| dec3 / refinement | 44.0%/36.2%/19.8% | 24.1%/40.7%/35.2% | 0.0117 / 0.000331 |
| pre_ending / refinement | 44.0%/36.2%/19.8% | 24.1%/40.7%/35.2% | 0.0117 / 0.000331 |

The `energy_*.png` charts show mean squared activation and rank by stage. All tasks, students and teacher levels have native feature spectral fractions in the JSON. Raw activation energy depends on channel scale and is descriptive, not a direct capacity score.

![S48 derain CKA](cka_S48_derain.png)

![S48 derain native readouts](readout_derain.png)

![S48 derain feature energy](energy_derain.png)

![S48 derain feature spectral bands](spectral_derain.png)

## A4. Degradation knowledge

Five-fold image-level cross-validation on GAP features from 40 images per task (200 records: three noise sigmas, rain, haze). Classification reports accuracy (majority-task chance 0.60; three-sigma chance 0.33); regression reports R². Repeated BSD scenes across σ are split as separate records, so sigma accuracy should be read as a probe of accessible noise strength, not cross-scene generalisation.

| Stage | Task acc S/T | Sigma acc S/T | Rain fraction R² S/T | Haze A R² S/T | Haze β R² S/T |
|---|---:|---:|---:|---:|---:|
| intro | 0.89/0.98 | 0.74/1.00 | -0.08/-0.38 | -0.03/-0.05 | 0.17/0.48 |
| enc0 | 0.98/0.98 | 1.00/1.00 | -0.29/-0.38 | -0.12/-0.05 | 0.23/0.48 |
| enc1 | 0.99/1.00 | 1.00/1.00 | -0.02/0.04 | 0.16/0.38 | 0.38/0.48 |
| enc2 | 1.00/0.99 | 1.00/1.00 | 0.43/0.34 | 0.52/-0.41 | 0.41/0.23 |
| enc3 | 0.99/1.00 | 1.00/1.00 | 0.70/0.11 | 0.53/-0.86 | 0.49/0.13 |
| middle | 0.99/1.00 | 1.00/1.00 | 0.48/0.11 | -0.01/-0.86 | 0.31/0.13 |
| dec0 | 0.99/1.00 | 0.96/1.00 | 0.74/0.40 | -0.57/-0.54 | 0.02/-0.04 |
| dec1 | 1.00/1.00 | 0.97/0.97 | 0.73/0.81 | 0.76/0.36 | 0.67/0.46 |
| dec2 | 1.00/1.00 | 0.99/1.00 | 0.79/0.87 | 0.71/0.50 | 0.73/0.64 |
| dec3 | 0.99/1.00 | 0.97/1.00 | 0.85/0.92 | 0.69/0.61 | 0.60/0.53 |
| pre_ending | 0.99/1.00 | 0.97/1.00 | 0.85/0.92 | 0.69/0.61 | 0.60/0.53 |

| Student | Rain fraction R² enc3 / dec1 / dec3 | Task accuracy enc0 / dec3 | σ accuracy enc0 / dec3 |
|---|---:|---:|---:|
| S48 | 0.70 / 0.73 / 0.85 | 0.98 / 0.99 | 1.00 / 0.97 |
| S47 | 0.87 / 0.77 / 0.68 | 0.93 / 0.99 | 0.82 / 0.93 |
| S11 | 0.49 / 0.75 / 0.84 | 0.94 / 0.99 | 0.79 / 0.88 |
| S54 | 0.75 / 0.70 / 0.74 | 0.98 / 0.99 | 1.00 / 0.97 |

![S48 stage probes](probes_S48.png)

## A5. Teacher frequency-module self-dependence

Existing `reports/dehaze_dataset_comparison.md` shows the released frequency mask is empty. That does not make the whole trained `FreModule` an identity. The following one-at-a-time frozen-checkpoint bypasses compare with the same full Rain100L, BSD68 σ25 and 91 clear-GT SOTS baselines. `FreRefine` is replaced with low+high; full `fre*` modules pass through the decoder feature.

| Bypassed module | Rain ΔPSNR | σ25 ΔPSNR | Haze ΔPSNR |
|---|---:|---:|---:|
| fre1 | -17.773 | -2.638 | -19.439 |
| fre2 | -19.007 | -12.017 | -15.729 |
| fre3 | -28.473 | -22.331 | -22.465 |
| fre1.frequency_refine | +0.002 | +0.000 | +0.014 |
| fre2.frequency_refine | -0.052 | -0.001 | +0.057 |
| fre3.frequency_refine | -0.000 | +0.000 | -0.000 |

The `fre*` learned bypass scale (`para2`) averages 0.009–0.030, so replacing a module with unscaled `y` is a severe scale shift. A second ablation removes only its `out × para1` branch and retains `y × para2`:

| Scale-preserving bypass | Rain ΔPSNR | σ15 ΔPSNR | σ25 ΔPSNR | σ50 ΔPSNR | Haze ΔPSNR |
|---|---:|---:|---:|---:|---:|
| fre1: omit out × para1 | +0.002 | +0.000 | +0.000 | -0.000 | +0.008 |
| fre2: omit out × para1 | -0.061 | -0.002 | -0.001 | -0.004 | +0.071 |
| fre3: omit out × para1 | +0.000 | -0.000 | +0.000 | +0.000 | -0.000 |

A whole-module bypass changes both learned feature transforms and feature scale. Its large loss establishes dependence on that path but does not isolate FFT masking. The scale-preserving result isolates the learned auxiliary path more closely. The near-zero `FreRefine` effects are consistent with the prior empty-mask finding.

## B. Frozen-S48 teacher-feature injection

For each site, a zero-initialised 1×1 adapter alone was trained for 1,500 steps with AdamW 1e-3, batch 8 of 128-pixel real-mixture crops and Charbonnier loss. The map is enc0←encoder_level1, enc1←encoder_level2, enc2←encoder_level3, enc3←latent, middle←pool2(latent), dec0←pool2(decoder_level3), dec1←pool2(decoder_level2), dec2←pool2(decoder_level1), dec3←refinement; spatial resizing handles other shape differences. Its control has identical parameters and data, but receives teacher features rolled to a different image. At evaluation, the control receives the next image's feature, resized to the target shape. All S48 weights remain frozen. Gain is measured relative to the same baseline; the final column subtracts the control gain.

| Site | Teacher map | Rain matched/control/net | σ25 matched/control/net | Haze matched/control/net |
|---|---|---:|---:|---:|
| enc1 | encoder_level2 | -0.082/-0.043/-0.039 | -0.011/-0.017/+0.006 | +0.057/-0.124/+0.181 |
| enc3 | latent | -0.396/-0.585/+0.189 | -0.056/-0.130/+0.074 | -0.434/-1.763/+1.329 |
| middle | latent | -0.244/-0.319/+0.075 | -0.044/-0.064/+0.020 | -0.274/-0.342/+0.068 |
| dec1 | decoder_level2 | +0.066/-0.029/+0.095 | +0.010/-0.005/+0.015 | +0.065/+0.112/-0.047 |
| dec2 | decoder_level1 | +0.036/-0.025/+0.061 | +0.012/-0.001/+0.013 | +0.024/+0.039/-0.015 |
| dec3 | refinement | +0.139/-0.008/+0.147 | +0.034/-0.000/+0.035 | +0.029/+0.004/+0.025 |
| enc0 | encoder_level1 | -0.035/-0.025/-0.010 | -0.015/-0.025/+0.011 | -0.065/-0.149/+0.084 |
| enc2 | encoder_level3 | -0.257/-0.293/+0.036 | -0.035/-0.169/+0.134 | +0.106/-0.220/+0.326 |
| dec0 | decoder_level3 | -0.105/-0.095/-0.009 | -0.002/-0.010/+0.008 | -0.182/-0.117/-0.065 |

All three BSD68 noise levels were evaluated. Matched/control/net gains for the two additional levels:

| Site | σ15 | σ50 |
|---|---:|---:|
| enc1 | -0.020/-0.021/+0.001 | -0.008/-0.045/+0.037 |
| enc3 | -0.067/-0.139/+0.072 | -0.047/-0.159/+0.112 |
| middle | -0.060/-0.053/-0.007 | -0.036/-0.097/+0.062 |
| dec1 | +0.005/-0.006/+0.011 | +0.018/-0.005/+0.023 |
| dec2 | +0.009/-0.004/+0.012 | +0.009/-0.000/+0.009 |
| dec3 | +0.027/-0.001/+0.028 | +0.022/-0.000/+0.023 |
| enc0 | -0.017/-0.025/+0.008 | -0.009/-0.017/+0.008 |
| enc2 | -0.044/-0.204/+0.160 | -0.049/-0.197/+0.148 |
| dec0 | -0.008/-0.017/+0.010 | +0.002/-0.009/+0.010 |

![Injection gains across tasks](injection_gain.png)

![Rain100L injection gains](injection_rain.png)

### Where to focus

**Measurement.** Rain is the main actionable teacher gap: S48 trails by 1.507 dB (paired-image 95% CI −1.750 to −1.203) and 66.9% of its net extra error energy lies in the middle radial band. Its remaining rain error is concentrated on the streak mask. At σ25 it trails by 0.305 dB; 50.0% of its net extra error is high-frequency. S54 narrows the provisional clear-GT haze gap to 0.140 dB, while `TRACE_AND_PLAN_2026-10-04.md` F11 shows the teacher shares the real-haze failure. Synthetic haze should not drive the architecture ranking.

**Inference, ranked focus.** 1. Sites with both positive absolute rain gain and positive gain beyond control: dec3 (absolute +0.139, beyond control +0.147 dB), dec1 (absolute +0.066, beyond control +0.095 dB), dec2 (absolute +0.036, beyond control +0.061 dB). 2. Sites with image-specific teacher signal but no absolute rain gain: enc3 (absolute -0.396, beyond control +0.189 dB), middle (absolute -0.244, beyond control +0.075 dB), enc2 (absolute -0.257, beyond control +0.036 dB). 3. Unsupported by this adapter test: enc1 (absolute -0.082, beyond control -0.039 dB), enc0 (absolute -0.035, beyond control -0.010 dB), dec0 (absolute -0.105, beyond control -0.009 dB). Preserve denoise and inspect rain streak regions in any follow-up. Adapter gains show what a frozen student can use from teacher features, not what a deployable student block will learn on its own.

**Limits.** Phase B is one 1,500-step run per site with no seed replication or per-image confidence interval. Sites draw successive, different batches from the same seeded balanced training stream; the matched and control arms within each site see identical batches. The adapters train on 128 crops and are evaluated on full images, so a negative absolute gain can reflect crop-to-full-image mismatch. The training roll can change task as well as image within a balanced batch; evaluation donors remain within the same task. Feature probes use only 40 images per task. The provisional haze subset still needs manual GT adjudication.

Measured compute/runtime across saved stages: 60.4 min (excludes report rendering and any interrupted warm-up).

## Reviewer notes (Claude, 2026-10-06, after checking the JSONs)

1. **Injection numbers verified** against `injection_*.json` (matched gain / beyond-control gain, dB):
   - rain: dec3 +0.139 / +0.147, dec1 +0.066 / +0.095, dec2 +0.036 / +0.061;
   - every encoder site, the middle and dec0 are ≤ 0 absolute.
2. **The best injection recovers < 10 % of the 1.507 dB rain gap.** No single site, given the teacher's own
   features through a 1×1 adapter, closes much of it. With the student frozen, the gap is not "one missing
   feature map".
3. **The frozen-student injection is biased toward late sites.**
   - dec3 feeds the linear `ending` conv, so an adapter there can write a correction almost directly to the output.
   - At an encoder site the injected signal must survive every frozen block downstream.
   - So "dec3 > dec1 > enc*" partly measures distance to the output. It does not prove the encoder is fine.
4. **Use absolute gains, not control-subtracted ones, where the control collapses.** At enc3 and middle the
   mismatched-image control falls far below baseline (haze: enc3 matched −0.434, beyond control +1.329), which
   inflates control-subtracted numbers.
5. **The consistent story across A2–A4 and B.**
   - **Deep down the student holds *more* rain information than the teacher:**
     - rain-layer readout: enc3 36.1 vs 32.7 dB, middle 36.9 vs 32.7;
     - rain-fraction R²: enc3 0.70 vs 0.11.
   - **At full resolution it holds *less*:**
     - dec3 rain-layer readout 34.9 vs 37.7 dB;
     - rain-fraction R² at dec1–dec3: 0.73 / 0.79 / 0.85 vs 0.81 / 0.87 / 0.92.
   - **The rain information is lost on the way up the decoder.** That matches `reports/decoder_block/DIAGNOSIS.md`:
     D2 + D1 hold the streak error with 75k params (0.45 %).
6. **Teacher frequency modules.** The scale-preserving ablation puts their learned auxiliary branch at ≤ 0.07 dB
   on every task. Recreating AdaIR's frequency branch in the student is not supported by this evidence.
7. **Untested lever this points to: decoder feature KD** (training-only, zero NPU cost), e.g. dec3 ← refinement
   (same resolution) and dec1 ← decoder_level2 (pooled). `distill.enc_feat` currently accepts encoder stages only.

## Reviewer note (Claude, 2026-10-06, after checking the injection JSONs)

- **Phase B is biased toward late sites.** The student stays frozen downstream of each injection, so an early-site
  adapter can only help if the frozen later layers already know how to use the injected signal. Negative absolute
  gains at enc2/enc3/middle (with positive control-subtracted gains) therefore mean "information present but
  unusable without retraining downstream", not "nothing missing there". A fair test of early sites needs the
  downstream layers to train as well. Not run.
- **Size of the effect.** The best single-site gain (dec3, +0.14 dB rain) is about 10 % of the 1.51 dB rain gap.
  No single linear site carries the gap; it is distributed or nonlinear.
- **Degradation knowledge is not what the student lacks** (A4):
  - task identity and noise σ are linearly decodable at ~97–100 % from every S48 stage;
  - rain amount and haze airlight are decodable at least as well as from the teacher at the decoder stages.
  This is consistent with S14/S50/S51 failing: their conditioning blocks supplied information the student
  already had.
- **What it does lack:** at the full-resolution end the rain *degradation layer* is read out at 34.9 dB from S48
  vs 37.7 dB from the teacher (A2). With dec3 the best injection site and 66.9 % of the extra rain error in the
  mid band, the evidence points at full-resolution decoder capacity for streak removal. That agrees with
  `reports/decoder_block/DIAGNOSIS.md` (D2+D1 = 75k params but the largest ablation losses).
