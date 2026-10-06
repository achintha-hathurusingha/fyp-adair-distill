# S48 decoder diagnosis (90k, EMA weights as the evaluator uses; script diag_decoder.py, raw numbers diag_results.json)

Sets: BSD68 sigma 25 (68), Rain100L (100), SOTS-clean first 100. Baseline: 31.15 / 37.13 / 30.43 (derain matches the training log exactly).
Stage names: code decoders.0..3 = 1/8, 1/4, 1/2, full resolution (video D4, D3, D2, D1); channels 192, 96, 48, 24.

## 1. What each component contributes (dPSNR when made identity / bypassed; dn / dr / dh)
| component | dn | dr | dh |
|---|---:|---:|---:|
| D4 whole stage (decoders.0) | -0.53 | -3.28 | -1.00 |
| D3 whole stage (decoders.1) | -1.61 | -5.17 | -1.44 |
| D2 whole stage (decoders.2) | -3.59 | -10.65 | -5.53 |
| D1 whole stage (decoders.3) | -8.39 | -17.18 | -4.69 |
| skip 0 / 1 / 2 / 3 | -0.29/-3.07/-3.32/-10.50 | -1.17/-10.54/-9.98/-4.15 | -0.94/-3.93/-5.05/-2.64 |
| streak gate at D2 / D1 | -0.37 / -1.41 | -2.06 / -3.26 | -0.03 / -1.75 |
| dec_strip (after D4) / mid_strip | -0.01 / 0.00 | -0.01 / 0.00 | -0.06 / 0.00 |
| middle (12 blocks) | -1.26 | -1.42 | -2.16 |

## 2. Cost per decoder stage at 256x256 (Conv2d MACs)
| stage | params | MACs |
|---|---:|---:|
| D4 (ups.0 + decoders.0 + dec_strip) | 855,936 | 0.555 G |
| D3 | 209,088 | 0.543 G |
| D2 (+ streak gate) | 59,232 | 0.626 G |
| D1 (+ streak gate) | 15,936 | 0.676 G |
D2 + D1 = 75k params (0.45 % of 16.63 M) but the largest MACs and the largest ablation losses.

## 3. What the remaining error looks like
- Derain: error energy 31 % low / 53 % mid / 16 % high frequency (bands < 1/8, 1/8-1/2, > 1/2 Nyquist). Streak pixels (|input-gt| > 8/255, dilated)
  are 35 % of pixels but have 5.3x the MSE of the rest (7.05e-4 vs 1.32e-4) -> ~74 % of derain error energy sits on streak pixels: broad residual
  streak "ghosts" (mid frequency), not fine texture.
- Dehaze: 97.7 % of error energy is low frequency; dense-haze and light-haze pixels have the same MSE (1.41e-3 vs 1.46e-3) -> a global colour /
  brightness offset, not a haze-density problem.
- Denoise: 7.5 % low / 37 % mid / 55 % high.

## 4. Teacher-student gap (linear CKA; ridge readout PSNR of the clean image from the stage features, student vs teacher at the same resolution)
| student stage ~ teacher level | denoise CKA, readout S/T | derain | dehaze |
|---|---|---|---|
| D4 out ~ decoder_level3 | 0.57, 15.9 / 23.2 | 0.33, 16.2 / 21.2 | 0.34, 14.5 / 18.8 |
| D3 ~ decoder_level2 | 0.79, 24.0 / 20.4 | 0.67, 19.6 / 20.4 | 0.57, 20.8 / 21.1 |
| D2 ~ decoder_level1 | 0.64, 21.1 / 29.7 | 0.74, 19.0 / 21.6 | 0.92, 24.9 / 29.0 |
| D1 ~ refinement | 0.77, 15.1 / 16.7 | 0.87, 13.6 / 13.0 | 0.84, 20.6 / 22.5 |
(teacher levels run at 2x the student's resolution and are pooled to it.)
Effective receptive field: r90 ~ 114-127 px on 256 crops for all student levels (near-global already): receptive field is not the bottleneck.

## 5. Where a new block should go (director's reading, to be challenged by the design step)
1. D2 and D1 (1/2 and full resolution): they do most of the work, hold the streak-pixel error, and are capacity-starved (75k params) because every
   extra channel there costs full-resolution MACs.
2. Dehaze needs a *global* low-frequency correction, not more local capacity.
3. Both strip-pooling gates contribute ~0 dB at 90k: their budget can be reclaimed.
4. Do not hurt denoise (55 % high-frequency error, ties the teacher closely).
