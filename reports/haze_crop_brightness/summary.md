## A. Same 16-aligned central 128x128 region, PSNR (dark = mean darker-than-target, /255)

| model | group | n | full | c256 | c256_T | c128 | c128_T | c128_Tpool | c128_Tstrip | c128_reflect | full_Tc128pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S11 | val424 | 424 | 31.328 (+5.5) | 30.723 (+7.3) | 31.311 (+5.6) | 29.234 (+8.1) | 30.864 (+5.8) | 30.343 (+6.8) | 29.210 (+8.3) | 29.297 (+7.0) | 29.940 (+7.0) |
| S11 | copy76 | 76 | 35.711 (-0.4) | 36.708 (+0.1) | 35.709 (-0.4) | 35.791 (+0.5) | 35.360 (-0.3) | 35.594 (+0.2) | 35.848 (+0.6) | 35.627 (-0.2) | 35.605 (-0.2) |
| S48 | val424 | 424 | 30.697 (+6.4) | 30.207 (+7.9) | 30.689 (+6.4) | 29.059 (+8.0) | 30.353 (+6.5) | 29.918 (+7.3) | 29.024 (+8.1) | 29.041 (+7.5) | 29.656 (+6.9) |
| S48 | copy76 | 76 | 35.657 (+0.1) | 36.448 (+0.5) | 35.653 (+0.1) | 35.322 (+0.8) | 35.134 (+0.1) | 35.300 (+0.6) | 35.321 (+0.9) | 35.174 (+0.4) | 35.731 (+0.2) |

## A. Deltas vs full image (dB, scene-bootstrap 95% CI)

- **S11/val424**: c256 -0.605 [-0.900,-0.331]; c256_T -0.017 [-0.023,-0.011]; c128 -2.094 [-2.475,-1.698]; c128_T -0.464 [-0.545,-0.378]; c128_Tpool -0.985 [-1.136,-0.827]; c128_Tstrip -2.118 [-2.499,-1.723]; c128_reflect -2.030 [-2.412,-1.641]; full_Tc128pool -1.388 [-1.739,-1.019]
  - share of the 128 loss recovered: c128_T 78%, c128_Tpool 53%, c128_Tstrip -1%, c128_reflect 3%; share of the 256 loss recovered by c256_T: 97%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = -0.010
  - global affine fit vs input (median): pred a=1.452 b=-0.432; target a=1.434 b=-0.392; a_pred>a_tgt on 58%
  - input x0.8: PSNR vs 0.8*target 26.758 (normal 30.424); dark +11.03 vs +3.90 if equivariant; output-mean ratio 0.742 (ideal 0.800)
- **S11/copy76**: c256 +0.997 [+0.481,+1.538]; c256_T -0.003 [-0.012,+0.006]; c128 +0.079 [-0.706,+0.887]; c128_T -0.351 [-0.521,-0.174]; c128_Tpool -0.117 [-0.365,+0.134]; c128_Tstrip +0.137 [-0.630,+0.948]; c128_reflect -0.084 [-0.882,+0.688]; full_Tc128pool -0.106 [-0.835,+0.619]
  - share of the 128 loss recovered: c128_T 542%, c128_Tpool 247%, c128_Tstrip -72%, c128_reflect 206%; share of the 256 loss recovered by c256_T: 100%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.071
  - global affine fit vs input (median): pred a=1.326 b=-0.303; target a=1.331 b=-0.302; a_pred>a_tgt on 39%
  - input x0.8: PSNR vs 0.8*target 30.978 (normal 34.488); dark +5.59 vs +0.42 if equivariant; output-mean ratio 0.762 (ideal 0.800)
- **S48/val424**: c256 -0.490 [-0.766,-0.226]; c256_T -0.008 [-0.014,-0.002]; c128 -1.638 [-2.040,-1.247]; c128_T -0.344 [-0.427,-0.260]; c128_Tpool -0.779 [-0.906,-0.653]; c128_Tstrip -1.673 [-2.064,-1.277]; c128_reflect -1.657 [-2.040,-1.268]; full_Tc128pool -1.042 [-1.437,-0.659]
  - share of the 128 loss recovered: c128_T 79%, c128_Tpool 52%, c128_Tstrip -2%, c128_reflect -1%; share of the 256 loss recovered by c256_T: 98%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = -0.063
  - global affine fit vs input (median): pred a=1.429 b=-0.414; target a=1.434 b=-0.392; a_pred>a_tgt on 44%
  - input x0.8: PSNR vs 0.8*target 26.733 (normal 30.294); dark +10.80 vs +4.09 if equivariant; output-mean ratio 0.745 (ideal 0.800)
- **S48/copy76**: c256 +0.790 [+0.247,+1.337]; c256_T -0.005 [-0.014,+0.004]; c128 -0.336 [-1.102,+0.435]; c128_T -0.523 [-0.687,-0.365]; c128_Tpool -0.358 [-0.615,-0.095]; c128_Tstrip -0.336 [-1.097,+0.444]; c128_reflect -0.483 [-1.142,+0.192]; full_Tc128pool +0.074 [-0.671,+0.779]
  - share of the 128 loss recovered: c128_T -56%, c128_Tpool -6%, c128_Tstrip -0%, c128_reflect -44%; share of the 256 loss recovered by c256_T: 101%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = -0.036
  - global affine fit vs input (median): pred a=1.312 b=-0.298; target a=1.331 b=-0.302; a_pred>a_tgt on 36%
  - input x0.8: PSNR vs 0.8*target 31.087 (normal 34.572); dark +5.46 vs +0.45 if equivariant; output-mean ratio 0.762 (ideal 0.800)

## B. Identical homogeneous haze on clean targets: seen (in OTS training) vs unseen scenes

| model | group | n | t0.5_A0.9 PSNR (dark) | t0.7_A0.8 PSNR (dark) | t0.6_A1.0 PSNR (dark) |
|---|---|---:|---:|---:|---:|
| S11 | seen | 75 | 33.47 (+2.3) | 34.01 (+4.2) | 33.83 (+2.8) |
| S11 | unseen | 417 | 28.67 (+6.5) | 30.08 (+7.5) | 29.18 (+5.8) |
| S48 | seen | 75 | 33.21 (+2.5) | 33.83 (+4.3) | 34.85 (+1.1) |
| S48 | unseen | 417 | 28.90 (+6.4) | 30.14 (+7.7) | 30.03 (+4.6) |
