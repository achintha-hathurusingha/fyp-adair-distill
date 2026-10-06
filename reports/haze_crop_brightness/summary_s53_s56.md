## A. Same 16-aligned central 128x128 region, PSNR (dark = mean darker-than-target, /255)

| model | group | n | full | c256 | c256_T | c128 | c128_T | c128_Tpool | c128_Tstrip | c128_reflect | full_Tc128pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S53 | val424 | 424 | 30.750 (+7.4) | 30.485 (+8.2) | 30.745 (+7.4) | 29.036 (+7.7) | 30.398 (+7.2) | 30.085 (+7.8) | 29.010 (+7.8) | 29.067 (+7.3) | 29.571 (+7.2) |
| S53 | copy76 | 76 | 38.418 (+0.1) | 38.487 (+0.3) | 38.406 (+0.2) | 35.573 (+0.8) | 37.383 (-0.0) | 37.365 (+0.3) | 35.596 (+0.9) | 35.605 (+0.3) | 36.433 (+0.6) |
| S56 | val424 | 424 | 29.382 (+8.5) | 29.123 (+9.4) | 29.380 (+8.5) | 28.023 (+9.2) | 29.137 (+8.4) | 28.559 (+9.5) | 28.010 (+9.4) | 28.268 (+8.7) | 28.734 (+7.9) |
| S56 | copy76 | 76 | 35.561 (+0.5) | 36.172 (+0.6) | 35.548 (+0.5) | 35.094 (+1.0) | 35.072 (+0.5) | 35.012 (+1.1) | 35.106 (+1.2) | 34.906 (+0.7) | 35.553 (+0.4) |

## A. Deltas vs full image (dB, scene-bootstrap 95% CI)

- **S53/val424**: c256 -0.264 [-0.515,-0.012]; c256_T -0.005 [-0.013,+0.004]; c128 -1.713 [-2.085,-1.324]; c128_T -0.351 [-0.456,-0.244]; c128_Tpool -0.664 [-0.784,-0.535]; c128_Tstrip -1.740 [-2.104,-1.359]; c128_reflect -1.683 [-2.058,-1.273]; full_Tc128pool -1.178 [-1.538,-0.800]
  - share of the 128 loss recovered: c128_T 79%, c128_Tpool 61%, c128_Tstrip -2%, c128_reflect 2%; share of the 256 loss recovered by c256_T: 98%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.008
  - global affine fit vs input (median): pred a=1.434 b=-0.421; target a=1.434 b=-0.392; a_pred>a_tgt on 48%
  - input x0.8: PSNR vs 0.8*target 27.638 (normal 30.736); dark +9.72 vs +4.25 if equivariant; output-mean ratio 0.757 (ideal 0.800)
- **S53/copy76**: c256 +0.069 [-0.537,+0.612]; c256_T -0.012 [-0.028,+0.003]; c128 -2.845 [-3.839,-1.998]; c128_T -1.035 [-1.251,-0.829]; c128_Tpool -1.053 [-1.317,-0.800]; c128_Tstrip -2.822 [-3.825,-1.981]; c128_reflect -2.813 [-3.729,-2.010]; full_Tc128pool -1.985 [-2.977,-1.163]
  - share of the 128 loss recovered: c128_T 64%, c128_Tpool 63%, c128_Tstrip 1%, c128_reflect 1%; share of the 256 loss recovered by c256_T: 117%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.123
  - global affine fit vs input (median): pred a=1.323 b=-0.302; target a=1.331 b=-0.302; a_pred>a_tgt on 45%
  - input x0.8: PSNR vs 0.8*target 32.463 (normal 36.624); dark +4.24 vs +0.29 if equivariant; output-mean ratio 0.772 (ideal 0.800)
- **S56/val424**: c256 -0.259 [-0.502,-0.017]; c256_T -0.002 [-0.007,+0.003]; c128 -1.359 [-1.715,-0.968]; c128_T -0.245 [-0.323,-0.168]; c128_Tpool -0.823 [-0.947,-0.697]; c128_Tstrip -1.372 [-1.718,-0.992]; c128_reflect -1.114 [-1.461,-0.740]; full_Tc128pool -0.648 [-0.996,-0.286]
  - share of the 128 loss recovered: c128_T 82%, c128_Tpool 39%, c128_Tstrip -1%, c128_reflect 18%; share of the 256 loss recovered by c256_T: 99%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = -0.060
  - global affine fit vs input (median): pred a=1.422 b=-0.412; target a=1.434 b=-0.392; a_pred>a_tgt on 38%
  - input x0.8: PSNR vs 0.8*target 25.379 (normal 29.219); dark +12.48 vs +5.07 if equivariant; output-mean ratio 0.736 (ideal 0.800)
- **S56/copy76**: c256 +0.610 [+0.076,+1.163]; c256_T -0.013 [-0.021,-0.006]; c128 -0.467 [-1.292,+0.366]; c128_T -0.489 [-0.659,-0.327]; c128_Tpool -0.549 [-0.803,-0.281]; c128_Tstrip -0.455 [-1.282,+0.384]; c128_reflect -0.655 [-1.375,+0.102]; full_Tc128pool -0.008 [-0.761,+0.775]
  - share of the 128 loss recovered: c128_T -5%, c128_Tpool -18%, c128_Tstrip 3%, c128_reflect -40%; share of the 256 loss recovered by c256_T: 102%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.014
  - global affine fit vs input (median): pred a=1.312 b=-0.299; target a=1.331 b=-0.302; a_pred>a_tgt on 28%
  - input x0.8: PSNR vs 0.8*target 30.485 (normal 34.593); dark +5.85 vs +0.62 if equivariant; output-mean ratio 0.759 (ideal 0.800)

## B. Identical homogeneous haze on clean targets: seen (in OTS training) vs unseen scenes

| model | group | n | t0.5_A0.9 PSNR (dark) | t0.7_A0.8 PSNR (dark) | t0.6_A1.0 PSNR (dark) |
|---|---|---:|---:|---:|---:|
| S53 | seen | 75 | 33.75 (+2.2) | 35.41 (+3.1) | 34.34 (+2.0) |
| S53 | unseen | 417 | 28.83 (+6.5) | 30.75 (+7.0) | 29.39 (+5.6) |
| S56 | seen | 75 | 33.01 (+2.7) | 33.67 (+4.3) | 34.82 (+1.3) |
| S56 | unseen | 417 | 28.24 (+7.2) | 28.93 (+8.6) | 29.13 (+5.6) |
