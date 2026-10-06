## A. Same 16-aligned central 128x128 region, PSNR (dark = mean darker-than-target, /255)

| model | group | n | full | c256 | c256_T | c128 | c128_T | c128_Tpool | c128_Tstrip | c128_reflect | full_Tc128pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S54 | val424 | 424 | 31.656 (+5.0) | 31.502 (+5.9) | 31.657 (+5.0) | 29.724 (+5.9) | 31.245 (+4.7) | 31.060 (+5.2) | 29.714 (+6.0) | 29.714 (+5.7) | 30.247 (+5.6) |
| S54 | copy76 | 76 | 36.857 (-0.9) | 37.313 (-0.8) | 36.842 (-0.9) | 35.403 (-0.2) | 35.974 (-1.1) | 36.182 (-0.8) | 35.398 (-0.1) | 35.210 (-0.6) | 36.095 (-0.4) |

## A. Deltas vs full image (dB, scene-bootstrap 95% CI)

- **S54/val424**: c256 -0.154 [-0.406,+0.100]; c256_T +0.001 [-0.007,+0.009]; c128 -1.932 [-2.283,-1.574]; c128_T -0.411 [-0.506,-0.305]; c128_Tpool -0.596 [-0.714,-0.481]; c128_Tstrip -1.942 [-2.289,-1.588]; c128_reflect -1.942 [-2.293,-1.570]; full_Tc128pool -1.409 [-1.744,-1.059]
  - share of the 128 loss recovered: c128_T 79%, c128_Tpool 69%, c128_Tstrip -0%, c128_reflect -0%; share of the 256 loss recovered by c256_T: 100%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.020
  - global affine fit vs input (median): pred a=1.442 b=-0.419; target a=1.434 b=-0.392; a_pred>a_tgt on 54%
  - input x0.8: PSNR vs 0.8*target 27.517 (normal 31.341); dark +9.69 vs +2.91 if equivariant; output-mean ratio 0.745 (ideal 0.800)
- **S54/copy76**: c256 +0.457 [-0.115,+0.985]; c256_T -0.015 [-0.029,-0.001]; c128 -1.453 [-2.396,-0.576]; c128_T -0.883 [-1.067,-0.702]; c128_Tpool -0.675 [-0.912,-0.449]; c128_Tstrip -1.458 [-2.391,-0.584]; c128_reflect -1.646 [-2.517,-0.847]; full_Tc128pool -0.762 [-1.678,+0.084]
  - share of the 128 loss recovered: c128_T 39%, c128_Tpool 54%, c128_Tstrip -0%, c128_reflect -13%; share of the 256 loss recovered by c256_T: 103%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.059
  - global affine fit vs input (median): pred a=1.320 b=-0.298; target a=1.331 b=-0.302; a_pred>a_tgt on 46%
  - input x0.8: PSNR vs 0.8*target 31.945 (normal 35.546); dark +4.58 vs -0.46 if equivariant; output-mean ratio 0.764 (ideal 0.800)

## B. Identical homogeneous haze on clean targets: seen (in OTS training) vs unseen scenes

| model | group | n | t0.5_A0.9 PSNR (dark) | t0.7_A0.8 PSNR (dark) | t0.6_A1.0 PSNR (dark) |
|---|---|---:|---:|---:|---:|
| S54 | seen | 75 | 34.07 (+0.2) | 35.47 (+3.0) | 34.68 (+0.7) |
| S54 | unseen | 417 | 30.39 (+4.2) | 31.31 (+6.4) | 30.68 (+3.6) |
