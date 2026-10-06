## A. Same 16-aligned central 128x128 region, PSNR (dark = mean darker-than-target, /255)

| model | group | n | full | c256 | c256_T | c128 | c128_T | c128_Tpool | c128_Tstrip | c128_reflect | full_Tc128pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S41 | val424 | 424 | 31.646 (+4.4) | 31.196 (+5.7) | 31.632 (+4.4) | 29.733 (+6.0) | 31.242 (+4.4) | 31.042 (+4.9) | 29.734 (+6.1) | 29.686 (+5.6) | 30.248 (+5.3) |
| S41 | copy76 | 76 | 35.457 (-1.1) | 36.072 (-1.0) | 35.452 (-1.1) | 35.094 (-0.9) | 34.969 (-1.3) | 35.202 (-0.9) | 35.101 (-0.8) | 35.067 (-0.9) | 35.328 (-1.2) |

## A. Deltas vs full image (dB, scene-bootstrap 95% CI)

- **S41/val424**: c256 -0.451 [-0.722,-0.186]; c256_T -0.014 [-0.021,-0.008]; c128 -1.913 [-2.295,-1.531]; c128_T -0.405 [-0.491,-0.321]; c128_Tpool -0.604 [-0.709,-0.499]; c128_Tstrip -1.913 [-2.294,-1.533]; c128_reflect -1.960 [-2.331,-1.569]; full_Tc128pool -1.399 [-1.759,-1.036]
  - share of the 128 loss recovered: c128_T 79%, c128_Tpool 68%, c128_Tstrip 0%, c128_reflect -2%; share of the 256 loss recovered by c256_T: 97%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.017
  - global affine fit vs input (median): pred a=1.440 b=-0.419; target a=1.434 b=-0.392; a_pred>a_tgt on 53%
  - input x0.8: PSNR vs 0.8*target 26.827 (normal 30.908); dark +10.48 vs +2.94 if equivariant; output-mean ratio 0.737 (ideal 0.800)
- **S41/copy76**: c256 +0.616 [+0.075,+1.156]; c256_T -0.005 [-0.014,+0.005]; c128 -0.363 [-1.274,+0.593]; c128_T -0.487 [-0.636,-0.341]; c128_Tpool -0.254 [-0.436,-0.067]; c128_Tstrip -0.356 [-1.278,+0.595]; c128_reflect -0.389 [-1.327,+0.551]; full_Tc128pool -0.128 [-1.009,+0.754]
  - share of the 128 loss recovered: c128_T -34%, c128_Tpool 30%, c128_Tstrip 2%, c128_reflect -7%; share of the 256 loss recovered by c256_T: 101%
  - corr(crop-minus-full input brightness, crop-minus-full darkness) = +0.036
  - global affine fit vs input (median): pred a=1.321 b=-0.294; target a=1.331 b=-0.302; a_pred>a_tgt on 43%
  - input x0.8: PSNR vs 0.8*target 31.009 (normal 34.544); dark +5.21 vs -0.39 if equivariant; output-mean ratio 0.760 (ideal 0.800)

## B. Identical homogeneous haze on clean targets: seen (in OTS training) vs unseen scenes

| model | group | n | t0.5_A0.9 PSNR (dark) | t0.7_A0.8 PSNR (dark) | t0.6_A1.0 PSNR (dark) |
|---|---|---:|---:|---:|---:|
| S41 | seen | 75 | 33.75 (+0.6) | 34.53 (+3.6) | 34.32 (+0.9) |
| S41 | unseen | 417 | 30.06 (+4.9) | 30.61 (+6.9) | 30.53 (+3.8) |
