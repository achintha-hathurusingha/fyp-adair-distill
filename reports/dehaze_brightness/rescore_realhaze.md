# Real-haze final-test rescore

Pairs were resized to a maximum side of 1024 px; the dataset loader then centre-crops both images to multiples of 16. PSNR and SSIM use ADAIR_DEFAULT. b = mean(GT − prediction) in /255. Offset and gain/offset are per-image oracles.

## NH-HAZE (55 pairs)

| Model | PSNR | SSIM | + offset PSNR | + gain/offset PSNR | Mean b /255 | Median b /255 | b > 0 | Device | Tiled | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| S48-ENCKD | 12.210 | 0.4733 | 13.227 | 13.837 | -18.82 | -18.81 | 23.6% | cuda | 0 | 89.3 |
| S47-WAVSUB | 12.173 | 0.4716 | 13.216 | 13.827 | -19.59 | -20.85 | 20.0% | cuda | 0 | 51.6 |
| S11 seed 0 | 12.165 | 0.4742 | 13.177 | 13.799 | -18.83 | -18.68 | 23.6% | cuda | 0 | 55.7 |
| S11 seed 1 | 12.177 | 0.4695 | 13.242 | 13.831 | -19.61 | -18.77 | 21.8% | cuda | 0 | 56.3 |
| S11 seed 2 | 12.170 | 0.4731 | 13.189 | 13.806 | -18.38 | -18.93 | 23.6% | cuda | 0 | 56.4 |
| AdaIR teacher | 12.152 | 0.4766 | 13.128 | 13.794 | -18.65 | -20.07 | 27.3% | cuda | 0 | 306.7 |
| S11 3-seed mean | 12.171 | 0.4723 | 13.203 | 13.812 | -18.94 | -18.80 | 23.0% | — | — | — |

GT dark-channel haze score: median 0.1032, IQR [0.0838, 0.1332].

Pearson correlation of per-image b:

| | S48-ENCKD | S47-WAVSUB | S11 seed 0 | S11 seed 1 | S11 seed 2 | AdaIR teacher |
|---|---:|---:|---:|---:|---:|---:|
| S48-ENCKD | 1.000 | 0.996 | 0.996 | 0.995 | 0.997 | 0.987 |
| S47-WAVSUB | 0.996 | 1.000 | 0.995 | 0.996 | 0.997 | 0.983 |
| S11 seed 0 | 0.996 | 0.995 | 1.000 | 0.994 | 0.997 | 0.989 |
| S11 seed 1 | 0.995 | 0.996 | 0.994 | 1.000 | 0.996 | 0.983 |
| S11 seed 2 | 0.997 | 0.997 | 0.997 | 0.996 | 1.000 | 0.985 |
| AdaIR teacher | 0.987 | 0.983 | 0.989 | 0.983 | 0.985 | 1.000 |

## O-HAZE (45 pairs)

| Model | PSNR | SSIM | + offset PSNR | + gain/offset PSNR | Mean b /255 | Median b /255 | b > 0 | Device | Tiled | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| S48-ENCKD | 16.451 | 0.6753 | 17.824 | 18.720 | -16.10 | -16.11 | 17.8% | cuda | 0 | 89.3 |
| S47-WAVSUB | 16.347 | 0.6721 | 17.763 | 18.677 | -17.66 | -17.80 | 13.3% | cuda | 0 | 51.6 |
| S11 seed 0 | 16.315 | 0.6749 | 17.689 | 18.619 | -17.30 | -16.99 | 20.0% | cuda | 0 | 55.7 |
| S11 seed 1 | 16.383 | 0.6711 | 17.775 | 18.672 | -17.08 | -17.46 | 15.6% | cuda | 0 | 56.3 |
| S11 seed 2 | 16.343 | 0.6753 | 17.711 | 18.625 | -15.96 | -16.46 | 24.4% | cuda | 0 | 56.4 |
| AdaIR teacher | 16.224 | 0.6782 | 17.681 | 18.652 | -16.77 | -18.24 | 20.0% | cuda | 0 | 306.7 |
| S11 3-seed mean | 16.347 | 0.6738 | 17.725 | 18.639 | -16.78 | -16.97 | 20.0% | — | — | — |

GT dark-channel haze score: median 0.1347, IQR [0.1004, 0.1767].

Pearson correlation of per-image b:

| | S48-ENCKD | S47-WAVSUB | S11 seed 0 | S11 seed 1 | S11 seed 2 | AdaIR teacher |
|---|---:|---:|---:|---:|---:|---:|
| S48-ENCKD | 1.000 | 0.987 | 0.986 | 0.986 | 0.986 | 0.936 |
| S47-WAVSUB | 0.987 | 1.000 | 0.994 | 0.988 | 0.988 | 0.952 |
| S11 seed 0 | 0.986 | 0.994 | 1.000 | 0.988 | 0.993 | 0.953 |
| S11 seed 1 | 0.986 | 0.988 | 0.988 | 1.000 | 0.982 | 0.948 |
| S11 seed 2 | 0.986 | 0.988 | 0.993 | 0.982 | 1.000 | 0.956 |
| AdaIR teacher | 0.936 | 0.952 | 0.953 | 0.948 | 0.956 | 1.000 |

SOTS GT dark-channel haze score: median 0.2357, IQR [0.1609, 0.3013].
OTS clear GT dark-channel haze score: median 0.2071, IQR [0.1528, 0.2662].

S48 SOTS sanity: 30.2936 dB; reference 30.2936 dB.
Total runtime: 632.2 s.
