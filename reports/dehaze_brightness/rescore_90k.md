# Dehaze 90k brightness and GT haze rescore

424 SOTS-clean images; b = mean(GT − prediction), in /255. PSNR uses ADAIR_DEFAULT. Offset and gain + offset are per-image least-squares oracles.

## All images

| Model | Raw PSNR | + offset | + gain, offset | Mean b /255 | Median b /255 | b > 0 | b > 5/255 | Device | Tiled | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| S48-ENCKD | 30.29 | 32.65 | 33.51 | 5.09 | 3.35 | 82.1% | 38.7% | cuda | 0 | 28.8 s |
| S47-WAVSUB | 29.52 | 32.33 | 33.20 | 6.56 | 4.17 | 85.4% | 45.0% | cuda | 0 | 26.1 s |
| S11 seed 0 | 30.42 | 32.68 | 33.45 | 4.83 | 3.27 | 79.2% | 37.7% | cuda | 0 | 26.1 s |
| S11 seed 1 | 29.80 | 32.35 | 33.10 | 6.09 | 4.21 | 86.1% | 42.9% | cuda | 0 | 26.6 s |
| S11 seed 2 | 29.79 | 32.30 | 33.07 | 5.96 | 3.90 | 83.7% | 42.0% | cuda | 0 | 26.4 s |
| AdaIR teacher | 30.07 | 32.78 | 33.39 | 6.46 | 4.20 | 88.7% | 45.5% | cuda | 0 | 250.6 s |
| S11 3-seed mean | 30.01 | 32.44 | 33.21 | 5.63 | 3.79 | 83.0% | 40.9% | — | — | — |

## GT haze quartiles

Edges (per-image np.quantile): 0.0262, 0.1599, 0.2345, 0.3005, 0.5405. Intervals are left-closed and right-open, except Q4 includes its upper edge.

| Model | Q1 n / b / PSNR | Q2 n / b / PSNR | Q3 n / b / PSNR | Q4 n / b / PSNR |
|---|---:|---:|---:|---:|
| S48-ENCKD | 106 / 1.36 / 32.34 | 106 / 4.32 / 30.67 | 105 / 5.97 / 30.08 | 107 / 8.69 / 28.11 |
| S47-WAVSUB | 106 / 2.00 / 32.09 | 106 / 5.66 / 29.96 | 105 / 7.75 / 29.05 | 107 / 10.79 / 27.00 |
| S11 seed 0 | 106 / 1.06 / 32.81 | 106 / 4.18 / 30.87 | 105 / 5.71 / 30.21 | 107 / 8.36 / 27.84 |
| S11 seed 1 | 106 / 1.76 / 32.55 | 106 / 5.27 / 30.28 | 105 / 6.99 / 29.36 | 107 / 10.30 / 27.04 |
| S11 seed 2 | 106 / 1.85 / 32.27 | 106 / 4.89 / 30.44 | 105 / 6.86 / 29.39 | 107 / 10.22 / 27.09 |
| AdaIR teacher | 106 / 2.24 / 33.11 | 106 / 5.35 / 30.68 | 105 / 7.31 / 29.50 | 107 / 10.91 / 27.02 |
| S11 3-seed mean | 106.0 / 1.56 / 32.54 | 106.0 / 4.78 / 30.53 | 105.0 / 6.52 / 29.65 | 107.0 / 9.63 / 27.32 |

## GT haze score ≤ 0.15 versus > 0.15

| Model | ≤ 0.15 n / b / PSNR | > 0.15 n / b / PSNR |
|---|---:|---:|
| S48-ENCKD | 91 / 1.27 / 32.30 | 333 / 6.14 / 29.75 |
| S47-WAVSUB | 91 / 1.85 / 32.12 | 333 / 7.84 / 28.81 |
| S11 seed 0 | 91 / 0.97 / 32.78 | 333 / 5.89 / 29.78 |
| S11 seed 1 | 91 / 1.57 / 32.63 | 333 / 7.32 / 29.03 |
| S11 seed 2 | 91 / 1.64 / 32.32 | 333 / 7.14 / 29.10 |
| AdaIR teacher | 91 / 2.11 / 33.19 | 333 / 7.65 / 29.22 |
| S11 3-seed mean | 91.0 / 1.39 / 32.58 | 333.0 / 6.79 / 29.30 |

## Pearson correlation of per-image b

| | S48-ENCKD | S47-WAVSUB | S11 seed 0 | S11 seed 1 | S11 seed 2 | AdaIR teacher |
|---|---:|---:|---:|---:|---:|---:|
| S48-ENCKD | 1.000 | 0.964 | 0.961 | 0.959 | 0.963 | 0.917 |
| S47-WAVSUB | 0.964 | 1.000 | 0.964 | 0.975 | 0.973 | 0.931 |
| S11 seed 0 | 0.961 | 0.964 | 1.000 | 0.965 | 0.961 | 0.925 |
| S11 seed 1 | 0.959 | 0.975 | 0.965 | 1.000 | 0.974 | 0.938 |
| S11 seed 2 | 0.963 | 0.973 | 0.961 | 0.974 | 1.000 | 0.934 |
| AdaIR teacher | 0.917 | 0.931 | 0.925 | 0.938 | 0.934 | 1.000 |

## Sanity checks

| Student | Rescored | Recorded at 90k | Difference |
|---|---:|---:|---:|
| S48-ENCKD | 30.2936 | 30.2936 | 0.00000 |
| S47-WAVSUB | 29.5203 | 29.5203 | 0.00000 |
| S11 seed 0 | 30.4243 | 30.4243 | -0.00000 |
| S11 seed 1 | 29.8023 | 29.8023 | -0.00000 |
| S11 seed 2 | 29.7927 | 29.7927 | -0.00000 |

All five student differences are within 0.01 dB.
Total runtime: 384.8 s.
