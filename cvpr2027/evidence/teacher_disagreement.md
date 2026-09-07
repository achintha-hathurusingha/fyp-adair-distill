# Teacher disagreement: all-in-one AdaIR vs single-task specialists

Generated 2026-09-07 01:32:32 on devon (cuda) by `scripts/teacher_disagreement.py`.

**Question.** Would per-degradation specialist teachers give the student a better distillation target than the single all-in-one teacher we use now?

**Why this is the right measurement.** Response KD regresses the student onto the teacher's *output tensor*. The ceiling on any multi-teacher gain is therefore the distance between `T_aio(x)` and `T_spec(x)` on the same input — not the specialists' own PSNR against ground truth. If the two teachers emit near-identical images, swapping one for the other changes nothing the student can learn from.

Leak-free eval sets only (`bsd68`, `rain100L`, `sots_clean`); the `demo` sets are carved from training data and are not used anywhere here. All metrics via `src/eval/metrics.psnr_ssim` with `ADAIR_DEFAULT` (RGB, data_range 1.0, both inputs clipped to [0,1], no border crop), the same harness every other number in this project uses.

## 1. Reference check — does the all-in-one teacher reproduce?

| task | n images | measured PSNR(T_aio, GT) | expected | delta |
|---|---:|---:|---:|---:|
| denoise | 204 | 31.2534 | 31.2534 | +0.0000 |
| derain | 100 | 38.6412 | 38.6412 | +0.0000 |
| dehaze | 424 | 30.0719 | 30.0719 | -0.0000 |

`denoise` n counts BSD68 x 3 sigmas (15/25/50), matching the harness that produced the reference number.

## 2. THE KEY NUMBER — agreement between the two teachers

`PSNR(T_aio(x), T_spec(x))`, one teacher's output scored against the other's as if it were ground truth. Higher = they agree = less headroom.

| task | n | agreement PSNR mean | std | min | p25 | median | p75 | max | MAD (/255) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| denoise | 204 | **44.209** | 3.602 | 33.66 | 41.67 | 44.32 | 46.91 | 53.85 | 1.195 |
| derain | 100 | **41.817** | 4.097 | 23.49 | 40.17 | 41.98 | 43.83 | 50.06 | 0.910 |
| dehaze | 424 | **33.155** | 4.849 | 19.86 | 29.75 | 33.28 | 36.58 | 43.74 | 5.191 |

Context for reading these: the two teachers' own scores against ground truth are 30-39 dB. Any agreement PSNR far ABOVE those values means the teachers are closer to each other than either is to the truth.

## 3. Each teacher against ground truth

| task | n | PSNR(T_aio,GT) | PSNR(T_spec,GT) | specialist advantage (mean) | std | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| denoise | 204 | 31.2534 | 31.5239 | **+0.270** | 0.127 | +0.09 | +0.89 |
| derain | 100 | 38.6412 | 38.8948 | **+0.254** | 1.548 | -1.13 | +10.83 |
| dehaze | 424 | 30.0719 | 31.3304 | **+1.259** | 3.576 | -10.20 | +11.91 |

> Confound that must travel with the specialist-advantage column: the released specialists were trained on task-specific protocols (differing epochs/steps/steps-per-epoch — see `reports/checkpoint_audit.md`), so it mixes specialisation with a different training run.

## 4. Where the disagreement lives

### Across images

| task | share of total teacher-teacher error in worst 10% of images | worst 25% |
|---|---:|---:|
| denoise | 33.0% | 58.5% |
| derain | 60.9% | 74.3% |
| dehaze | 42.9% | 68.0% |

An evenly-spread set would put ~10% / ~25% in those columns.

### Within images (spatial)

Mean over images of the per-pixel |difference| distribution, 0-255 units, plus what fraction of the total difference mass sits in the hottest pixels.

| task | MAD | p50 | p90 | p99 | max | mass in top 1% px | mass in top 10% px |
|---|---:|---:|---:|---:|---:|---:|---:|
| denoise | 1.195 | 0.901 | 2.382 | 5.081 | 22.26 | 5.5% | 29.3% |
| derain | 0.910 | 0.162 | 2.392 | 10.262 | 62.09 | 19.5% | 68.6% |
| dehaze | 5.191 | 4.267 | 10.282 | 16.902 | 25.85 | 3.8% | 26.0% |

### Denoise, by sigma

| sigma | n | PSNR(T_aio,GT) | PSNR(T_spec,GT) | agreement PSNR | min | max | MAD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | 68 | 34.1166 | 34.3571 | 47.563 | 42.26 | 53.85 | 0.782 |
| 25 | 68 | 31.4568 | 31.7221 | 44.481 | 38.38 | 51.03 | 1.101 |
| 50 | 68 | 28.1869 | 28.4925 | 40.584 | 33.66 | 47.07 | 1.704 |

## 5. Does the disagreement land where the student is weakest?

Student: `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017` (EMA weights, iteration 90000, 16,632,387 params) — the flagship S11-W24-KD seed 0 arm.

| task | PSNR(student,GT) | PSNR(student,T_aio) | agreement PSNR(T_aio,T_spec) | teachers are this much closer to each other than the student is to T_aio |
|---|---:|---:|---:|---:|
| denoise | 30.958 | 42.389 | 44.209 | **+1.82 dB** |
| derain | 36.224 | 38.752 | 41.817 | **+3.06 dB** |
| dehaze | 30.424 | 35.929 | 33.155 | **-2.77 dB** |

| task | rho(raw): student PSNR vs agreement | rho: T_aio PSNR vs agreement (pure image difficulty) | **rho(controlled): student DEFICIT vs T_aio, vs agreement** |
|---|---:|---:|---:|
| denoise | +0.887 | +0.868 | **-0.028** |
| derain | +0.920 | +0.965 | **-0.185** |
| dehaze | +0.701 | +0.754 | **-0.361** |

**Read the third column, not the first.** The raw correlation is confounded: hard images have low PSNR for *everything* measured on them, so student-vs-GT and teacher-vs-teacher are both dragged down together. Column 2 shows the size of that confound — the all-in-one teacher's own score correlates with the agreement just as strongly, and it has no student in it at all. Column 3 removes shared difficulty to first order by correlating the agreement against the student's *deficit relative to the teacher on the same image*. That is the quantity multi-teacher KD would have to attack.

## 6. How often would a specialist actually be the better target?

| task | images where specialist beats all-in-one vs GT | images where specialist is WORSE by >0.5 dB | rho(specialist advantage, agreement PSNR) |
|---|---:|---:|---:|
| denoise | 100.0% | 0.0% | -0.253 |
| derain | 49.0% | 10.0% | +0.245 |
| dehaze | 63.9% | 30.9% | -0.487 |

A strongly negative rho in the last column is the encouraging pattern: it means the images where the teachers disagree most are also the images where the specialist is most right.

### The images carrying the disagreement

**denoise** — five lowest-agreement images:

| image | subset | agreement PSNR | PSNR(T_aio,GT) | PSNR(T_spec,GT) | specialist advantage |
|---|---|---:|---:|---:|---:|
| `223061` | sigma50 | 33.66 | 26.80 | 27.69 | +0.89 |
| `175032` | sigma50 | 35.66 | 23.67 | 23.96 | +0.29 |
| `148026` | sigma50 | 36.08 | 25.20 | 25.53 | +0.33 |
| `119082` | sigma50 | 36.39 | 27.98 | 28.60 | +0.63 |
| `134035` | sigma50 | 36.44 | 27.09 | 27.64 | +0.55 |

**derain** — five lowest-agreement images:

| image | subset | agreement PSNR | PSNR(T_aio,GT) | PSNR(T_spec,GT) | specialist advantage |
|---|---|---:|---:|---:|---:|
| `rain-024` | all | 23.49 | 22.78 | 32.16 | +9.39 |
| `rain-092` | all | 25.61 | 25.64 | 36.47 | +10.83 |
| `rain-099` | all | 34.49 | 31.79 | 31.13 | -0.67 |
| `rain-028` | all | 35.33 | 32.75 | 32.32 | -0.43 |
| `rain-093` | all | 35.69 | 33.64 | 33.08 | -0.56 |

**dehaze** — five lowest-agreement images:

| image | subset | agreement PSNR | PSNR(T_aio,GT) | PSNR(T_spec,GT) | specialist advantage |
|---|---|---:|---:|---:|---:|
| `0335_1_0.2` | all | 19.86 | 14.83 | 20.57 | +5.74 |
| `0302_0.9_0.16` | all | 21.10 | 18.46 | 26.01 | +7.54 |
| `0152_0.8_0.2` | all | 21.56 | 19.96 | 31.68 | +11.72 |
| `0162_0.95_0.12` | all | 21.85 | 19.68 | 27.50 | +7.82 |
| `1038_1_0.16` | all | 21.86 | 19.23 | 28.41 | +9.18 |

## Raw data

`reports/teacher_disagreement.json` — every aggregate above plus one record per evaluated image.
