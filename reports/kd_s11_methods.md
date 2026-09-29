# Knowledge distillation in S11-W24-KD: what the flagship student is trained with

2026-09-26. Describes the distillation recipe **as S11-W24-KD actually ran it**. The sources are:
- the run's saved `config.yaml`, e.g. `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/`
- the trainer code at the commit that run recorded in `git_commit.txt` (`14c7ae9`), not the current working tree, which has since gained new KD options

Every result is a clean re-score (BSD68 σ15/25/50 mean, Rain100L-100, SOTS-clean-424) unless stated otherwise.

---

## 1. Summary

- S11 uses **two distillation terms on top of the ground-truth loss**, both from one frozen all-in-one AdaIR teacher:
  - **response KD** on the output image (weight 1.0)
  - **feature KD** on the teacher's bottleneck `latent_pre`, through a small training-only adapter (weight 0.01)
- Both terms apply to all three tasks, every step, with the teacher running live.
- **KD is worth +0.61 dB mean at width 24** (32.518 vs 31.904 GT-only, seed 0), about the same size as widening 16 → 24. The two effects are close to additive.
- **The gain is uneven across tasks:**
  - dehaze **+1.33**
  - derain +0.29
  - denoise +0.22
  - At width 16, KD was slightly *negative* on derain (−0.17). Single-task derain KD adds only +0.05. The teacher's derain advantage does not transfer through these terms.
- **Deployment cost is zero.** The adapter is training-only, so the exported INT8 graph is identical: 4.835 ms, 1347/1347 layers on the Galaxy S24 NPU.
- **Training cost is high.** The fp32 teacher forward is ~68 % of every step.

---

## 2. Setup

| | S11-W24-KD |
|---|---|
| Teacher | released **AdaIR all-in-one** checkpoint `adair3d.ckpt` (28.78 M params, ICLR 2025), `distill.teacher_task: all_in_one` |
| Student | StudentV3, width 24, enc [2, 2, 4, 8] / middle 12 / dec [2, 2, 2, 2], **16.63 M params**. NPU-legal operators: dark-channel input prior, strip pooling, oriented streak gate. LayerNorm2d deep, affine+clamp at full resolution |
| Data | 3-task mix: BSD400+WED (σ ∈ {15, 25, 50}), Rain100L-train (200 pairs), RESIDE-OTS (72,135). Balanced sampler, ⅓ of every batch per task |
| Patch / batch | 128 px; batch 16 × 2 accumulation = 32 effective |
| Optimiser | AdamW, lr 1e-3, betas (0.9, 0.9), weight decay 1e-4, grad clip 1.0 |
| Schedule | cosine, 90,000 iterations, 3,000 warmup, min lr 1e-6 |
| Precision | student in bf16 autocast; **teacher in fp32, outside autocast** (AdaIR's FFT has no bf16 kernel) |
| Seeds | 0, 1, 2. Reported numbers use the raw final weights |

---

## 3. The objective, as implemented

For a batch with degraded input `x`, ground truth `y` and student output `ŝ = S(x)`:

```
L = C(ŝ, y)                       ground truth (Charbonnier)
  + 1.0  · C(ŝ, T(x))             response KD
  + 0.01 · mean| A(h_S) − z_T |   feature KD
```

- **C** is Charbonnier: `mean √((a − b)² + ε²)`, ε = 1e-3. The response term reuses the same criterion as the ground-truth term.
- **T(x)** is the teacher's restored image. It is computed live every step under `no_grad`, in fp32.
- **z_T** is AdaIR's `latent_pre`: the output of `net.latent` (384 channels at 1/8 resolution).
  - It is captured by a forward hook on the real module, *before* the first frequency module `fre1` acts on it.
  - This tensor was chosen over the frequency pathway because an earlier causal audit (TEST05.5) found it carries the well-supported distillation signal.
- **h_S** is the output of the student's `middle_blks`: 24 · 2⁴ = 384 channels at 1/16 resolution, captured by a forward hook.
- **A** is `FeatureAdapter`: a 1×1 conv (384 → 384) plus ×2 bilinear upsampling (1/16 → 1/8).
  - It lifts the student *up* to the teacher's space (FitNets style), rather than compressing the teacher.
  - It trains jointly with the student, in its own parameter group.
  - It is **never exported**.
- **Weights.**
  - Response 1.0 is the original untuned value. A 0.5 / 2.0 robustness check was run on single-task dehaze.
  - Feature 0.01 was scale-checked: the raw L1 feature term is ~12, against ~0.15–0.3 for pixel + response, so 1.0 would have swamped the objective.
- **Not used in S11:** task-selective KD (`kd_tasks`, KD on all tasks), the frequency-spectrum KD term (`freq_weight` = 0), the cached teacher (live teacher instead), and the auxiliary degradation loss.

---

## 4. Where each piece came from

| Step | Experiment | Result | Decision |
|---|---|---|---|
| Response KD | single-task dehaze demo, 7.37 M student | +0.19 dB in-domain, **+1.09 dB** on clean SOTS | adopted |
| Frequency KD (`kd_freq`) | single-task dehaze | +0.11 dB over response KD, inside noise | not adopted |
| Feature KD on `latent_pre` | single-task dehaze (`kd_feat`) | **+0.81 dB** over GT-only, +0.62 over response-only | adopted, at weight 0.01 |
| 3-task transfer | B0V2 / B0V3-KD-FEAT | KD kept its dehaze gain; derain turned slightly negative at width 16 | kept for all tasks |
| Width | S11-W24-KD (this arm) | best deployable model | flagship |

---

## 5. Measured effect

### 5.1 Against the teacher (3 seeds)

| | Denoise | Derain | Dehaze |
|---|---:|---:|---:|
| AdaIR teacher | 31.253 | 38.641 | 30.072 |
| S11-W24-KD, 3-seed mean | 30.945 | 36.141 | 29.998 |
| gap | −0.308 | **−2.500** | −0.074 |
| cross-seed SD | 0.012 | 0.082 | 0.362 |

Dehaze PSNR ties the teacher, but by SSIM the student is behind (0.9749 vs 0.9785). About 78 % of dehaze MSE is a smooth brightness veil. Part of the dehaze "parity" is brightness calibration rather than structure; see `reports/dehaze_instability.md`.

### 5.2 KD vs no KD (width × KD, seed 0, same recipe otherwise)

| | Denoise | Derain | Dehaze | Mean |
|---|---:|---:|---:|---:|
| w16 GT-only (B0V3) | 30.586 | 35.328 | 28.304 | 31.406 |
| w16 + KD (B0V3-KD-FEAT) | 30.794 | 35.159 | 29.744 | 31.899 |
| **KD effect, w16** | +0.208 | **−0.169** | **+1.440** | +0.493 |
| w24 GT-only (S11-W24) | 30.738 | 35.928 | 29.047 | 31.904 |
| w24 + KD (S11-W24-KD) | 30.959 | 36.222 | 30.372 | 32.518 |
| **KD effect, w24** | +0.221 | +0.294 | **+1.325** | +0.614 |

Single-seed cells. Compared with the cross-seed SDs above:
- The denoise effect (+0.22, ~18 SD) is real.
- The dehaze effect (+1.3 to +1.4) survived the dehaze floor re-audit at both widths. It is the only dehaze claim that did.
- The derain effect changes sign between widths and is small against the derain gap. At width 24, KD closes about **11 %** of the GT-only derain gap (0.294 of 2.713 dB), **43 %** of denoise (0.221 of 0.515), and over-closes dehaze on seed 0 (1.325 against 1.025).

### 5.3 What does not transfer

- Single-task derain with KD: **+0.047 dB**, inside the floor. The teacher's derain knowledge does not transfer through these terms, with or without other tasks.
- The derain deficit is mostly task interference (1.51 dB) plus a specialist gap (0.99 dB). KD addresses neither directly.
- Today's residual diagnostics place the derain gap on rain-covered, textured pixels, in vertical structure at 2–16 px: `reports/residual_localisation/`.

### 5.4 Levers that stack on the KD recipe

| Arm (all with the same KD) | Change | Result |
|---|---|---|
| S11-W24-KD-LONG | 180k iterations | 31.025 / **36.665** / 30.253, mean 32.648. Derain +0.52 over the 3-seed control |
| S21-DLW | derain loss weight 4 | derain +0.47, dehaze −0.77 (a trade) |
| S11-W32-KD | width 32 (stopped at 78k) | derain ~+0.27, others noise |
| S30-MAX | w32 + teacher-style MDTA + 180k (**not NPU-legal**) | 31.084 / 37.156 / 30.243, mean 32.828. Best overall |

---

## 6. Cost

- **Training:**
  - The teacher's fp32 forward is **~68 %** of every step (~78 % at width 16).
  - Teacher and student together need **5.66 GB** at batch 16.
  - A cached-teacher variant ran **2.7×** faster but drifted in quality (−0.12 dB at 12k, widening), because a finite cache overfits differently per architecture. It was kept out of all comparisons.
- **Online / co-trained teacher:** infeasible here. A trainable AdaIR needs ~3.4 GB per sample in fp32 (out of memory at batch 8). Only unfreezing its last two blocks fits, at 13.88 GB (5.5× the frozen cost).
- **Deployment:** none. The adapter and teacher are training-only. S11-W24-KD INT8 on the Galaxy S24 NPU runs in 4.835 ms (206.8 FPS), with 1347/1347 layers on the NPU. Quantisation costs −0.63 / −0.74 / −0.36 dB (100 crops per task, FP32 reference on the same crops).

---

## 7. Known limitations of the current recipe

1. **The teacher's headline mechanism is inert.** The released `adair3d.ckpt` has an empty frequency mask (the rate head never left its initialisation). Its published numbers were obtained without it. What S11 distils is a Restormer-like encoder-decoder, with no frequency behaviour to transfer.
2. **One teacher for three tasks.** The released single-task specialists beat the all-in-one on every task (+0.24 to +0.73 dB), and exposure does not explain that gap. S11 uses only the all-in-one.
3. **Uniform KD weight across tasks.** The derain gradient already gets only 1.8–3.5 % of the shared-encoder update (magnitude imbalance with near-orthogonal gradients). The KD terms add equal weight per task and do not correct that.
4. **Schedule.** 90k iterations is under half the field's norm. The 180k variant shows the recipe was leaving ~0.5 dB of derain unused.
5. **Evidence strength.** The KD-vs-GT comparisons are single-seed per cell. Only the S11-W24-KD arm itself has three seeds.

---

## 8. KD variants in the current queue

Each changes one thing relative to S11-W24-KD (or S43), verified by parsing the configs:

| Arm | Change | Question |
|---|---|---|
| S35-KD-FREQTEACHER | teacher → `all_in_one_ftreal_maskempty` (fine-tuned teacher, mask kept empty) | does a better-trained teacher transfer more? |
| S40-KD-TEACHERCTRL | teacher → `all_in_one_ftreal_maskfixed` (same, mask repaired) | does a working frequency mask add anything to distil? |
| S41-KD-DEHAZESPEC | dehaze samples distilled from the **dehaze specialist** (`teacher_by_task`) | per-task teacher routing |
| S43-CONT-BASE | 30k continuation of S11 seed 0 at lr 2e-4 | control for S44–S46 |
| S44 / S45 / S46 | MSE ground-truth loss / linear KD-weight decay / both | late-phase objective and KD decay |

Status on 2026-09-26: S35, S39 and S40 are training on devon; the rest are queued (`scripts/adair_audit/run_queue.py`). The teacher routing, KD-weight schedule and `init_from` code these arms need are in the working tree and **not yet committed**.
