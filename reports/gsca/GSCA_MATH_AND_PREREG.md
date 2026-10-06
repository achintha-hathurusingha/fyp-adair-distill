# S51-GSCA — Minura's global bottleneck-to-decoder channel attention

*2026-10-05. Corrected after the Codex fact-check (`FACT_CHECK.md`) at 04:16, after launch at 04:13: four wording/number fixes; no threshold changed. Maths check, prior evidence in this repo, and the pre-registered reading rule, written BEFORE
launch. Literature review and fact-check are appended in §6–§7 by Codex. Source: Minura's whiteboard sketch
(photo shared by Achintha).*

## 1. What the sketch specifies

The backbone drawn is exactly our S48 student (`student_v3`):
- width 24;
- encoder stages with [2, 2, 4, 8] blocks;
- a 12-block middle stage at 384 channels (24 × 16);
- decoder stages with [2, 2, 2, 2] blocks.

The addition:
1. Global-average-pool (GAP) the middle-stage output into a 384-d vector *v*.
2. One 1×1 conv per decoder stage maps *v* to that stage's channel count.
3. The result multiplies the decoder features channel-wise. This is labelled "SCA", NAFNet's Simplified Channel
   Attention, here fed from the bottleneck instead of from the stage itself.

Choices the sketch leaves open, and what this arm uses:

| Open point | Choice | Why |
|---|---|---|
| Which decoder stages (3 arrows drawn, 4 stages) | all 4 (channels 192, 96, 48, 24) | Natural generalisation; the coarsest stage costs 74k params and is cheap. |
| Where in the stage | the stage **output**, after the stage's blocks and existing gates, before the next upsample | Same placement as S14/S50 conditioning, so those comparisons stay clean. The last stage then feeds `ending` directly, which gives the global vector a direct path to output brightness/colour (§2.5). |
| Gate form | `s = 1 + W v + b`, W and b zero-initialised, no sigmoid | NAFNet SCA has no sigmoid; the `1 +` residual makes the block the identity at init. |
| Read point | after `middle_blks` and the existing mid-stage modules | `middle_blks` is read, never written. That tensor is the feature-KD target, and writing to it was the B0V2-COND failure. |

## 2. Maths

**2.1 Definition.** With M ∈ R^{384×h×w} the middle-stage output and D_i ∈ R^{C_i×H_i×W_i} the output of decoder
stage i:

    v = (1/hw) Σ_{p} M[:, p]            (GAP, v ∈ R^384)
    s_i = 1 + W_i v + b_i                (W_i ∈ R^{C_i×384}, a 1×1 conv on a 1×1 map)
    D_i ← D_i ⊙ s_i                      (broadcast over space)

**2.2 Identity at initialisation.** W_i = 0 and b_i = 0, so s_i = 1. The module is built LAST in `__init__`, so
every shared module consumes the RNG exactly as in S48. At a fixed seed the network therefore starts
**bit-identical** to the control (a test asserts this).

**2.3 Gradients at initialisation.**
- ∂L/∂W_i = Σ_p (D_i ⊙ ∂L/∂D_i′)[:, p] · vᵀ. This is non-zero, so the block starts learning at step 1 (unlike
  a product of two zero-initialised factors).
- ∂L/∂v = Σ_i W_iᵀ(·) = 0 at init. **No gradient flows into `middle_blks` through this path at step 0**; it grows
  only as W grows. The feature-KD tensor is not perturbed early.

**2.4 What it adds beyond the SCA already in every block.** Each NAFBlock already computes x ⊙ (W·GAP(x) + b) on
its own features, so every decoder stage already sees *a* global statistic, but of its own tensor. Through
the upsampler the bottleneck mean propagates **linearly and exactly**: `up = PixelShuffle(2)∘Conv1×1`, so
GAP(up(x)) = P·W_up·GAP(x), where P averages each group of 4 shuffled channels (exact because S48's upsample conv has no bias; with a bias b it is P·(W_up·GAP(x) + b)). The skip addition is linear too:
GAP(D_in) = P·W_up·GAP(x) + GAP(E_i). Inside the blocks, however, LayerNorm (a per-pixel normalisation) and
SimpleGate (x₁⊙x₂) are nonlinear, so GAP after a block is not a function of GAP before it.

The bottleneck's global summary therefore reaches the high-resolution stages only mixed nonlinearly with local
content. S51 delivers it exactly, at every stage. This is a **modest** enlargement of the function class: a
cross-scale, input-dependent channel scaling driven by the deepest features, which see the largest receptive
field. It is not a new capability class: SE/SCA-style global gating is already present.

**2.5 Why it could matter for this project's measured failure modes.**
- **Dehaze.** The best *per-image* gain/offset correction is worth about 2.3 dB on SOTS, while one fixed offset
  for all images recovers only about 0.38 dB (T3 in `reports/dehaze_brightness/TRACE_AND_PLAN_2026-10-04.md`).
  The needed correction is **scene-dependent and global**, which is exactly what an input-dependent global
  vector can encode.
- **Output brightness.** Because the last decoder stage feeds the linear `ending` conv,
  out = Σ_c w_c · s_c · D_c + inp. Per-image channel scales shift the output's DC level, so the block can
  express a per-image brightness change. It cannot express a pure offset independent of the features.
- **Caveat (F9/F11 in the trace).** On SOTS a "better calibrated" output can also mean "reproducing hazy GT".
  Real-haze sets show the binding limit is the training distribution, which a block cannot fix.
- **Derain.** A continuous 384-d degradation descriptor can encode rain amount and noise level, not just a task
  id.

**2.6 Cost.**
- **Params:** 384·(192+96+48+24) + (192+96+48+24) = **138,600**, under 1 % of the student.
- **Compute:** a 384-channel GAP at 1/16 resolution, 138,240 MACs + 360 bias adds per image, and 2.95 M multiplies at 256²
  (192·32² + 96·64² + 48·128² + 24·256²). Negligible.

**2.7 NPU.** It uses GlobalAveragePool, Conv (1×1 on 1×1), Add and Mul. All already appear in the S48 graph
(NAFBlock SCA = GAP + Conv + Mul), so **zero new op types** are expected; a test checks this. There is no
Softmax and no GlobalMaxPool.

**2.8 Risks the maths exposes.**
1. **Field-of-view / size shift.**
   - The descriptor is a mean over the bottleneck: 8×8 positions in training (128-px crops), about 34×26 on
     SOTS, and 16×16 at a 256-px device input.
   - Its statistics change with image size and scene scale.
   - This repo already measured the global dehaze level moving with field of view: b = +5.62/255 full image vs
     +8.03 on a 128-px crop (`reports/dehaze_instability.md` §6).
   - Not mitigated in this arm (one change); recorded.
2. **Unbounded scale.** s_i can become large or negative. Gradient clipping is 1.0 as in S48. Monitor s_i; the
   fallback variant is 2·sigmoid(W v + b).
3. **INT8.** The per-image channel scales change activation ranges. Report the s_i range for the quantisation
   step.
4. **Gradient into `middle_blks`.** It grows during training. It carries the same restoration loss, not a
   competing CE term (contrast S14, §3), but it still adds a second consumer of the feature-KD tensor. The
   fallback variant uses a stop-gradient on v.

## 3. Prior evidence in this repo (read before trusting the idea)

| Arm | What | Outcome | Source |
|---|---|---|---|
| B0V2-KD-FEAT-COND | FiLM **written into** `middle_blks` from a task classifier | stopped at 69k, worse on every task (fought feature KD) | `configs/train/b0v2_kd_feat_cond_decfilm.yaml` header |
| B0V2-KD-FEAT-COND-DECFILM | same, per-decoder-stage FiLM | stopped at 3k | `reports/reparam_gate/s2_2_decfilm_prereg.md`, KDlog |
| **S14-DWF** | **middle_blks classifier → FiLM on each decoder stage, x(1+scale)+shift, + CE aux loss** | **derain −0.34 → −0.76 dB, monotone over 3k–15k** vs S13-DW; stopped at 15k (one seed, block and aux loss confounded) | `reports/two_paper_plan.md` "ARM STOPPED — S14-DWF" |
| S27-TGR | unsupervised task-gated channel routing | stopped at 48k; mean 31.614, −1.708 dB vs the AdaIR teacher (KDlog column "vs teacher"; its own control comparison not looked up here) | KDlog |
| S50-TASKCOND | input task encoder + ICB at all 8 stages + CE | finished 90k: dn +0.014, dr +0.117, dh −0.438, mean −0.103 vs S48 → **fails** its pre-registered primary (derain ≥ +0.20) and dehaze guard (≥ −0.30), on full SOTS | aberdeen run `metrics.json` |

**How S51 differs from S14, the closest one:**
1. There is no classifier and no cross-entropy term, so nothing but the restoration loss shapes v.
2. v is a continuous 384-d descriptor, not a 3-way task posterior.
3. It is multiplicative only.
4. It is identity at init with zero gradient into `middle_blks` at step 0.

**Honest prior:** none of the four adjudicated conditioning arms cleared its bar (DECFILM stopped at 3k, before its registered read, so it is unadjudicated). S51 is the cheapest and cleanest of them,
but the base rate is poor.

## 4. Pre-registered reading rule

- **Arm and control.** S51-GSCA seed 0, against **S48-ENCKD seed 0** (90k, finished). One changed key:
  `arch.global_dec_sca`.
- **Machine and precision.**
  - S51: devon RTX 4090, bf16 (S48's `train.amp: true`).
  - S48: devon bf16 for 0–45k, aberdeen fp32 for 45k–57k, devon for 57k–90k.
  - So S51 − S48 also contains that machine/precision history. It is small for bf16→fp32 on these heads, but it
    is not zero.

**Kill rules (on validation history, iteration-matched against S48's `history.json`):**
1. **Early, the S14 signature:** at 15k, derain Δ ≤ −0.30 dB **and** Δ falling monotonically across 6k, 9k,
   12k, 15k → stop.
2. **30k:** derain < 36.58 or mean < 32.03, the same thresholds as S50 (S48(30k) − 0.20 / − 0.30).

**Primary at 90k (`last.pth`). Pass if either holds; two primaries, so treat a single pass as a lead, not a
result:**
- **A — derain:** ≥ 37.334 dB (S48 37.134 + 0.20).
- **B — dehaze calibration:**
  - clear-GT SOTS PSNR ≥ S48 + 0.30;
  - **and** mean |b| on that subset lower than S48's.
  - Subset: the labelled `sots_cleangt_list.txt` from step 0.2 if it exists at read time, otherwise the
    provisional dark-channel ≤ 0.15 subset (n = 91; S48 = 32.300 dB, **mean |b| 2.937/255**; signed mean +1.268). Report both if both
    exist.

**Guards:**
- denoise ≥ 30.900;
- full-SOTS dehaze ≥ 29.994;
- O-HAZE ≥ 16.401;
- NH-HAZE ≥ 12.160 (S48 − 0.05 on each).

**Mechanism** (post hoc, hooks on `last.pth`, all three validation sets):
- mean |s_i − 1| > 0.05 at some stage, otherwise "the block learned nothing";
- task-mean s_i differ between some pair of tasks by > 0.05;
- report the s_i range for INT8.

**Promotion:** a primary pass leads to seeds 1–2 before any claim. Without one, the arm is recorded as negative
and the stop-gradient and bounded variants are only worth running if the mechanism shows the block was used.

## 5. Outcome — stopped at 30k by the pre-registered rule (2026-10-05 09:50)

**Kill decision.** At 30k, derain was **36.505**, below the 36.58 kill line (by 0.075 dB). The mean was
32.055, just above its 32.03 line. Training was stopped at 31.2k; `last.pth` is the 30k checkpoint (resumable).

**Trajectory (S51 − S48, iteration-matched validation history).**

| iter | denoise | derain | dehaze (full SOTS) | mean |
|---|---|---|---|---|
| 15k | −0.069 | −0.311 | +0.126 | −0.085 |
| 21k | −0.058 | −0.278 | −0.036 | −0.124 |
| 27k | −0.043 | −0.301 | −0.352 | −0.232 |
| 30k | −0.038 | −0.274 | **−0.509** | −0.273 |

The 15k S14-signature check did not fire: derain was not falling monotonically (−0.77, −0.39, −0.25, −0.31 at
6k, 9k, 12k, 15k). Derain then stayed about 0.3 dB behind S48, and dehaze turned negative from 21k.

**Mechanism (EMA weights at 30k, 40 validation images per task, s = 1 + W·v per channel).**

| stage (C) | s < 0 | \|s\| < 0.2 | between-task \|Δ mean s\| (noise/rain, noise/haze, rain/haze) | within-task SD |
|---|---|---|---|---|
| 0 (192) | 41 % | **86 %** | 0.10 / 0.14 / 0.10 | 0.070 |
| 1 (96) | 32 % | 53 % | 0.29 / 0.34 / 0.22 | 0.051 |
| 2 (48) | 23 % | 44 % | 0.35 / 0.36 / 0.28 | 0.051 |
| 3 (24) | 29 % | 45 % | 0.54 / 0.85 / 0.36 | 0.043 |

Head weight norms: 19.1 / 9.4 / 5.5 / 2.5. The block was **used heavily**, but not as hypothesised:
1. It switches most decoder channels near zero (86 % at the coarsest stage) and flips 23–41 % of them negative.
   This is the unbounded-scale risk of §2.8, realised.
2. Its scales vary **between tasks** 2–20× more than **within a task**. In practice it became a task switch,
   not the scene-dependent (haze-level / airlight) descriptor H1 needed.

This matches the repo's earlier conditioning results (S14, S50): task-switching conditioning costs this student
derain and dehaze.

**What is and is not established.** One seed, stopped at a third of the schedule; a late reversal cannot be
excluded. The mechanism rules out "the block learned nothing", so per §4 the bounded variant
(2·sigmoid(W v + b), s ∈ (0, 2), no sign flips) and the stop-gradient variant remain legitimate follow-ups. They
are not launched.
