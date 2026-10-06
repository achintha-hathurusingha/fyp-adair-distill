# Dehaze "too dark" outputs — evidence trace and action plan

*2026-10-04. Fact-checked by Codex (gpt-6-sol) the same night; 4 mismatches and 4 overclaims corrected. Covers S48-ENCKD at 84k (EMA weights) unless stated. No code, config or training run was
changed for this investigation; everything below is measurement and reading.*

**Bottom line.** Our dehaze outputs are darker than the ground truth, but a large share of it is **not a student
defect** (the split is not yet quantified; see F3). Three causes stack up:
1. **Hazy "clean" labels.** Many SOTS-outdoor and RESIDE-OTS ground-truth images still contain smog. The
   models remove it and PSNR scores that as "too dark".
2. **Narrow haze distribution.** Training covers airlight A 0.8–1.0 and thin haze only. On dimmer or
   thicker haze, the teacher and the student both overshoot. CDD-11 haze is about 3x worse than SOTS.
3. **An inherited loss/teacher bias.** We train with Charbonnier (median-seeking) while PSNR is
   mean-seeking, and the AdaIR teacher is itself darker than our student.

So fix the **measurement first**, then test **training-only** remedies. Adding an output-calibration head
before the measurement is fixed risks teaching the model to put the label haze back.

Confidence labels: **[measured]** = run here, numbers reproducible from the scripts listed at the end;
**[prior]** = from an earlier in-repo report; **[Codex]** = from the Codex audit, not re-run here;
**[lit]** = from a paper we opened; **[inference]** = our interpretation, not tested.

---

## 1. Trace — what was measured, in order

### T1. S48 is too dark on dehaze, not on derain [measured]
S48 84k EMA; `sots_clean` (424 images) and `rain100L` (100); locked `ADAIR_DEFAULT` metric.
b = mean(GT − output), so b > 0 means the output is too dark.

| set | PSNR | + per-image offset (oracle) | + gain & offset (oracle) | mean b (/255) | median b | too dark | > 5/255 too dark |
|---|---|---|---|---|---|---|---|
| dehaze | 30.25 | 32.62 (+2.38) | 33.47 | **+5.20** | +3.40 | **83 %** | 38 % |
| derain | 37.13 | 37.17 (+0.03) | 37.17 | −0.13 | −0.15 | 22 % | 1 % |

- The error is image-wide, not a colour cast. Per-channel b is +5.13 / +5.11 / +5.36 and the mean gain
  is 0.993. Raw weights match EMA within 0.1/255.
- It is weighted to the mid-tones (true pixel intensity 0.2–0.6):

  | clean-pixel intensity | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–0.9 | 0.9–1.0 |
  |---|---|---|---|---|---|---|
  | share of pixels | 24 % | 25 % | 17 % | 13 % | 9 % | 11 % |
  | mean b (/255) | +0.3 | +6.9 | **+9.5** | +6.1 | +4.7 | +2.8 |
  | share of MSE | 8 % | 36 % | 36 % | 12 % | 4 % | 4 % |

- It grows as the airlight A gets dimmer and the haze gets thicker:

  | SOTS airlight A | 0.80 (n=116) | 0.85 (91) | 0.90 (93) | 0.95 (57) | 1.00 (67) |
  |---|---|---|---|---|---|
  | mean b (/255) | **+8.3** | +4.4 | +4.4 | +4.6 | +2.7 |

  By haze density β: β = 0.08 → +4.1, 0.12 → +5.4, 0.16 → +5.4, 0.20 → +6.1.

### T2. It predates S48 and the teacher has it too [prior: `reports/dehaze_instability.md`]
- **AdaIR teacher on SOTS:** b = +6.46/255, PSNR 30.07 → 32.78 with the oracle offset. That is worse than
  our students.
- **S11-W24-KD seeds 0/1/2:** +4.96 / +6.07 / +5.92. **B0V3 seeds:** +6.5 to +8.0.
- Across 6 checkpoints, corr(mean |b|, dehaze PSNR) = −0.99.
- **Field of view matters:** b = +5.62 for a full-image forward vs +8.03 for a 128-px crop forward.
  Training only ever sees 128-px crops.
- **S26-GML** added a per-sample L1 penalty on mean(output) − mean(GT) (weight 1.0). It was stopped at 45k
  with dehaze 28.55 in its validation history (28.23 in the KDlog re-score), worse than its control.
  One seed only.

### T3. S48, S11 and S47 make the same per-image errors [Codex: `Nuwan/Research/s47_s48_tradeoff/paired_residuals.json`]
- Per-image b correlates 0.96 between S48 and S11.
- One fixed offset for all images recovers only about 0.38 dB; per-image offsets recover about 2.3 dB.
  The right correction is scene-dependent.
- With a gain-and-offset oracle, S48 and S11 are equal on haze (33.44 vs 33.42). This suggests their
  remaining gap is mainly calibration rather than detail; equal oracle scores do not prove it.

### T4. The CDD-11 `low_haze` figure is mostly low light, not our dehaze bias [measured]
CDD-11 test set, mean brightness /255. "GT − input" > 0 means the input is darker than its GT.

| category | input | GT | GT − input | input darker than GT |
|---|---|---|---|---|
| haze | 169.1 | 149.4 | −19.7 | 12 % |
| low | 93.0 | 149.4 | **+56.4** | 100 % |
| low_haze | 139.0 | 149.4 | +10.4 | 75 % |

`low_haze` = low light + haze. A pure dehazer removes the brightening from the haze and leaves the
underexposed scene underneath. No model of ours, and not the teacher, was trained on low light. In the
figure, S48 and the teacher stay near input PSNR, and S11 dehazes hardest and comes out darkest.

### T5. Our haze data is a narrow slice; CDD-11 haze is outside it [measured, `haze_domain.py`]
Per-image global fit: hazy ≈ t·clean + A(1 − t). Values are the median, with the 10th–90th percentile in
brackets.

| | RESIDE-OTS train (1,500 sampled) | SOTS test (424) | CDD-11 haze (200) |
|---|---|---|---|
| transmission t | 0.75 [0.56–0.88] | 0.68 [0.55–0.80] | **0.52** [0.39–0.64] |
| airlight A | 0.90 [0.80–1.01] | 0.89 [0.80–1.01] | **0.76** [0.61–0.88] |
| global-affine fit R² | 0.988 | 0.982 | 0.906 (non-uniform haze) |
| clean brightness /255 | 121 | 117 | 149 |
| clean saturation | 0.175 | **0.081** | 0.192 |
| image size | 227 kpx | 227 kpx | 778 kpx |

SOTS GT is unusually desaturated even compared with our own training targets.

### T6. Visual strip — the darkest "errors" are hazy GT [measured, `dehaze_brightness_strip.png`]
- **Rows:** 8 SOTS images, spanning S48's darkest to brightest output.
- **Columns:** hazy input | S11-W24-KD 3-seed pixel average | S47 90k | S48 84k | AdaIR teacher | GT.
- **The three worst rows (0273, 0337, 0161) have visibly smoggy GT.** Every model removes the smog and
  scores 17.0–20.0 dB, too dark by 19–33/255. On 0273 and 0337 the four outputs are within about 5/255 of
  each other; on 0161 they spread from 19.3 (S48) to 28.2/255 (S47).
- **Not every dark output is label haze.** Row 0333 has a clear-looking GT but the densest haze (β 0.2):
  all models score 20.4–23.4 dB and are 8–14/255 too dark (see F5). Row 0399 (A 0.8) is 7–10/255 too dark.
- The clear-GT, lighter-haze rows (0073, 0382, 1722) score 29.6–41.2 dB with |b| ≤ 6/255.

### T7. GT haze predicts the darkening, independent of brightness [measured, `gt_haze.py`]
GT haze score: the dark channel (15×15 min-filter of the per-pixel RGB minimum), averaged over pixels
outside the brightest 10 %. It is crude, because grey façades and bright surfaces also raise it.

| GT haze-score quartile | n | S48 b (/255) | S48 PSNR | PSNR + oracle offset |
|---|---|---|---|---|
| clearest [0.03–0.16] | 106 | **+1.5** | **32.30** | 33.36 |
| 2nd | 106 | +4.5 | 30.60 | 32.70 |
| 3rd | 107 | +6.0 | 30.15 | 32.83 |
| haziest [0.30–0.54] | 107 | **+8.8** | **28.08** | 31.69 |

- **Correlations:** corr(GT haze, b) = +0.43. Partial corr controlling for GT brightness = **+0.29**.
  Partial corr of brightness controlling for GT haze = −0.07, so brightness adds nothing.
- **Linear model:** b ~ GT haze + GT brightness + A + β gives R² = 0.25. Standardised coefficients:
  GT haze +3.5, brightness −0.8, A −1.4, β +0.75. Most per-image variation is still unexplained.
- **Training targets are hazy too.** RESIDE-OTS clear (2,061) median score 0.207 vs SOTS GT 0.236.
  Score > 0.25 for 31 % of training clear vs 45 % of SOTS GT. The supervision is therefore inconsistent
  [inference]: sometimes "remove all haze", sometimes "keep some".

### T8. Off-distribution haze triples the darkening, for teacher and student alike [measured, `cdd_bright_cpu.py`]
CDD-11 `haze`, every 4th image (50), full-resolution CPU forward.

| | brightness /255 (GT 153.6) | b (/255) | too dark | PSNR | + oracle offset |
|---|---|---|---|---|---|
| hazy input | 172.7 | −19.1 | 22 % | 15.70 | – |
| S48 84k | 137.7 | **+15.9** | 76 % | 20.59 | 25.11 |
| AdaIR teacher | 139.2 | **+14.4** | 76 % | 20.97 | 24.58 |

We have **not** checked whether CDD-11 GT is itself hazy, so CDD's +16 is not yet split into
"over-dehazing" and "label".

### T9. Literature [lit; agents stopped early — see §4 for gaps]
- **RESIDE** (Li et al., TIP 2019, arXiv:1712.04143). OTS clear images were "carefully excluded those
  originally with haze", with no stated criterion or audit. SOTS-outdoor selection is undocumented. The
  paper says PSNR/SSIM align poorly with human judgement and that slightly under-dehazed results may be
  preferred.
- **HazeSpace2M** (ACM MM 2024, arXiv:2409.17432). Re-screened RESIDE outdoor GT and kept 7,851 of
  8,964 (about 12 % rejected for low quality, haze or irrelevance; no per-reason breakdown). The supplement
  shows GT rejected for containing haze.
- **DSEU repo README** (github.com/yeanwei97/DSEU). "some of the ground truth images contain haze … also
  happen to OTS"; it recommends filtering OTS. This is a practitioner note, not peer-reviewed.
- **LPATR-Net** (TIP 2025, abstract only). Says faulty no-haze GT is endemic. Its fix is to limit how
  closely the model can fit the targets.
- **No paper found** that quantifies residual haze in SOTS-outdoor GT and its effect on PSNR. T6/T7
  appear to be new.
- **Mean vs median.** L2 converges to the conditional mean and L1 to the median (Noise2Noise,
  arXiv:1803.04189). Switching loss late in training lowers test L2 (Zhao et al., TCI 2017,
  arXiv:1511.08861).
- **PAL** (arXiv:2604.08172, 2026). A training-only loss on a closed-form per-image affine colour
  alignment (α = 0.8, ε = 1e-3), with no inference cost. Reported: SOTS-indoor +0.2 dB, NHR +0.85 dB,
  all-weather outdoor +0.74 dB.
- **Clean-GT real sets.** The Ancuti/NTIRE sets (O-HAZE 45, NH-HAZE 55, NH-HAZE2 35, Dense-Haze 33) use a
  tripod, fixed exposure and white balance, and a colour checker, so the GT is haze-free by capture protocol (no independent audit found). They are
  small and use near-field machine haze.
- **Real-haze pairs:** RW2AH (1,758 webcam pairs; lighting drifts between captures) and LMHaze (about 5k
  pairs; capture method unverified).
- **RTTS** (4,322 real images, no GT). Evaluate with MUSIQ / CLIP-IQA / Q-Align plus FADE, **never FADE
  alone**: a CVPR 2025 paper shows FADE rewards blue-tinted residual haze.
- **Trust-weighted pseudo-labels:** Colabator (NeurIPS 2024).

### T10. Step 0.1 done: final checkpoints re-scored [measured by Codex worker, checked; `rescore_90k.md` / `.json`]
- **Runs:** all six models, EMA weights, 424 SOTS images. Raw PSNR reproduces the logged values exactly:
  S48 30.294, S47 29.520, S11 30.424 / 29.802 / 29.793, teacher 30.072.

| model (90k) | PSNR | + offset | mean b /255 | b > 0 | clear-GT PSNR (n=91) | hazy-GT PSNR (n=333) |
|---|---|---|---|---|---|---|
| S48 | 30.29 | 32.65 | 5.09 | 82 % | 32.30 | **29.75** |
| S47 | 29.52 | 32.33 | 6.56 | 85 % | 32.12 | 28.81 |
| S11 seed 0 / 1 / 2 | 30.42 / 29.80 / 29.79 | 32.68 / 32.35 / 32.30 | 4.83 / 6.09 / 5.96 | 79–86 % | 32.78 / 32.63 / 32.32 | 29.78 / 29.03 / 29.10 |
| AdaIR teacher | 30.07 | 32.78 | 6.46 | 89 % | **33.19** | 29.22 |

"Clear-GT" means GT haze score ≤ 0.15 (uncalibrated threshold).
- **The darkening is shared.** Per-image b correlates 0.917–0.975 across all six models, teacher
  included.
- **S48's dehaze lead comes from the hazy-GT images.**
  - On clear-GT images, S48 trails every S11 seed (−0.48 / −0.33 / −0.02 dB) and the teacher (−0.89 dB);
    it only beats S47 (+0.18).
  - On hazy-GT images, S48 leads S11 seeds 1 and 2 by +0.72 / +0.64 dB and the teacher by +0.53 dB, and
    is level with seed 0 (−0.04).
  - The teacher ranks first on clear GT and among the worst on hazy GT, consistent with it dehazing most
    aggressively.
  - Caveats: S48 is a single seed and the haze threshold is uncalibrated. Still, this is exactly the F9
    risk: part of S48's full-SOTS dehaze gain may be "darkening less on smoggy labels" (possibly leaving
    more haze), not better dehazing. Needs the step 0.2 manual subset and O-HAZE/NH-HAZE to settle.

### T11. Real haze (O-HAZE, NH-HAZE): the bias flips sign, and all models fail alike [measured; `rescore_realhaze.md`]
- **Setup:** official ETH zips (sources and sha256 in `data/raw/dehaze_real/SOURCES.md`), longest side resized
  to 1024 px. The scorer reproduced S48's SOTS PSNR exactly (30.2936) before scoring. All six models ran on
  the GPU with no tiling.

| set | hazy input | S48 | S47 | S11 seeds 0 / 1 / 2 | teacher | S48 b (/255) |
|---|---|---|---|---|---|---|
| O-HAZE (45) | 13.75 | **16.45** | 16.35 | 16.32 / 16.38 / 16.34 | 16.22 | **−16.1** (too bright) |
| NH-HAZE (55) | 11.45 | **12.21** | 12.17 | 12.17 / 12.18 / 12.17 | 12.15 | **−18.8** (too bright) |

- **The models under-dehaze real haze.** They close only about 54 % (O-HAZE) and 25 % (NH-HAZE) of the
  input-to-GT brightness gap. The strip shows most of the smoke left in place, except on light haze (o22,
  ~25 dB).
  - So the brightness error is **not a fixed bias**: too dark on SOTS (+5) and CDD-11 haze (+16), too bright
    on machine haze (−16 to −19).
  - [inference] The models apply a RESIDE-typical correction whatever haze they see.
- **These sets barely separate our models.** The spread is 0.23 dB on O-HAZE and 0.06 dB on NH-HAZE.
  Per-image b correlates 0.98–0.997 between students (0.94–0.99 with the teacher). S48 is nominally first on
  both, above every S11 seed by 0.07–0.14 dB (O-HAZE) and 0.03–0.05 dB (NH-HAZE).
- **The teacher is no better here.** It is lowest on both sets, so distillation from it cannot teach
  real-haze removal.
- **S48 does not leave more haze than S11 on real haze.** S48 b is −16.1 vs −16.8 (S11 mean) on O-HAZE and
  −18.8 vs −18.9 on NH-HAZE. This weakens, but does not rule out, the "leaving haze" reading of F10.
- **GT haze-score anchor.** Capture-protocol GT scores low on the dark-channel measure: O-HAZE median 0.135
  [IQR 0.100–0.177], NH-HAZE 0.103 [0.084–0.133]. Compare SOTS GT 0.236 [0.161–0.301] and OTS clear 0.207
  [0.153–0.266]. This independently supports F3/F4, with the caveat that scene content (parks vs city) and
  resolution differ.

---

## 2. Findings

| # | Finding | Confidence |
|---|---|---|
| F1 | Dehaze outputs are darker than GT: about 5/255 on SOTS, mid-tone weighted, worth about 2.4 dB under an oracle. Derain and denoise are unaffected. | High |
| F2 | It is inherited, not created by distillation or S48. The teacher is as dark or darker; S11, S47 and S48 share the per-image pattern. | High |
| F3 | On SOTS, a substantial part is associated with **label haze**: the models remove smog the GT keeps. Association, not a measured causal split. | Medium-high (visual + trend; crude haze score; R² 0.25) |
| F4 | Training targets are similarly hazy, so supervision is inconsistent. | Medium (prevalence measured; effect on training untested) |
| F5 | Dimmer airlight and thicker haze than RESIDE's range make both models much darker (SOTS A trend; CDD-11 +16/255). | Medium-high |
| F6 | The 128-px training field of view shifts the global level. | Medium (prior report) |
| F7 | The CDD-11 `low_*` failures are low-light, which is outside our training scope. | High |
| F8 | A plain per-image mean penalty (S26) made dehaze worse. | High (one seed) |
| F9 | Any fix can raise SOTS PSNR by *leaving haze in*. Full-SOTS PSNR alone cannot select a winner. | High |
| F10 | S48's full-SOTS dehaze lead over S11 comes from hazy-GT images; on clear-GT images it trails all three S11 seeds and the teacher (T10). Its dehaze gain is therefore not established. | Medium (one S48 seed; uncalibrated threshold) |
| F11 | On real haze-machine sets every model under-dehazes (too bright by 16–19/255), and the teacher is no better. The brightness error depends on the data, not a constant offset; the binding limit is the RESIDE training distribution. | High for the measurement; medium for the reading |
| F12 | O-HAZE/NH-HAZE barely separate models trained on the same data (≤ 0.23 dB spread). They will show data-side changes (P3, real-haze data), not loss or architecture tweaks. | Medium-high |

---

## 3. Action plan

Order: measurement → data diagnosis → training arms. Every arm changes **one** thing against an S48-ENCKD
control on the same 90k schedule.

### Phase 0 — lock the measurement (no training)
| Step | What | Done when |
|---|---|---|
| 0.1 | **DONE 2026-10-04 (T10).** S48 reaches 90k (it was at 89,990 at 23:05 on 2026-10-04). Re-run `s48_brightness.py` and `gt_haze.py` on S48 90k, S11 seeds 0–2, S47 90k and the teacher. | One table, all checkpoints at final step |
| 0.2 | **Freeze a clean-GT SOTS subset.** *(Kit being built by Codex, 2026-10-04.)* Two people label **all 417** SOTS GT scenes (not only the haziest ~150, so the crude haze score does not decide what gets checked) plus a 100-image OTS audit for step 1.1, blind and in random order, with `reports/dehaze_brightness/labelling/label.html` (about 20-25 min each). `scripts/dehaze_brightness/merge_labels.py` computes agreement (Cohen's kappa) and writes `sots_cleangt_list.txt` (both raters: clear), `sots_hazygt_list.txt` (both: hazy) and `sots_disputed_list.txt` (everything else). | Lists written; kappa reported; disputed scenes adjudicated or left out of validation |
| 0.3 | **DONE 2026-10-05 (T11).** O-HAZE (45) + NH-HAZE (55) from the official ETH zips (O-HAZE via the working `data.vision.ee.ethz.ch` host; the page's own link is dead), longest side 1024 px, in `data/test/dehaze/{ohaze,nhhaze}`. Six final checkpoints scored. | Done |
| 0.4 | Add **RTTS** no-reference evaluation on a fixed subset (e.g. 500): MUSIQ, CLIP-IQA, Q-Align, FADE. | Scores for all checkpoints; FADE never reported alone |
| 0.5 | CDD-11 `haze`: run the full 200 on a free GPU and compute the GT haze score of CDD clean images. Report the `low_*` categories separately as out-of-scope. | CDD's +16/255 split into label vs model |
| 0.6 | **Team decision:** is low-light or combined degradation (CDD `low_*`) in scope for the final student? | Yes/no recorded |

**0.2b — split the dehaze evaluation (decided 2026-10-04).** Validation and test are currently the same SOTS
set, so `best.pth` is effectively chosen on test (noted in `reports/dehaze_instability.md` §6). From here on:

| Images | Role | Used for |
|---|---|---|
| SOTS, clear GT (`sots_cleangt_list.txt`) | **Validation** | Choosing checkpoints, `best.pth`, kill rules, arm screening |
| SOTS, hazy GT (`sots_hazygt_list.txt`) | Flagged group | Reported on its own line; never used for any decision (F9/F10) |
| SOTS, disputed | Excluded | Neither list until adjudicated |
| O-HAZE + NH-HAZE (+ RTTS no-ref, step 0.4) | **Final test** | Read once per *finished* arm; never for tuning |
| Full SOTS (424) | Secondary | Continuity with earlier numbers only (already not the literature's 500-image set) |
| OTS pairs with hazy GT (`ots_hazy_gt_list.txt`, step 1.1) | Training | Not used as plain GT pairs in new arms; handled by arm P2 (drop, or teacher-only loss) |

Hazy-GT SOTS images are **not** moved into training: SOTS is our only synthetic test set and those labels are wrong.
**Wiring (deferred until the 0.2 lists exist):** an optional list filter for `eval.val_tasks.dehaze` in the dataset
builder and trainer, inert when absent, with a test. Until then validation stays on full SOTS and `last.pth` is the
honest checkpoint.

From here on, dehaze is reported as **clear-GT SOTS (validation) + hazy-GT SOTS (flagged) + full SOTS (secondary) +
O-HAZE/NH-HAZE + RTTS no-ref (final test)**.

### Phase 1 — data diagnosis (cheap, CPU)
| Step | What |
|---|---|
| 1.1 | Calibrate the haze-score threshold on the 2,061 OTS clear images against a 100-image visual audit, then produce `ots_hazy_gt_list.txt`. |
| 1.2 | Does the KD target follow GT haze? Compare teacher-vs-GT b on training crops, binned by GT haze score. |
| 1.3 | Check whether RESIDE-OTS depth maps are available. Phase 2 arm P3 needs them; otherwise use a monocular depth model. |

### Phase 2 — training arms (seed 0 screen, then seeds 1–2 for winners)
| Arm | One change vs S48 | Inference cost | Rationale |
|---|---|---|---|
| **P1 PAL** | Add the PAL auxiliary loss (α 0.8, ε 1e-3); keep the pixel loss. | none | Closest literature match. It discounts per-pair photometric inconsistency, unlike S26, which pulled toward it. |
| **P2 Hazy-GT-aware supervision** | For OTS pairs on `ots_hazy_gt_list`, drop or down-weight the GT term and keep the teacher KD term. Variant: drop those pairs. | none | Removes the inconsistent targets (F3/F4). Closest precedent is Colabator-style trust weighting. |
| **P3 Broader haze synthesis** | Re-synthesise from clean-GT OTS: A ∈ [0.6, 1.0] with mild per-channel tint, β up to about 0.3+, and some non-uniform haze maps. | none | Targets F5, the CDD-type failure. Depends on 1.3. |
| P4 L2 tail | Switch to MSE for the last ~15 % of iterations. | none | Mean-vs-median argument. **Accept only if clean-GT SOTS and O-HAZE/NH-HAZE improve**, not just full SOTS (F9). |
| P5 Physics-style head | Output J = K⊙I + B + I (DehazeFormer/AOD-style). | small; conv + elementwise | Explicit airlight/offset path. Run after P1–P3. Requires an NPU op-coverage check (no softmax / GAP-softmax fusion). |

**Not recommended now:**
- Another per-image mean penalty (S26 failed).
- Codex's frozen-S48 output-calibration head before Phase 0. It would learn the label haze back (F9).

**Decision rules (pre-register before launching):**
- **Primary (validation):** clear-GT SOTS PSNR ≥ S48 + 0.20 dB.
- **Confirmation (final test, read once per finished arm):** O-HAZE/NH-HAZE PSNR ≥ S48 − 0.05 dB (S11 seed spread is 0.07 / 0.01 dB), improvement reported. Expect ~0 change for loss/architecture arms (F12); these sets matter most for P3 and any real-haze training data.
- **If real-haze training data is added:** keep O-HAZE/NH-HAZE out of training, and avoid other NTIRE haze-machine sets (Dense-Haze, NH-HAZE2, HD-NH-HAZE, DNH-HAZE) for training, because they share the capture protocol. Otherwise the final test leaks.
- **Guards:** derain ≥ S48 − 0.10; denoise ≥ S48 − 0.05; RTTS no-ref not worse; full-SOTS reported but
  not selected on.
- **Kill:** at 30k if clear-GT SOTS dehaze < S48(30k) − 0.30 (validation set only).
- **Mechanism check:** mean |b| on the clean-GT subset falls.

---

## 4. Open questions and gaps
- **All-in-one papers' dehaze protocol.** How AirNet / PromptIR / AdaIR / InstructIR / DCPT build their
  dehaze data, and whether any of them discuss GT quality, was **not checked**.
- **CDD-11 haze construction** (OneRestore, ECCV 2024) and **LMHaze capture method** were **not
  verified**.
- **The dark-channel haze score is uncalibrated.** Thresholds in T7 are illustrative until step 0.2 or
  1.1 is done.
- **Unexplained variance.** 75 % of per-image b variance is still unexplained (T7). Candidates are
  field of view (T2), scene content, and teacher target bias.
- **Prior S47 vs S48 comparisons.** Codex's numbers compare S48 at 84k with S11/S47 at 90k. Redo them at
  matched steps in 0.1.

---

## 5. Artifacts
| Path | Content |
|---|---|
| `reports/dehaze_brightness/s48_brightness.json` | T1 per-image rows (EMA and raw, dehaze and derain) |
| `reports/dehaze_brightness/gt_haze.json` | T7 haze scores for SOTS GT and the 2,061 OTS clear images |
| `reports/dehaze_brightness/cdd_bright.json` | T8 per-image rows |
| `reports/dehaze_brightness/dehaze_brightness_strip.png` / `.json` | T6 strip and its per-panel numbers |
| `scripts/dehaze_brightness/s48_brightness.py` | `python s48_brightness.py <ckpt> <out.json> dehaze,derain` |
| `scripts/dehaze_brightness/s48_bins.py` | T1 intensity/A/β bins: `python s48_bins.py <ckpt>` |
| `scripts/dehaze_brightness/gt_haze.py` | T7. Set env `S` to the folder holding `s48_brightness.json`; writes `gt_haze.json` there |
| `scripts/dehaze_brightness/haze_domain.py` | T5 dataset statistics (CPU) |
| `scripts/dehaze_brightness/haze_strip.py` | T6: `python haze_strip.py <names,comma-sep> <out.png> <S48 ckpt>` (CPU) |
| `scripts/dehaze_brightness/cdd_bright.py` / `cdd_bright_cpu.py` | T8 (GPU / CPU, every 4th image) |
| `reports/dehaze_brightness/rescore_90k.{md,json}` + `scripts/dehaze_brightness/rescore_all.py` | T10 (Codex) |
| `reports/dehaze_brightness/rescore_realhaze.{md,json}`, `realhaze_strip.png` | T11 |
| `scripts/dehaze_brightness/prepare_realhaze.py`, `rescore_realhaze.py` | T11: `python -m scripts.dehaze_brightness.prepare_realhaze` then `... .rescore_realhaze`, from the repo root (both refuse to overwrite outputs) |
| `data/raw/dehaze_real/` (zips + `SOURCES.md`), `data/test/dehaze/{ohaze,nhhaze}/` | T11 data, with URLs, sizes, sha256, terms |
| `reports/dehaze_brightness/labelling/` (`label.html`, `img/`, `key.csv`, `rater_kit.zip`) + `scripts/dehaze_brightness/merge_labels.py` | Step 0.2 / 1.1 blind labelling kit (Codex). Rater copy sent to `FYP/Workspace/Nuwan/Research/dehaze_labelling/` |
| `reports/dehaze_instability.md` | T2 prior analysis |
| `FYP/Workspace/Nuwan/Research/s47_s48_tradeoff/` | T3 Codex audit and its PLAN.md |

Scripts were written as one-off diagnostics and take checkpoint paths as arguments. They import from the
repo, so run them from any directory with the `adair-distill` env. GPU runs on devon must leave room for
the training jobs: check `nvidia-smi` first, or use the CPU variants.
