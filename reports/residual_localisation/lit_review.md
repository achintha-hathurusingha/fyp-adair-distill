# Where does the residual degradation remain? A literature review

2026-09-26. Web-sourced. Four parallel searches, each paper checked against its primary source: arXiv, CVF, OpenReview, a publisher page, or the authors' PDF. Claims are tagged **[literature]**, **[measured here]**, **[theory]** or **[inference]**. Every number was read in the source unless it is marked *unverified*. No training run was started.

This review builds on, and does not repeat:
- [`reports/bibliography.md`](../bibliography.md)
- [`reports/freq_spatial_review/review.md`](../freq_spatial_review/review.md)
- [`cvpr2027/lit/sequential_band_removal.md`](../../cvpr2027/lit/sequential_band_removal.md)
- [`cvpr2027/lit/frequency_blocks_review.md`](../../cvpr2027/lit/frequency_blocks_review.md)

---

## Bottom line

> **Update after measurement (same day, [`results.md`](results.md)).** Point 1's lead hypothesis, that the derain gap is background reconstruction, is **rejected**.
> - About 80 % of the recoverable derain dB sits on rain-covered, textured pixels, in vertical structure at 2–16 px.
> - The rain-free background is within ~0.25 dB of the teacher.
> - The absence of a veil is confirmed.

1. **Rain100L contains no rain accumulation.** It is additive (`O = B + S`), with one near-fixed streak type ([JORDER]; [Yang TPAMI 2020]). The explanation we have been using for the derain gap — "75 % of the excess is in low frequencies, i.e. rain accumulation" (`sequential_band_removal.md` §5.5) — therefore cannot apply to our benchmark.
   - Our own measurement already said the derain residual is not a veil: removing everything coarser than 64 px buys only +0.14 dB.
   - The literature points to **background reconstruction** at ~4–32 px scales as the likely home of the derain gap. Gu et al. [Slacking Off] give a ready-made test that splits the error between streak pixels and background pixels.
2. **The measurement to run next is a diagnostic, not a new block.** Four cheap, inference-only diagnostics (§6) would locate the residual by region, scale, orientation and error type. The literature supplies an exact method for each.
3. **The fixes with evidence behind them are training-recipe and data changes, not architecture.**
   - On our exact 3-task benchmark, training-only changes move Rain100L by +2.1 to +3.1 dB: per-task loss weighting [TUR], pretraining [DCPT], sequential task scheduling [MiOIR]. All three compare against published baselines, so schedule length is confounded — the same confound we measured ourselves.
   - Frequency and wavelet losses give +0.1 to +0.3 dB when they help, and they aim at high frequencies. Our derain gap is not there.
4. **Dehaze numbers need a different instrument.**
   - The dehaze veil is a "nonstructural" error in the sense of [Wang & Bovik 2009]. It dominates MSE and hides the structural error that SSIM sees.
   - In RESIDE-OTS the atmospheric light is a coarse achromatic scalar with 5 levels [RESIDE]. An error in it produces exactly the smooth field we measured.

---

## 1. What we have already measured

All **[measured here]**, from clean re-scores or completed runs.

| # | Finding | Number |
|---|---|---|
| M1 | The derain gap is the only large one | S11-W24-KD 3-seed derain 36.143 vs teacher 38.641 (**−2.50 dB**). Denoise −0.31 (real, 26× its seed SD). Dehaze −0.07 PSNR, but behind by SSIM (0.9749 vs 0.9785) |
| M2 | Two parts to the derain gap | interference **1.51** + specialist gap **0.99** ≈ observed 2.42 dB (S22-DR1T-W24) |
| M3 | Derain excess by FFT band | student-minus-teacher error 20.1 / 55.1 / 15.5 / 7.9 / 1.3 / 0.1 % over 6 radial bands (b0 = periods ≥ 8.5 px, b1 = 4.2–8.5 px). *Coarse: 24 images, 128-px crops* (`scripts/error_spectrum.py`) |
| M4 | The derain residual is **not** a veil | removing residual structure coarser than 64 px: derain **+0.14 dB** (32 px: +0.28), dehaze **+7.58 dB** ([`dehaze_instability.md`](../dehaze_instability.md)) |
| M5 | The dehaze residual **is** a veil | 78.3 % of residual energy is in 64-px block means. One offset per image gives +2.29 dB (median +1.50). The student is too dark (mean offset +0.019). PSNR tracks brightness error at r = −0.9905. The teacher leaves more veil (+2.71 dB) |
| M6 | Orientation blind spot | at 45° the student recovers only 2.73 dB, vs 7.46 dB at 0°, at matched input difficulty. Specialists keep 4.3–5.5 dB off-axis |
| M7 | Gradient magnitude, not conflict | per-task gradient cosines ≈ 0. Dehaze/derain gradient norm is 25–54× in the encoder, so derain gets 1.8–3.5 % of the encoder update |
| M8 | Only recipe changes moved derain | schedule 180k **+0.52**; loss weight 4 **+0.47** (dehaze −0.77); 50 % derain sampling **+0.43** |
| M9 | Representation changes | twelve were null or negative (frequency blocks, global context, cascade, routing, FiLM, PAFB ×4). So were the low-frequency loss S19 and the mean-brightness loss S26 |
| M10 | Tiny derain corpus | 200 pairs. The derain-only student peaks at ~27k iterations, then declines |

Floors: cross-seed SD ≈ 0.01 dB denoise, 0.06–0.08 derain, 0.26–0.47 dehaze.

---

## 2. A correction to our own record: Rain100L has no accumulation

- **[literature]** JORDER, which created Rain100L/H: Rain100L has "only one type of rain streak"; Rain100H has "five streak directions". Streaks are rendered as photorealistic streaks or "sharp line streaks along a certain direction with a small variation" [JORDER].
- **[literature]** The Yang et al. TPAMI survey states Rain100L was synthesised with the additive model `O = B + S` [Yang TPAMI 2020]. (This also confirms our earlier finding that screen-blend synthesis does not match Rain100L.)
- **[literature]** The accumulation/vapour literature is about *real* or vapour-heavy data:
  - [Hu CVPR 2019]: existing derainers "tend to miss out the fog".
  - [Wang ECCV 2020]: on the vapour-heavy Rain-II set, jointly estimating the atmospheric light takes 28.57 → 33.86 dB, and the vapour branch only adds 33.86 → 34.42. On the streak set Rain-I the vapour branch adds 31.30 → 31.34.
  - [Ba ECCV 2022]: synthetic-trained MPRNet barely changes real dense-accumulation scenes (input 20.87, output 21.38, a real-trained model 24.78).
- **[inference]** AFENet's DCT result (accumulation in low frequencies) measures *degradation energy on rain with accumulation*. It cannot explain a student-minus-teacher error on a benchmark that has no accumulation. §5.5 and point 4 of the conclusions in `sequential_band_removal.md` should be revised.
  - Together with M4, the derain excess sits at roughly **4–32 px**.
  - The natural candidates are background texture and structure under and around the streaks, or streak bodies that were only partly removed. That is exactly the split §6-D1 measures.

---

## 3. The diagnostic toolbox

| Tool | What it localises | Exact / additive? | Pitfall for us | Source |
|---|---|---|---|---|
| **Streak/background mask split** (E_R / E_B) | rain pixels vs background pixels | exact partition of the squared error | the mask threshold is a choice; report two | [Slacking Off] |
| **Orthonormal wavelet decomposition of the error** (Haar, J = 4) | scale × orientation (LH / HL / HH) × position | **exact** (Parseval) and additive, like our FFT bands, plus orientation and location | on dehaze the veil dominates every band; remove the per-image gain/offset first | [theory]; analogous per-subband analysis of rain distortion: CWP-Net (LL and LH "distortion-severe" for rain) [CWP-Net] |
| **Local-complexity strata** (flat vs textured) | where headroom remains | exact partition | define strata on ground truth, never on output | [Levin 2012]; [Chatterjee 2010] |
| **SSIM l·c·s maps** | veil (l) vs contrast loss (c) vs structure (s) | multiplicative, **not** additive | per-component maps, not the pooled score | [Wang TIP 2004]; [Wang & Bovik 2009] |
| HaarPSI, CW-SSIM | structural error, blind to luminance/shift | no | zero-mean Haar filters cannot see a constant offset [inference]; good as a veil-blind check | [HaarPSI]; [Wang & Bovik 2009] |
| **CEM** (patch-swap causal effect) | which input regions help or mislead a given output region | causal; not additive | cost scales with the number of regions | [CEM] |
| **FAIG** (filter attribution) | which ~1 % of filters do each degradation, and their overlap | no | needs a baseline model (e.g. an early checkpoint) | [FAIG] |
| Jacobian rows / adaptive filters | effective filter size and shape at a pixel | exact only for bias-free networks | NAFNet has biases, so the result is approximate | [Mohan ICLR 2020]; [Kadkhodaie ICLR 2024] |
| LAM, CHI clustering, SRGA | context used, degradation clustering, train/test drift | no | LAM's blur baseline is SR-specific | [LAM]; [Liu 2021]; [SRGA] |

**[literature]** Wang & Bovik: at equal MSE (306–313), SSIM ranges 0.576–0.987. Luminance, contrast and gamma changes are "nonstructural"; noise and blur are "structural" [Wang & Bovik 2009]. That is the dehaze situation: an MSE-dominant nonstructural veil (M5) masking structural error that only SSIM registers.

**[literature]** No paper was found that decomposes a restoration model's *residual* (output − ground truth) by wavelet subband. The closest analyses decompose the *degradation*: CWP-Net, AFENet. A per-subband residual analysis across seeds would therefore be new, and cheap to defend.

---

## 4. What the literature says about where the residual remains

### Deraining
- **[literature]** Networks learn whichever component is less complex. With few backgrounds they learn the background; with many they memorise the rain. "256 background images can already yield a satisfactory background reconstruction" [Slacking Off]. A follow-up finds capacity is not the cause: "the relative complexity between the background and rain determines the network behavior" [Hu 2025].
  - **[inference]** Our 200 backgrounds sit at that threshold. This makes background reconstruction a live candidate for where the gap lives, and data (not blocks) the lever.
- **[literature]** Orientation: rain trained at ±5° fails on unseen rain; ±70° stays robust [Slacking Off]. Rain100L is a single streak type [JORDER]. This matches M6. It matters for real use, not for the Rain100L score, because the teacher trained on the same 200 pairs.
- **[literature]** Rain100L is close to saturated: "gaps between RESCAN, PReNet and JORDER-E are considerably close" [Yang TPAMI 2020]. Sources disagree on its training size (200 vs 1,800). Our split (200 pairs, 0/200 content overlap with the test set) matches AdaIR's.

### Dehazing
- **[literature]** RESIDE-OTS is 2,061 scenes × 7 β × 5 achromatic A ∈ [0.8, 1.0] = 72,135 images. PSNR/SSIM are "poorly aligned" with other quality measures [RESIDE].
  - **[theory]** From `I = J·t + A(1−t)`, an error in the estimated A produces a smooth error field ∝ (1−t)/t. That is the smooth, brightness-dominated residual of M5.
- **[literature]** DehazeFormer:
  - LayerNorm "discards relative brightness and contrast"; its RescaleNorm beats it 34.85 vs 34.45 dB (SOTS-indoor).
  - PSNR tracks brightness/colour estimation; SSIM tracks high-frequency structure.
  - SOTS-outdoor results "reflect more the network's convergence speed".
  
  **[inference]** Our deep stages use LayerNorm2d. Our norm-swap arm moved dehaze −0.47 dB in the predicted direction, but that is inside the widened dehaze floor.
- **[literature]** Haze is "mainly manifested in the amplitude spectrum", i.e. illumination and contrast [FSDGN].

### Denoising
- **[literature]** The remaining headroom is in flat/smooth regions: "can be improved mostly in flat areas and less in textured ones", worth an extrapolated 0.5–1 dB [Levin 2012]. Texture-rich images are already "close to the limit" [Chatterjee 2010]. Larger support is needed to capture it [Levin & Nadler 2011]. A learned MLP beat the Chatterjee bound at σ = 25 [Burger 2012].

### All-in-one: why deraining is starved
- **[literature]** Mixed training costs deraining the most:
  - SwinIR single-task 41.45 → mixed 34.38. Training tasks in sequence recovers it to 36.69 (37.84 with prompts).
  - The best orders learn detail tasks first and "global luminance" tasks (dehaze, low-light) last [MiOIR].
  - Mixed training loses up to 2.54 dB; grouping similar degradations cuts that to ≤ 0.57 [GRIDS].
- **[literature]** Per-task learned loss weighting on **our exact benchmark**:
  - AirNet Rain100L 34.90 → 38.04, PromptIR 36.37 → 38.57, dehaze +0.6 to +2.5, denoise +0.05–0.09.
  - Its uncertainty maps highlight "rain streaks, remote haze, and textured regions" [TUR].
  - *Confound:* baselines are the originally published numbers (AirNet retrained for 250 epochs).
- **[literature]** Pooled multi-task training lets some tasks dominate "by providing stronger gradients". Setting each task's batch share ∝ 1/PSNR gives +0.10 to +0.18 dB; static hard mining overfits [On-Demand Learning].
  - **[inference]** This is M7 exactly: orthogonal gradients with a 25–54× magnitude gap. It calls for magnitude rebalancing (TUR, GradNorm, gap-keyed batch share), not conflict surgery like PCGrad. No published PCGrad/Nash-MTL numbers exist for this benchmark.
- **[literature]** Patch-swap analysis finds that multi-task training leaves deraining's context use "the same" [CEM]. This points again to optimisation and data rather than receptive field.

---

## 5. Interventions with measured evidence

| Intervention | Measured effect | Confound / caveat | Fit to our gap |
|---|---|---|---|
| Per-task learned loss weights [TUR] | Rain100L +2.2 to +3.1 dB (our benchmark) | vs published baselines | **high**: replaces our fixed derain weight 4 (+0.47 / dehaze −0.77) |
| Degradation-classification pretraining [DCPT] | PromptIR Rain100L 36.37 → 38.43 | 750k-iteration fine-tuning | high but costly |
| Sequential / ordered task schedule [MiOIR] | derain +2.3 dB (SwinIR, 7 tasks) | 7-task setting | high, cheap |
| Stronger recipe, plain U-Net [Jiao 2025] | Rain100L 39.12 > AdaIR 38.64 | no ablation | supports "regime" |
| Longer training [RCAN-it] | 2× iterations +0.05 (SR); "underfitting is still the main problem" | SR | consistent with our +0.52 |
| Generative rain augmentation from the same 200 pairs [VRGNet] | Rain100L +0.33 to +0.50 | single runs | **high** if D1 finds a background or streak-diversity gap |
| Additive, rotated real streaks [RainMix] | Rain100H 30.35 → 31.02 | Rain100H | orientation robustness (M6) |
| Up-weight uncertain pixels [UDL] / hardest patches [SamplingAug] | SR +0.10–0.46 / +0.15–0.40 | SR; down-weighting *hurts* (−1.36) | medium: after D1 localises the error |
| Masked pretraining for tiny data [MIT] | SIDD with 2 pairs 38.36 → 39.11 | transformer-specific parts | medium |
| Frequency/wavelet loss | +0.09 (Rain100L, FreqMamba), +0.25 (Rain100H), +0.3 (dehaze), SR ≤ +0.14; several negative (Fourier −0.24; FFL below MSE; 2-level SWT −0.57) | all single-run; aimed at high frequencies | **low**: our excess is not high-frequency |
| Wavelet architecture blocks | 0–0.5 dB at matched parameters; WaveDH's non-wavelet hyperparameters move 0.8 | single-run | **low** (consistent with our 12 nulls) |

**Recorded prediction, from the literature, before the result:** S39-FOCALFREQ will change derain by **≤ +0.1 dB**, inside the floor.
- FFL has no restoration evidence in its own paper [FFL].
- The one independent restoration test puts it below MSE/Charbonnier [GFL].
- An FFT loss on Rain100L gives +0.09 [FreqMamba].

---

## 6. Recommended plan

### Diagnostics first
All four are inference only, run on CPU pinned to devon's healthy cores. Models: teacher, S11-W24-KD seeds 0/1/2, S11-W24-KD-LONG, S22-DR1T-W24. Estimate: 1–2 CPU-hours, no training.

- **D1 — streak vs background split** [Slacking Off].
  - Mask = |rainy − GT| > τ (two values of τ).
  - Per image, split the student and teacher error into E_R and E_B, and repeat M3's bands inside and outside the mask.
  - **This decides the direction.**
    - **H1, background:** excess mostly outside the mask, at 4–32 px. Fix with more backgrounds (additive Rain100L-style streaks on BSD400/WED backgrounds), VRGNet/RainMix-style augmentation, and TUR/schedule.
    - **H2, leftover streaks:** excess on the mask, correlated with the rain layer. Fix with mask/uncertainty-weighted loss (UDL, up-weight only) and orientation-diverse additive rain.
- **D2 — orthonormal Haar wavelet decomposition** of student-minus-teacher error, per task.
  - J = 4: the harness crop to a multiple of 16 allows exactly four levels, i.e. 2 / 4 / 8 / 16 px plus LL.
  - Orientation: LH / HL / HH. Near-vertical Rain100L streaks load HL.
  - Report per band: the error share of each model, and the dB recovered if the student matched the teacher in that band alone, computed per image in the harness's per-image-mean PSNR currency.
  - Seed SD across 3 seeds; flag only bands whose excess is > 2 SD.
  - **Dehaze:** first fit and remove a per-image gain + offset (reported separately as "veil dB"), then decompose what is left.
  - **[inference, our proposal]** Within each band, regress the error on the degradation (input − GT) and on the ground-truth band. A positive coefficient on the degradation means leftover degradation; a negative coefficient on the ground truth means lost detail. The framing borrows "detail losses vs additive impairments" (Li et al., TMM 2011; abstract only).
- **D3 — local-complexity strata** (terciles of ground-truth gradient magnitude) for denoise and for the derain background [Levin 2012].
- **D4 — SSIM l / c / s maps** for dehaze, to show how much of the student's SSIM deficit is contrast (c, residual haze) vs structure (s) once the veil (l) is set aside [Wang TIP 2004; DehazeFormer].

Optional mechanism checks, if D1/D2 leave it ambiguous:
- CEM, student vs teacher, on derain regions [CEM]
- FAIG, to find the derain filters and their overlap with dehaze filters (tests the interference picture at filter level) [FAIG]

### Then one intervention, chosen by D1
Candidates, in order of evidence × cost:
1. TUR-style learned per-task weights, with the 180k schedule.
2. Background/data augmentation for derain (additive, orientation-diverse).
3. MiOIR task ordering.
4. Hard-pixel up-weighting, only if D1 says H2.

Each has a pre-registered **per-task** bar, 3 seeds for any dehaze claim, and no new architecture blocks.

---

## 7. References (verified)

**Diagnostics and quality measures**
- [Wang & Bovik 2009] Wang & Bovik. Mean squared error: Love it or leave it? IEEE SPM 2009. https://doi.org/10.1109/MSP.2008.930649
- [Wang TIP 2004] Wang et al. Image quality assessment: from error visibility to structural similarity. IEEE TIP 2004. https://doi.org/10.1109/TIP.2003.819861
- [HaarPSI] Reisenhofer et al. A Haar wavelet-based perceptual similarity index. SP:IC 2018. https://arxiv.org/abs/1607.06140
- [Chatterjee 2010] Chatterjee & Milanfar. Is denoising dead? IEEE TIP 2010. https://doi.org/10.1109/TIP.2009.2037087
- [Levin & Nadler 2011] Natural image denoising: optimality and inherent bounds. CVPR 2011. https://webee.technion.ac.il/people/anat.levin/papers/LbDenoise-LevinNadlerCVPR11.pdf
- [Levin 2012] Levin, Nadler, Durand & Freeman. Patch complexity, finite pixel correlations and optimal denoising. ECCV 2012. https://link.springer.com/chapter/10.1007/978-3-642-33715-4_6
- [Burger 2012] Burger et al. Image denoising with multi-layer perceptrons, part 1. arXiv 2012. https://arxiv.org/abs/1211.1544
- [Mohan ICLR 2020] Robust and interpretable blind image denoising via bias-free CNNs. https://arxiv.org/abs/1906.05478
- [Kadkhodaie ICLR 2024] Generalization in diffusion models arises from geometry-adaptive harmonic representations. https://arxiv.org/abs/2310.02557

**Attribution and generalisation**
- [LAM] Gu & Dong. Interpreting Super-Resolution Networks with Local Attribution Maps. CVPR 2021. https://arxiv.org/abs/2011.11036
- [Liu 2021] Liu et al. Discovering Distinctive "Semantics" in Super-Resolution Networks. arXiv 2021. https://arxiv.org/abs/2108.00406
- [SRGA] Liu et al. Evaluating the Generalization Ability of Super-Resolution Networks. TPAMI 2023. https://arxiv.org/abs/2205.07019
- [CEM] Hu et al. Interpreting Low-level Vision Models with Causal Effect Maps. arXiv 2024 (TPAMI 2025 per the authors). https://arxiv.org/abs/2407.19789
- [FAIG] Xie et al. Finding Discriminative Filters for Specific Degradations in Blind SR. NeurIPS 2021. https://arxiv.org/abs/2108.01070
- [Slacking Off] Gu et al. Networks are Slacking Off: Understanding Generalization Problem in Image Deraining. NeurIPS 2023. https://arxiv.org/abs/2305.15134
- [Hu 2025] Hu et al. Revisiting the Generalization Problem of Low-level Vision Models Through the Lens of Image Deraining. arXiv 2025. https://arxiv.org/abs/2502.12600

**Rain and haze structure, benchmarks and data**
- [JORDER] Yang et al. Deep Joint Rain Detection and Removal from a Single Image. CVPR 2017. https://arxiv.org/abs/1609.07769
- [Yang TPAMI 2020] Yang et al. Single Image Deraining: From Model-Based to Data-Driven and Beyond. TPAMI 2020. https://arxiv.org/abs/1912.07150
- [Wang ECCV 2020] Wang et al. Rethinking Image Deraining via Rain Streaks and Vapors. https://arxiv.org/abs/2008.00823
- [Hu CVPR 2019] Hu et al. Depth-attentional Features for Single-image Rain Removal. CVPR 2019 (CVF open access)
- [Ba ECCV 2022] Ba et al. Not Just Streaks: Towards Ground Truth for Single Image Deraining. https://arxiv.org/abs/2206.10779
- [PReNet] Ren et al. Progressive Image Deraining Networks. CVPR 2019. https://arxiv.org/abs/1901.09221
- [VRGNet] Wang et al. From Rain Generation to Rain Removal. 2021. https://arxiv.org/abs/2008.03580
- [RainMix] Guo et al. EfficientDeRain. AAAI 2021. https://arxiv.org/abs/2009.09238
- [RESIDE] Li et al. Benchmarking Single-Image Dehazing and Beyond. IEEE TIP 2019. https://arxiv.org/abs/1712.04143
- [DehazeFormer] Song et al. Vision Transformers for Single Image Dehazing. IEEE TIP 2023. https://arxiv.org/abs/2204.03883
- [FSDGN] Yu et al. Frequency and Spatial Dual Guidance for Image Dehazing. ECCV 2022 (ECVA)
- [CWP-Net] Wang et al. All-in-One Image Restoration via Causal-Deconfounding Wavelet-Disentangled Prompt Network. IEEE TIP 2026. https://arxiv.org/abs/2603.03839

**All-in-one training and recipe**
- [MiOIR] Kong et al. Towards Effective Multiple-in-One Image Restoration: A Sequential and Prompt Learning Strategy. arXiv 2024. https://arxiv.org/abs/2401.03379
- [GRIDS] Cao et al. GRIDS: Grouped Multiple-Degradation Restoration with Image Degradation Similarity. ECCV 2024. https://arxiv.org/abs/2407.12273
- [TUR] Wu et al. Debiased All-in-one Image Restoration with Task Uncertainty Regularization. AAAI 2025. https://ojs.aaai.org/index.php/AAAI/article/view/32905
- [DCPT] Hu et al. Universal Image Restoration Pre-training via Degradation Classification. ICLR 2025. https://arxiv.org/abs/2501.15510
- [Jiao 2025] Jiao et al. Unleashing Degradation-Carrying Features in Symmetric U-Net. arXiv 2025. https://arxiv.org/abs/2512.10581
- [RCAN-it] Lin et al. Revisiting RCAN: Improved Training for Image Super-Resolution. arXiv 2022. https://arxiv.org/abs/2201.11279
- [MIT] Chen et al. Masked Image Training for Generalizable Deep Image Denoising. CVPR 2023. https://arxiv.org/abs/2303.13132
- [On-Demand Learning] Gao & Grauman. On-Demand Learning for Deep Image Restoration. ICCV 2017. https://arxiv.org/abs/1612.01380
- [UDL] Ning et al. Uncertainty-Driven Loss for Single Image Super-Resolution. NeurIPS 2021. https://proceedings.neurips.cc/paper/2021/hash/88a199611ac2b85bd3f76e8ee7e55650-Abstract.html
- [SamplingAug] Wang et al. SamplingAug. BMVC 2021. https://arxiv.org/abs/2111.15185

**Frequency and wavelet losses and blocks**
- [FFL] Jiang et al. Focal Frequency Loss for Image Reconstruction and Synthesis. ICCV 2021. https://arxiv.org/abs/2012.12821
- [Fuoli 2021] Fourier Space Losses for Efficient Perceptual Image Super-Resolution. ICCV 2021. https://arxiv.org/abs/2106.00783
- [GFL] Benjdira et al. Guided Frequency Loss for Image Restoration. arXiv 2023. https://arxiv.org/abs/2309.15563
- Korkmaz & Tekalp. Training Transformer Models by Wavelet Losses… CVPRW 2024. https://arxiv.org/abs/2404.11273
- Yang et al. Y-net (wavelet-SSIM loss, dehazing). ICASSP 2020. https://arxiv.org/abs/2003.13912
- [FreqMamba] Zou et al. FreqMamba (Rain100L FFT-loss ablation). arXiv 2024. https://arxiv.org/abs/2404.09476
- He et al. Dual-Path Coupled Image Deraining Network. arXiv 2024. https://arxiv.org/abs/2402.04855
- Zhu et al. WaMaIR. PRCV 2025. https://arxiv.org/abs/2510.16765
- Hwang et al. WaveDH. arXiv 2024. https://arxiv.org/abs/2404.01604
- Fu et al. DW-GAN. CVPRW 2021. https://arxiv.org/abs/2104.08911

## 8. Could not verify
- Art / "Harmony in Diversity" (ACM MM 2024): abstract only.
- MS-SSIM, CW-SSIM and VIF: bibliographic record only; CW-SSIM properties come via [Wang & Bovik 2009].
- Li et al. TMM 2011 (detail losses vs additive impairments): abstract snippet only.
- JORDER-E: snippets only.
- Figure-only values: CWP-Net per-subband PSNRs; MIT's in-distribution cost.
- Whether TUR and DCPT retrained their baselines on matched schedules: not stated in either paper.
- No published PCGrad, GradNorm or Nash-MTL numbers on the 3-task benchmark.
- No primary source documents the SOTS-outdoor/OTS overlap. Our own audit is the evidence.
- CVF PDFs returned 403; arXiv versions were read instead.
