# B2 design: Mean-Orthogonal Correction Escrow (MOCE)

## Idea

MOCE adds a small correction path across the two finest decoder stages while retaining both NAFBlock pairs. D2 predicts a three-channel, half-resolution spatial correction; D1 supplies a full-resolution confidence map. Their product is **mean-centered after gating**, so this path can change spatial structure but cannot change the image’s mean RGB value. A separate three-channel prediction from pooled D2 features owns that global offset. This division follows the measured broad rain ghosts and dehaze colour offset (`DIAGNOSIS.md:27-33`) without making the full-resolution decoder wider. Both correction projections are zero-initialised, so an S48 checkpoint produces exactly the same output at initialization.

```text
D2 output, 48×128×128 ── 1×1 → DW 5×5 → 1×1 ── resize ×2 ─┐
       │                         RGB spatial proposal         × ─ mean ─┐
       └────────── GAP → 1×1 ───────── RGB offset ────────────────────────┼→ add to S48 RGB
D1 output, 24×256×256 ───── 3×3 → sigmoid ─ confidence ────┘             │
                                                  spatial, zero-mean ──────┘
```

At a 256×256 input, let `F₂ ∈ R[B,48,128,128]`, `F₁ ∈ R[B,24,256,256]`, and the existing S48 output `Y₀ ∈ R[B,3,256,256]`. With hidden width 24:

```text
T = Conv1×1₍₂₄→₃₎(DWConv5×5₍₂₄₎(Conv1×1₍₄₈→₂₄₎(F₂)))
                                                        [B,3,128,128]
A = sigmoid(Conv3×3₍₂₄→₁₎(F₁))                         [B,1,256,256]
Q = ResizeNearest₂(T) ⊙ A                              [B,3,256,256]
S = Q − GAP(Q)                                          [B,3,256,256]
B = Conv1×1₍₄₈→₃₎(GAP(F₂))                              [B,3,1,1]
Y = Y₀ + S + B                                         [B,3,256,256]
```

`GAP(S)=0` in real arithmetic, regardless of the confidence map. Centering **after** multiplication matters: centering `T` first would allow `A` to reintroduce an image-wide offset. The two RGB projections are zero-initialised; at initialization `T=B=0`, hence `Y=Y₀`. The D1 confidence projection is initially ordinary random weights: it receives gradients once `T` learns, while both zero-initialised projections receive gradients immediately.

## Three mechanisms considered and literature check

| Candidate tied to diagnosis | Closest work found by live search | Decision |
|---|---|---|
| **Directional disagreement scan:** elongated D2 filters compare local structure with its surround before D1 fusion; targets the approximately 74% of derain error on streak pixels (`DIAGNOSIS.md:28-30`). | [Central-Surrounding Synergistic Convolution](https://ojs.aaai.org/index.php/AAAI/article/view/32693) already combines difference and addition responses for streaks and accumulation; [RAINet](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/ell2.70471) uses directional convolutions and strip pooling; S48 already has oriented streak gates (`student_v3.py:372-383`). | Drop. A standalone directional mixer would be a variation of established components. |
| **Global RGB anchor:** D2’s pooled features directly predict an additive RGB offset; targets the 97.7% low-frequency dehaze error and similar dense/light haze MSE (`DIAGNOSIS.md:31-32`). | [DiffColor](https://arxiv.org/abs/2501.04740) has global colour correction; [TLC](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670053.pdf) studies pooled statistics and crop/full-image shift. S51-GSCA already supplies global channel scaling (`GSCA_MATH_AND_PREREG.md:15-38`). | Drop as a standalone idea. Direct offset differs from S51 scaling, but global colour correction is established. |
| **Mean-orthogonal correction escrow:** D2 proposes spatial RGB correction, D1 vets it, the gated result is mean-centered, and an independent D2 head owns the RGB mean. Targets broad streak ghosts **and** global haze offset (`DIAGNOSIS.md:27-32`). | [MPRNet](https://openaccess.thecvf.com/content/CVPR2021/papers/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.pdf) propagates coarse restoration information; [MSDT](https://ojs.aaai.org/index.php/AAAI/article/view/27865) gates inter-scale derain features; [Easing Color Shifts in Score-Based Diffusion Models](https://arxiv.org/abs/2306.15832) predicts a separate spatial-mean component. | Keep. The proposed relationship is the **post-gate mean projection plus independently predicted RGB offset in a two-stage restoration decoder**. None of these sources establishes that complete operation. This is a bounded novelty claim from the searched work, not a claim of exhaustive priority. |

The selected design uses familiar convolutions, a gate, and pooling as components. Its testable architectural claim is the ownership constraint `GAP(S)=0`: spatial rain correction cannot silently become the haze colour correction. It also gives separate measurements for spatial and global contributions.

## Placement, cost, and expected effect

Read D2 after `decoders.2` and its existing gates, and D1 after `decoders.3` and its existing gates (`student_v3.py:596-619`). Apply MOCE to the padded RGB output just before the existing crop (`student_v3.py:621-623`). The D2/D1 stage ablations are the largest derain losses, −10.65/−17.18 dB, and they hold only about 75k parameters (`DIAGNOSIS.md:11-12,18-25`). Their effective receptive field is already near-global (`DIAGNOSIS.md:43`), so MOCE spends compute on a correction path rather than another receptive-field expansion. Keep the measured-useful streak gates (`DIAGNOSIS.md:14`). Leave strip-gate removal for a separate controlled ablation despite their approximately zero measured contribution (`DIAGNOSIS.md:15`).

Counts below include convolution multiply-accumulates at 256×256, batch 1, and convolution biases in parameter counts. Elementwise operations, pooling, and resize are excluded from the MAC proxy. The NAFBlock-pair parameter comparison assumes two affine parameters per channel in each of its two norms, as in the supplied `NAFBlock` structure (`nafnet.py:111-142`).

| Stage | Existing NAFBlock pair | MOCE addition | Pair plus MOCE |
|---|---:|---:|---:|
| D2, 48×128² | 35,424 params; 0.481301 GMAC | 2,022 params; 0.029885 GMAC | 37,446 params; 0.511186 GMAC |
| D1, 24×256² | 9,648 params; 0.509609 GMAC | 217 params; 0.014156 GMAC | 9,865 params; 0.523765 GMAC |
| **Total** | **45,072 params; 0.990910 GMAC** | **2,239 params; 0.044040 GMAC** | **47,311 params; 1.034950 GMAC** |

The D2 addition comprises 48→24 pointwise, 24-channel depthwise 5×5, 24→3 pointwise, and pooled 48→3 pointwise convolutions. D1 adds a 24→1 3×3 convolution. MOCE consumes about 12.6% of the allowed **+0.35 GMAC** decoder-change ceiling. That MAC margin does not establish the **+15% over 4.84 ms** phone-latency limit; the exported whole model must be timed on Galaxy S24 INT8.

The expected derain effect is reduced MSE on the diagnosis-defined streak mask, especially broad ghosts. D2’s half-resolution proposal can express coarse and part of the mid-frequency correction; D1’s full-resolution gate can locate where to apply it. No gain is assumed. As scale context only, if streak pixels contain 74% of baseline derain MSE (`DIAGNOSIS.md:28-30`), reducing **that component alone** by 10% would change total MSE by 7.4%, equivalent to approximately +0.33 dB. This is a hypothetical calculation, not a predicted result. The RGB-offset branch can address a scene-wide colour bias, but cannot express a smoothly varying haze field by itself. The spatial branch can contribute that field. For denoising, exact identity at initialization and the mean constraint reduce initial disruption; they do not guarantee no regression after training.

## Pre-registered reading rule

Use the same S48 checkpoint type, EMA evaluator, validation sets, steps, crop policy, and seed as the diagnosis (`DIAGNOSIS.md:1-4`). Compare iteration-matched S48 and MOCE; do not compare the diagnosis’s EMA figures with `last.pth` figures from another report. **Before reading MOCE validation**, calculate each task’s S11 seed spread at the matched step as `max(seed PSNR) − min(seed PSNR)` from S11’s recorded validation histories. Its numerical values are absent from the supplied bundle, so none is asserted here.

A lead at 90k requires derain gain greater than both **+0.20 dB** (the existing S51 derain bar, `GSCA_MATH_AND_PREREG.md:133-135`) and S11’s derain seed spread. A dehaze lead instead requires full-SOTS gain greater than both **+0.30 dB** (the existing S51 dehaze bar, `GSCA_MATH_AND_PREREG.md:136-141`) and S11’s dehaze spread, with a lower absolute per-image RGB mean bias on the same clear-GT subset. Either lead also requires denoise to remain within S11’s denoise seed spread of S48. Report the diagnosis-defined streak-mask MSE, off-mask MSE, low/mid/high error energy, predicted `B`, `GAP(S)`, and whole-model INT8 phone latency. A single-seed lead is provisional; repeat with two further seeds before claiming an improvement.

The cheapest mechanism screen is a **read-only inference pass** using S48’s saved model and the same validation samples: project its RGB error onto a constant RGB component plus nearest-upsampled 2×2-block RGB means, and report how much streak-mask and dehaze error that restricted correction could remove. Stream aggregates to a small JSON file in `reports/decoder_block/`; do not cache features or images. If even this oracle shows negligible relevant headroom, the proposed low-cost correction path has weak justification. A positive oracle is only a capacity check, not a measured model gain.

Risks: D1’s scalar confidence cannot choose different locations independently for R/G/B; the direct global offset may inherit crop/full-image statistic shift identified by [TLC](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670053.pdf); centering is exact on the padded tensor, while cropping an irregular-size output can slightly change the cropped mean; INT8 reduction and resize overhead may cost more latency than the MAC count suggests.

