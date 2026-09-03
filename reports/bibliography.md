# Bibliography — papers consulted in this project

Compiled 2026-09-04 by extracting every citation from `reports/`, `src/`, and the
`teacher-experiments/` record — not from memory — then extended with the targeted
literature review of 2026-09-04. Grouped by the decision each paper informed.

**88 works.**

---

## 1. The teacher, and all-in-one restoration

| Work | Venue | Role here |
|---|---|---|
| Cui, Zamir, Khan, Knoll, Shah & Khan. **AdaIR: Adaptive All-in-One Image Restoration via Frequency Mining and Modulation.** [arXiv:2403.14614](https://arxiv.org/abs/2403.14614) | ICLR 2025 | **The teacher.** Its Table-7 frequency claim (+1.58 dB) is what we disproved — the mask is mathematically zero below 256 px |
| Li et al. **All-in-One Image Restoration for Unknown Corruption** (AirNet) | CVPR 2022 | contrastive degradation conditioning |
| Potlapalli, Zamir, Khan & Khan. **PromptIR.** [arXiv:2306.13090](https://arxiv.org/abs/2306.13090) | NeurIPS 2023 | learnable-prompt conditioning |
| Luo et al. **DA-CLIP.** [arXiv:2310.01018](https://arxiv.org/pdf/2310.01018) | ICLR 2024 | vision-language degradation control |
| **Neural Degradation Representation Learning.** [arXiv:2310.12848](https://arxiv.org/pdf/2310.12848) | — | degradation representation |
| **Beyond Degradation Redundancy: Contrastive Prompt Learning.** [arXiv:2504.09973](https://arxiv.org/pdf/2504.09973) | 2025 | degradation codes are redundant — echoes our PCA-16 saturation |
| **Diffusion-based Degradation Synthesis for All-In-One Restoration.** [arXiv:2411.17687](https://arxiv.org/pdf/2411.17687) | CVPR 2025 | 550k synthetic samples — contrast to our 200-image rain corpus |
| Huang et al. **Degradation Frequency Curve (DFC).** [arXiv:2605.17506](https://arxiv.org/pdf/2605.17506) | 2026 | the DFC representation we reimplemented |
| **DRNet.** [arXiv:2605.08627](https://arxiv.org/abs/2605.08627) | — | capacity comparison vs AdaIR |
| **All-in-One Image Restoration survey.** [arXiv:2410.15067](https://arxiv.org/abs/2410.15067) | TPAMI 2025 | still lists task conflict as open |
| **SLER-IR.** [arXiv:2603.05940](https://arxiv.org/abs/2603.05940) | 2026 | uses GT-label oracle routing — same construct as our P1.0 oracle |

## 2. Backbone architecture

| Work | Venue | Role here |
|---|---|---|
| Chen, Chu, Zhang & Sun. **Simple Baselines for Image Restoration** (NAFNet). [arXiv:2204.04676](https://arxiv.org/abs/2204.04676) | ECCV 2022 | **the student backbone**; SimpleGate + SCA |
| Zamir et al. **Restormer.** [arXiv:2111.09881](https://arxiv.org/abs/2111.09881) | CVPR 2022 | origin of the teacher's MDTA attention |
| **A Comparative Study of Image Restoration Networks for Backbone Design.** [arXiv:2310.11881](https://arxiv.org/abs/2310.11881) | — | **independent corroboration**: NAFNet loses 1.7/2.9 dB on derain/dehaze, wins deblur — the evidence behind our per-task operators |
| Dauphin et al. **Gated Convolutional Networks.** [arXiv:1612.08083](https://arxiv.org/abs/1612.08083) | ICML 2017 | gating ancestry for SimpleGate |

## 3. Frequency-domain restoration

| Work | Venue | Role here |
|---|---|---|
| Cui et al. **Selective Frequency Network** (SFNet) | ICLR 2023 | closest prior art — FFT-free frequency selection |
| Cui et al. **Image Restoration via Frequency Selection** (FSNet). [arXiv:2407.08950](https://arxiv.org/pdf/2407.08950) | TPAMI 2024 | dynamic-filter `unfold` design we position against (19 export ops vs our 6) |
| Cui et al. **CSNet / Hybrid Frequency Modulation.** [IJCAI 2024](https://dl.acm.org/doi/10.24963/ijcai.2024/80) | IJCAI 2024 | same authors, channel-dim FFT |
| Chi, Jiang & Mu. **Fast Fourier Convolution.** | NeurIPS 2020 | FFT-in-network precedent |
| Chen et al. **Drop an Octave: Octave Convolution.** | ICCV 2019 | low/high branch exchange |
| Chen et al. **Frequency-Adaptive Dilated Convolution.** [arXiv:2403.05369](https://arxiv.org/abs/2403.05369) | CVPR 2024 | frequency-adaptive convolution |
| Liu et al. **Multi-level Wavelet-CNN.** [arXiv:1805.07071](https://arxiv.org/abs/1805.07071) | CVPRW 2018 | wavelet alternative to FFT |
| Rahaman et al. **On the Spectral Bias of Neural Networks.** [arXiv:1806.08734](https://arxiv.org/abs/1806.08734) | ICML 2019 | CNNs already favour low frequencies |
| **AnyIR: Spatial-Frequency Degradation Adaptation.** [arXiv:2504.14249](https://arxiv.org/html/2504.14249) | 2025 | nearest current neighbour |
| **Frequency Domain Task-Adaptive Network.** [Pattern Recognition 2024](https://www.sciencedirect.com/science/article/abs/pii/S0031320324008082) | PR 2024 | input-gated frequency reweighting — independent arrival at our band-gain idea |
| **Adaptive Hybrid Transformer with Frequency Attention.** [ISPRS 2025](https://isprs-archives.copernicus.org/articles/XLVIII-2-W9-2025/213/2025/) | 2025 | frequency attention + composite loss |
| **Frequency Enhancement for Image Demosaicking.** [arXiv:2503.15800](https://arxiv.org/html/2503.15800v1) | 2025 | learnable frequency selectors, DCT vs FFT |
| **SAGB / FaDeNet.** [arXiv:2606.24072](https://arxiv.org/pdf/2606.24072) | 2026 | **closest structurally** — anisotropic spatial filtering + frequency gating, but still a real FFT gate |

### ⚠️ Prior art that pre-empts the *general* FFT-free claim

| Work | Venue | Why it matters |
|---|---|---|
| Qin et al. **FcaNet: Frequency Channel Attention.** [arXiv:2012.11879](https://arxiv.org/abs/2012.11879) | ICCV 2021 | **Proved GAP is the lowest DCT coefficient** and built multi-spectral channel attention from fixed-basis spatial projections with **no FFT**. Pre-empts "a CNN can emit frequency information without an FFT" |
| **Learning in the Frequency Domain.** [arXiv:2002.12416](https://arxiv.org/abs/2002.12416) | CVPR 2020 | FFT-free frequency-domain learning, same year |

## 4. Classical signal processing — basis of the DFMG block

| Work | Venue | Role here |
|---|---|---|
| Freeman & Adelson. **The Design and Use of Steerable Filters.** | TPAMI 1991 | **theory behind the oriented-streak gate** |
| Burt & Adelson. **The Laplacian Pyramid.** | IEEE Trans. Comm. 1983 | multi-scale decomposition |
| Mallat. **A Theory for Multiresolution Signal Decomposition.** | TPAMI 1989 | wavelet foundation |
| Daugman. **2-D visual cortical filters.** | JOSA A 1985 | Gabor/oriented filter theory |
| Simoncelli & Freeman. **The Steerable Pyramid.** | ICIP 1995 | steerable multi-scale architecture |
| Rigamonti, Sironi, Lepetit & Fua. **Learning Separable Filters.** | CVPR 2013 / TPAMI 2015 | separable-filter learning |

## 5. Structured / fixed-basis filters — and why our V2 failed

*These motivated the basis-parameterised bank that **regressed derain by 0.18–0.26 dB** and was stopped. The second group explains why.*

| Work | Venue | Role here |
|---|---|---|
| Qiu, Cheng, Calderbank & Sapiro. **DCFNet: Decomposed Convolutional Filters.** [arXiv:1802.04145](https://arxiv.org/pdf/1802.04145) | ICML 2018 | **the design we implemented** — but validated only on CIFAR/ImageNet **classification**, never restoration or dense prediction |
| Jacobsen et al. **Structured Receptive Fields in CNNs.** | CVPR 2016 | fixed Gaussian-derivative basis — matches our oriented init |
| Weiler et al. **Learning Steerable Filters for Rotation Equivariant CNNs.** [CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Weiler_Learning_Steerable_Filters_CVPR_2018_paper.pdf) | CVPR 2018 | modern steerable-basis descendant |
| **Harmonic Networks (DCT basis).** [arXiv:2001.06570](https://arxiv.org/pdf/2001.06570) | — | fixed DCT basis |
| Luan et al. **Gabor Convolutional Networks.** [arXiv:1705.01450](https://arxiv.org/pdf/1705.01450) | — | Gabor-modulated filters |
| **RotDCF.** [arXiv:1805.06846](https://arxiv.org/pdf/1805.06846) | — | rotation-equivariant decomposition |

**Why the constraint hurt — the regime-boundary evidence:**

| Work | Finding |
|---|---|
| **FILTRA.** [arXiv:2105.11636](https://arxiv.org/abs/2105.11636) | steerable filters carry a real **disadvantage on high-frequency-texture data**; texture density predicts when the constraint bites |
| Wang et al. **Approximately Equivariant Networks.** [ICML 2022](https://proceedings.mlr.press/v162/wang22aa/wang22aa.pdf) | strict structured constraints **hurt when the true symmetry is imperfect**; relaxed variants close the gap. Rain is imperfectly oriented — curved, motion-blurred, continuously angled |
| **Efficient 3D Affinely Equivariant CNNs.** [arXiv:2402.16825](https://arxiv.org/abs/2402.16825) | fixed spherical Fourier–Bessel bases "often underperform" on dense-textured data; had to loosen the basis to recover accuracy |
| **Relaxed Equivariance via Multitask Learning.** [arXiv:2410.17878](https://arxiv.org/abs/2410.17878) | benefit of hard constraints shrinks as data grows |
| **Equivariance vs Augmentation for Spherical Images.** [arXiv:2202.03990](https://arxiv.org/abs/2202.03990) | same conclusion, different domain |

## 6. Oracle-vs-reachable gap

| Work | Finding |
|---|---|
| **Oracle Knowledge Distillation with NAS.** [arXiv:1911.13019](https://arxiv.org/abs/1911.13019) | an oracle target can **actively hurt** a student when it sits too far from what is learnable |
| **Decomposing the Router-to-Oracle Gap.** [arXiv:2607.03436](https://arxiv.org/html/2607.03436) | much of any oracle gap is **irreducible per-instance noise**, not predictor weakness |
| **Routing Manifold Alignment.** [arXiv:2511.07419](https://arxiv.org/html/2511.07419v2) | MoE routers sit 10–20% below oracle routing — small routers structurally cannot infer oracle-quality assignments |
| **CFNet.** [arXiv:2211.14576](https://arxiv.org/pdf/2211.14576) | *simple scalar* oracles (noise level) ARE nearly reachable — the contrast that explains why our per-image multi-band vector oracle is not |

## 7. Task interference in multi-task restoration

| Work | Venue | Finding |
|---|---|---|
| **Task-Adaptive Routing for medical restoration.** [arXiv:2405.19769](https://arxiv.org/abs/2405.19769) | 2024 | measures an explicit interference matrix confirming shared-parameter conflict |
| **DFPIR.** [arXiv:2505.12630](https://arxiv.org/abs/2505.12630) | CVPR 2025 | same diverging-gradient problem; +0.45 dB via feature perturbation |
| **MoCE-IR.** [arXiv:2411.18466](https://arxiv.org/abs/2411.18466) | CVPR 2025 | mixture-of-experts mitigation |
| **LoRA-IR.** [arXiv:2410.15385](https://arxiv.org/abs/2410.15385) | 2024 | adapter-based mitigation |
| **Gradient-as-Conditions / HOG.** [arXiv:2504.09377](https://arxiv.org/abs/2504.09377) | 2025 | gradient-feature conditioning |
| **Decoder-Free Distillation for Quantized Restoration.** [arXiv:2603.09624](https://arxiv.org/abs/2603.09624) | 2026 | documents an **"optimization tug-of-war"** between reconstruction and distillation losses — precedent for our KD-neutral-alone / −0.388-in-multitask split |
| Li et al. **Multi-Task Distillation: Mitigating Negative Transfer.** | ICIP 2021 | negative transfer in multi-task KD |
| Jacob et al. **Online KD for Multi-Task Learning.** | WACV 2023 | multi-task KD |

## 8. Capacity and scaling

| Work | Finding |
|---|---|
| **Pruning Overparameterized Multi-Task Networks (MIR-L).** [arXiv:2510.14463](https://arxiv.org/html/2510.14463) | compresses 35.6M→4.7M across derain/dehaze/denoise while matching baseline — **direct precedent that multi-task restoration nets carry excess width** |
| **Scaling Laws for Deep Learning Image Reconstruction.** [arXiv:2209.13435](https://arxiv.org/abs/2209.13435) | steep-then-flat once an error floor dominates |
| **Theoretical Insights into Overparameterized Multi-Task Learning.** [arXiv:2408.16939](https://arxiv.org/abs/2408.16939) | conflict/collaboration only visible at *limited* capacity |
| **Capacity and Redundancy Trade-offs in MTL.** [arXiv:2607.16554](https://arxiv.org/abs/2607.16554) | frames the capacity sweet spot |
| **Diminishing Returns of Width for Continual Learning.** [arXiv:2403.06398](https://arxiv.org/abs/2403.06398) | analogous width turnover |

## 9. Attention (and why the student has none)

| Work | Venue | Role here |
|---|---|---|
| Hu, Shen & Sun. **Squeeze-and-Excitation Networks.** [arXiv:1709.01507](https://arxiv.org/abs/1709.01507) | CVPR 2018 | the SE pattern our gates use |
| Wang et al. **ECA-Net.** [arXiv:1910.03151](https://arxiv.org/abs/1910.03151) | CVPR 2020 | cheaper channel attention |
| Woo et al. **CBAM.** [arXiv:1807.06521](https://arxiv.org/abs/1807.06521) | ECCV 2018 | channel+spatial attention |
| Hou, Zhou & Feng. **Coordinate Attention.** | CVPR 2021 | mobile attention |
| Guo et al. **Visual Attention Network** (LKA). [arXiv:2202.09741](https://arxiv.org/abs/2202.09741) | 2022 | **softmax-free attention** — the NPU-safe fallback |
| Lau et al. **Large Separable Kernel Attention.** [arXiv:2309.01439](https://arxiv.org/abs/2309.01439) | 2023 | separable LKA |
| Hu, Zhang, Xie & Yang. **Strip Pooling.** | CVPR 2020 | **the dehaze global-context operator** in StudentV3 |

## 10. Knowledge distillation

| Work | Venue | Role here |
|---|---|---|
| Hinton, Vinyals & Dean. **Distilling the Knowledge in a Neural Network.** [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | NIPS-W 2015 | response KD |
| Romero et al. **FitNets.** [arXiv:1412.6550](https://arxiv.org/abs/1412.6550) | ICLR 2015 | **the adapter pattern** for our `latent_pre` feature KD |
| Cho & Hariharan. **On the Efficacy of Knowledge Distillation.** [arXiv:1910.01348](https://arxiv.org/abs/1910.01348) | ICCV 2019 | capacity gap — a big teacher can hurt |
| Mirzadeh et al. **Improved KD via Teacher Assistant.** [arXiv:1902.03393](https://arxiv.org/abs/1902.03393) | AAAI 2020 | TA mitigation |
| Son et al. **Densely Guided KD.** [arXiv:2009.08825](https://arxiv.org/abs/2009.08825) | ICCV 2021 | multi-TA |
| **Do Not Blindly Imitate the Teacher.** [arXiv:2305.05010](https://arxiv.org/abs/2305.05010) | 2023 | when imitation hurts |
| **MoKD: Multi-Task Optimization for KD.** [arXiv:2505.08170](https://arxiv.org/abs/2505.08170) | 2025 | gradient-conflict-aware KD |
| Zhang & Yan. **KD for Image Restoration.** [arXiv:2501.09268](https://arxiv.org/abs/2501.09268) | 2025 | restoration-specific KD |
| **Meta KD for Single Image Super-Resolution.** [arXiv:2207.08356](https://arxiv.org/abs/2207.08356) | 2022 | low-level KD |
| **A Comprehensive Review of KD in Computer Vision.** [arXiv:2404.00936](https://arxiv.org/abs/2404.00936) | 2024 | survey |
| **SFKD** (spatial-frequency KD). arXiv:2607.01906 | — | motivated distilling an *internal* representation, not output pixels |
| **DisasterKD: Frequency-guided cross-decoder KD.** | PR 2025 | frequency-guided decoder KD |
| **Edge-Efficient Restoration: Transformer→SSM Distillation.** [arXiv:2605.02794](https://arxiv.org/html/2605.02794) | 2026 | edge distillation |

## 11. Degradation physics and priors

| Work | Venue | Role here |
|---|---|---|
| He, Sun & Tang. **Single Image Haze Removal Using Dark Channel Prior.** | CVPR 2009 / TPAMI 2011 | **the DCP input channel** — zero-parameter transmission estimate |
| Koschmieder (1924); McCartney. **Optics of the Atmosphere.** Wiley 1976 | — | scattering model `I = J·t + A(1−t)` |
| Kang, Lin & Lin. **Rain Streak Removal via Image Decomposition.** | IEEE TIP 2012 | `I = B + R`, rain as sparse + oriented |
| Li, Tan, Guo, Lu & Brown. **Rain Streak Removal Using Layer Priors.** | CVPR 2016 | rain-layer priors |

## 12. Deployment / on-device

| Work | Venue | Role here |
|---|---|---|
| Ding et al. **RepVGG.** [arXiv:2101.03697](https://arxiv.org/abs/2101.03697) | CVPR 2021 | **structural reparameterization** — merge-at-deploy, used by our reparam block and DFMG fusion |
| Ding et al. **RepLKNet.** [arXiv:2203.06717](https://arxiv.org/abs/2203.06717) | CVPR 2022 | large-kernel reparameterization |
| Xu et al. **Fast On-device LLM Inference with NPUs.** | ASPLOS 2025 | NPU execution constraints |
| **Attention Distribution-Aware Softmax for NPU Inference.** | Electronics 2026 | softmax on NPU |
| **ML inference executed on the CPU.** [arXiv:2005.05085](https://arxiv.org/pdf/2005.05085) | — | CPU-fallback cost |
| **PREFILT: Prefiltering for Fully Quantized Image Restoration.** ICCV 2025 workshop | 2025 | closest fixed-filter-for-deployable-restoration work — **flagged unverified** (403 on fetch) |

---

## How these were used

**Disproved or contradicted by our measurements**
- AdaIR's Table-7 frequency claim — its mask is mathematically zero below 256 px (confirmed on 300 images).
- DCFNet-style fixed bases — regressed our derain by 0.18–0.26 dB. The regime-boundary literature (§5) explains why: those gains were demonstrated on *classification*, and structured priors stop paying on texture-dense, imperfectly-symmetric dense prediction.

**Independently reproduced by us**
- The backbone comparison (§2) — NAFNet's derain/dehaze weakness.
- Multi-task negative transfer (§7) — our KD-neutral-alone / −0.388-in-multitask result.
- Excess width in multi-task restoration (§8) — our w24 > w32 turnover.

**Bounding our novelty claim**
- **Pre-empted:** "a CNN can emit frequency information without an FFT" — FcaNet (2020) and Learning in the Frequency Domain (2020). Also "mine and modulate frequency subbands in a restoration decoder" — AdaIR / SFNet / FSNet / CSNet.
- **Not pre-empted:** the Plancherel `conv → square → pool` identity as an *exact, numerically verified* band-**power** estimator (not merely DCT-analogous), used for decoder-stage gating in all-in-one restoration, with systematic NPU op-level export verification. No source found combines that triad.
