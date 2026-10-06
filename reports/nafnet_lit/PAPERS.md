# Papers that build on NAFNet (Oct 2024 to Oct 2026): literature sweep for S48

Agent A (literature). Machine-readable data: `papers.json` in this folder (one object per paper; every number has a `source` table reference). Written 2026-10-04.

## (a) Method and counts

**Master list.** I pulled every paper that Semantic Scholar lists as citing NAFNet (arXiv:2204.04676) through the Graph API `citations` endpoint, then added the results of an arXiv abstract search for "NAFNet", "NAFBlock" and "SimpleGate".

| step | count |
|---|---|
| NAFNet citations listed by Semantic Scholar | 1,727 |
| published on or after 2024-10-01 (or year 2024+ with no date) | 1,114 |
| at a requested venue (CVPR/ICCV/ECCV/NeurIPS/ICLR/AAAI/TPAMI/TIP/IJCV/WACV/ACM MM/BMVC, including their workshops) or arXiv-only / no venue | 443 |
| extra papers from the arXiv abstract search that were not in the Semantic Scholar list | +4 |
| full text obtained (arXiv PDF, CVF open-access PDF or Semantic Scholar open-access PDF) | 375 |
| full text not accessible (paywalled TIP/TPAMI/IJCV, OpenReview blocked; titles listed below) | 72 |
| automatic screen: full text grepped for NAFNet / NAFBlock / SimpleGate / SCA plus "based on / backbone / adopt ..." patterns | 375 |
| read by hand (method paragraph plus results tables) | about 120 |
| **confirmed and recorded in papers.json** | **74** (34 "NAFBlock inside own design", 19 "backbone", 17 "NAFNet baseline modified", 4 "unclear") |
| of which at a listed venue | 26 (the other 48 are arXiv-only; most have code) |
| excluded after reading (with reasons, below) | 50 |
| challenge reports where some teams used NAFNet (listed separately, not in papers.json) | 22 |

**Venue counts.** About 670 citing papers in the window appeared in journals outside the requested list (TCSVT, TMM, Neurocomputing, PR, TGRS, Sensors and others), so they were not screened. Semantic Scholar's venue strings contained no ICLR or BMVC papers. Three papers are labelled "ACM Cloud and Autonomic Computing Conference", which is Semantic Scholar's known mislabel for ACM MM. They are ToF depth restoration, nuclear-accident image denoising and a global-local attention U-Net for deblurring; none had accessible full text, so they are counted among the unscreened.

**Inclusion rules.** A paper is included if NAFNet is its backbone, or its blocks are NAFBlocks (or LayerNorm + depthwise conv + SimpleGate + SCA with a NAFNet citation), or it adds a plug-in to NAFNet and reports NAFNet+module numbers. Medical and scientific restoration (denoising, reconstruction) was kept and flagged in `scope_note`. Tone mapping, HDR, retouching, fusion, compression, 3D/NeRF and generation were excluded. A paper that only compares against NAFNet was excluded.

**Caveats.**
- Most values were extracted by sub-agents from PDF text under a strict "copy, do not compute" rule. Values flagged in an entry's `detail` or `note` field (for example UniCoRN, Poisson2Gaussian, UniRestore Table 1 column labels) should be re-checked before they are quoted in the thesis.
- **The plain-NAFNet all-in-one baselines are weak.** Several all-in-one papers (CPL, MaskDCPT, DACG-IR, MoCE-IR-style tables) reuse the same plain NAFNet all-in-one numbers: 5-task dehaze 25.23 / derain 35.56; 3-task dehaze 24.11 / derain 33.64. These baselines are weak (S48-class models already exceed them), so the "+x dB over NAFNet" claims for dehaze in particular are inflated. Compare them to S48's own numbers, not to these baselines.

### Excluded after reading (reason)
- **One Latent Space to Rule All Degradations (image fusion)** (2503.07033): NAFBlocks in encoder, but task is infrared-visible image fusion, not restoration
- **MMAIF (ICCV 2025)** (2503.14944): NAFBlock inside design, but task is multi-modal image fusion
- **AIM 2025 Inverse Tone Mapping challenge report** (2508.13479): tone mapping/HDR not in task list
- **Boosting Inverse Tone Mapping via Diffusion Regularization (ICCV 2025)** (27b4133a): NAFNet-based backbone, but inverse tone mapping not in task list
- **GMODiff (HDR gain-map)** (2512.16357): NAFNet backbone for DaReg, but HDR reconstruction not in task list
- **LPTN/LLF-style photo enhancement (TPAMI)** (2510.11613): NAF elements (SG, SCA) used, but task is photo retouching/tone enhancement
- **Pixel-adaptive MLP real-time enhancement (ICCV 2025)** (2507.12135): NAFNet backbone predicts bilateral grid, but task is photo retouching (PPR10K), not restoration
- **Causal Context Adjustment Loss for Learned Image Compression (NeurIPS 2024)** (2410.04847): NAF-block in entropy model; compression codec, not restoration
- **Learned Image Prior for 3D Gaussian Compression (ICCV 2025)** (2510.14705): NAFNet restores renders; 3DGS compression
- **Exploiting Deblurring Networks for Radiance Fields (CVPR 2025)** (2502.14454): NAFNet as deblur net inside NeRF pipeline; 3D reconstruction paper
- **CasDeblurGS** (2608.10345): NAFNet-style nets inside 3DGS-from-blurry pipeline; 3D reconstruction
- **Distilling self-attention into convolutions for diffusion (ICCV 2025)** (2504.21292): scaled simple gate in diffusion generator; generation, not restoration
- **CoRe-VLA** (2609.37150): NAFNet used inside robot VLA pipeline; not IR
- **Defusion (CVPR 2025)** (2506.16960): NAFNet only as compared baseline
- **ResFlow (CVPR 2025)** (2506.16961): NAFNet only as compared baseline
- **MatRes** (2604.10081): test-time adaptation applied to many restorers incl. NAFNet; NAFNet not the method's backbone
- **Aberration correction benchmark** (2603.12083): NAFNet one of many benchmarked models
- **EDIBNet depth-guided deblurring** (2601.03924): own wavelet residual blocks; NAFNet / Depth-NAFNet only baselines
- **Image authenticity with generative cameras** (2604.21879): tiny NAFNet-inspired encoder for metadata; not a restoration network (unclear)
- **Live2K cover-frame enhancement** (2607.04151): NAFBlock-based colour-enhancement blocks; task is colour/quality enhancement of live photos (unclear, excluded)
- **SCNet speckle removal** (2601.06448): SimpleGate mentioned in its wavelet blocks; no clear NAFNet backbone (unclear)
- **LIMODENet** (2609.14690): NAFNet-lite only a comparison (useful note: lists SimpleGate/LayerNorm2d as blocked ops on spiking/neuromorphic HW)
- **PW-FNet (TIP 2025)** (2507.13663): follows NAFNet's inter/intra-block design philosophy only; own wavelet-Fourier blocks (unclear)
- **SWFormer (TPAMI 2025)** (2505.05504): 'inspired by NAFNet' at design level only (unclear)
- **FReSH-IR all-in-one weather** (2609.02839): NAFBlock only as an ablation substitute for its DAM module
- **SSO-PGA inverse problems** (2510.23362): NAFBlocks inside unrolled net, but task is pansharpening
- **Clear Sights on Site SAC-Net (WACV 2026)** (cb8e5791): replaces SimpleGate with its own SACM; NAFNet only baseline (unclear)
- **BlueNeg (ICCV 2025)** (4fa57cdf): NAFNet used to make pseudo-GT and as a baseline; dataset paper
- **RAW-domain degradation models for smartphone SR** (2603.12493): NAFNet-based BSRAW only a baseline
- **IFIN lensless reconstruction** (2607.04608): NAFNet only baseline
- **SNIC noise synthesis** (2512.15905): pretrained NAFNet used only as evaluation denoiser
- **HIFU interference suppression** (2509.01557): NAF blocks only in an auxiliary conditioning encoder; ultrasound
- **MRI imputation** (2501.18328): NAFNet backbone but task is MRI contrast synthesis
- **Breast MRI contrast synthesis** (2609.22397): synthesis, NAFNet mentioned as a tried model
- **SoundSil-DS (WACV 2025)** (2411.07517): NAFNet-based model appears to be a baseline (unclear)
- **Data-centric Gaussian denoising** (2604.11468): Restormer-based
- **UHD progressive spectral decoupling (TPAMI)** (2604.15654): only a 'gate similar to SimpleGate'
- **FUMO reflection removal** (2603.19036): only SimpleGate-style gating
- **MFSR-GAN (CVPR 2025)** (2502.20824): only a simple gate
- **MTS edge detection** (2504.15770): not restoration
- **CDVS 8K video slow-mo** (b7930402): frame interpolation
- **Rectified-flow I2I** (2603.20186): NAFNet one of 3 backbones in a training-method study (borderline, not screened further)
- **gQIR** (2602.20417): NAFNet only baseline
- **BOCCHI blur detection** (2607.10427): detection benchmark
- **EAFFN/SAFFN spacecraft denoising** (2409.07067): activation-free (NAF-style) blocks, but arXiv v1 Sept 2024 (before window) and published in Neurocomputing (venue outside list)
- **CAN: Cascade Augmentations Against Noise (TIP 2025)** (CAN-TIP2025): UNCLEAR: paywalled; abstract says code/pretrained models released at github.com/megvii-research/NAFNet, implying NAFNet base, but model-agnostic augmentation; full text not accessible
- **Benchmarking RAW and RGB Restoration in Image Signal Processors** (2609.02831): Benchmark/analysis paper: trains an off-the-shelf reduced NAFNet (3 enc, 1 mid, 3 dec blocks) as one of several baselines for RAW restoration (Table 2: NAFNet 39.70 dB / 0.972, 1.130M params, 3.99 GMACs) and as RGB resto
- **Efficient High FPS Non-Uniform Motion Deblurring via Progressive Learning** (None): ICCVW 2025 (AIM challenge) paper trains a plain U-Net with multi-scale progressive learning and an MFFM fusion module; only borrows NAFNet's Simple Channel Attention formula (Sec. 3.2, Eq. 6, 'Similar to NAFNet [6]') as 
- **DIFFRACT: Diffusion-Based Restoration via Adaptive Control and Thresholding for Diffractio** (2504.16951): NAFNet and CascadedGaze only appear as reference baselines (Table 1); DIFFRACT is a diffusion-based method for diffraction-pattern restoration with its own training strategy, not built on NAFNet; also scientific (not nat
- **RobustSCI: Beyond Reconstruction to Restoration for Snapshot Compressive Imaging under Rea** (2603.07489): Video snapshot-compressive-imaging reconstruction (EfficientSCI-based spatio-temporal network); NAFNet appears only as a separately trained frozen post-processing deblur net in the RobustSCI-C cascade (Sec 3). Not an ima

### Not screened: no accessible full text (72)
Paywalled TIP/TPAMI/IJCV papers and some ICCV-2026 or arXiv records without a PDF. Titles that could plausibly be NAFNet-based and are worth a manual look if access is available: *Exploring the Potential of Pooling Techniques for Universal IR* (TIP), *Learning Dynamic Prompts for All-in-One IR* (TIP), *Spatial Frequency Modulation Network for Efficient Image Dehazing* (TIP), *S3Conv multi-weather restoration*, *Visual-in-Visual* (TPAMI), *StarIR* (TPAMI), *Virtual Consistency Model for AiO IR* (TIP), *Bio-Inspired Image Restoration* (NeurIPS 2025, OpenReview blocked), *MINI incremental learning across IR tasks* (NeurIPS 2025), *CAN: Cascade Augmentations Against Noise* (TIP 2025; its abstract points to the NAFNet GitHub repo for code, so it is probably NAFNet-based, but unverified). The full list is in the scratch file `unscreened.txt`.

### Challenge reports with NAFNet-based team solutions (not single-method papers; not in papers.json)
| report | how NAFNet appears | relevance to S48 |
|---|---|---|
| NTIRE 2025 Day and Night Raindrop Removal (2504.12711) | several teams: 32-width NAFNet for raindrop removal, then a CLIP-guided 64-width NAFNet; NAFNet CNN blocks in hybrids | **derain** |
| NTIRE 2026 2nd Raindrop Removal (2604.10634) | Cidaut "DualDrop" (NAFNet U-Net backbone); Rain-SVNIT luminance-routed day/night NAFNet experts | **derain** |
| LoViF 2026 Unified Raindrop and Reflection Removal (2608.22723) | RDNet remover plus NAFNet-w64 refiner initialised from SIDD weights | derain |
| LoViF 2026 Real-World AiO (2604.19445) | one team uses NAFNet as primary backbone with a CLIP degradation prior; another uses a NAFNet deblur branch | **all-in-one** |
| LoViF 2026 2nd Real-World AiO (2607.21118) | four NAFNet-w64 experts (blur, low-light, haze, rain/snow) initialised from NAFNet-REDS; "conditional NAFNet"; one team uses Restormer for rain "because global attention suits directional streaks" | **all-in-one, derain/dehaze** |
| NTIRE 2025 RAIM (2506.01394) | NAFNet-based lightweight U-Nets | real-world restoration |
| NTIRE 2025 Image Denoising (2504.12276), NTIRE 2026 Denoising (2606.16031) | NAFNet as generator or ensemble member | denoise |
| AIM 2025 Real-World RAW Denoising (2510.06601), AIM 2025 Low-Light RAW Video Denoising (2508.16830) | most solutions use NAFNet as baseline or backbone | denoise |
| AIM 2025 Efficient Real-World Deblurring (2510.12788) | official baseline is NAFNet; NAFRepLocal (re-parameterised NAFNet) | efficiency, re-param |
| AIM 2025 High-FPS Motion Deblurring (2509.06793) | two-stage NAFNet | deblur |
| NTIRE 2025 RAW Restoration and SR (2506.02197) | NAFSSR-based team with re-parameterised SimpleGate | RAW |
| NTIRE 2025 RAW-from-RGB (2506.01947) | NAFBlock-enhanced U-Net | inverse ISP |
| NTIRE 2025 Shadow Removal (2506.15524), NTIRE 2025 Ambient Lighting Normalisation | NAFNet refinement stages | shadow |
| NTIRE 2025 LLIE (2510.13670), NTIRE 2026 LLIE (2604.17669), NTIRE 2026 Efficient LLIE (2605.02212), NTIRE 2026 Twilight LLIE (2608.09782) | NAFBlock U-Nets, NAFNet distillation of Restormer | low-light |
| NTIRE 2026 Bitstream-Corrupted Video (2604.06945), NTIRE 2026 SR x4 (2604.14558) | NAFNet-style refiner or detail module | other |
| Mobile AI 2025 Learned Smartphone ISP | SCA-based U-Net with SimpleGate (D-Image) | mobile ISP |


## (b) All confirmed papers

| # | id | venue | year | arXiv | tasks | how NAFNet is used | what they add / replace (ops) | gain over plain NAFNet (reported) | params / FLOPs | code | weights |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SFAFNet | arXiv preprint (journal-format, venue not stated) | 2025 | 2502.14209 | motion deblur, defocus deblur | NAFBlock inside own design | After each stack of NAFBlocks adds FDGM (learnable per-row low-pass filter whose kernel is produced by Softmax(F1 x F2), high-pass = identity - low-pass) and GFM (mean+std pooling gate, then pairwise cross-attention fusion with softmax on similarity matrices). | 0.75 dB on GoPro (arXiv 2502.14209 Table IV) |  / 54.32 G (full SFAFNet, Table V/VII) | https://github.com/Tombs98/SFAFNet | yes (gdrive) |
| 2 | UNet-- | arXiv preprint (Canon; venue not stated in paper) | 2024 | 2412.18276 | denoise (SIDD), motion deblur (GoPro), SR | NAFNet baseline modified | Replaces the 4 U-Net skip connections of NAFNet with one aggregated multi-scale skip (MSIAM) and an Information Enhancement Module (IEM) that re-expands it to multi-scale features; ops: conv, resize/up-down sampling, concat (no attention reported). | +0.04 (SIDD) / +0.19 (GoPro) dB on SIDD / GoPro (Tables 4 and 5) | 29.98 MB (reported in MB; NAFNet 29.16 MB) / 17.52 GMACs (NAFNet 16.23) |  | no () |
| 3 | EdgeDeblur-Samsung | arXiv preprint (Samsung R&D Bangalore) | 2026 | 2601.11685 | motion deblur, defocus deblur | NAFNet baseline modified | Hardware-aware restructuring of NAFNet: block saliency + on-device latency profiling, each NAF block replaced by one of 6 hardware-friendly alternatives chosen by multi-objective Bayesian optimisation, then surrogate distillation. Motivation explicitly: NAFNet | -2.04 dB on GoPro (Table 3) | 17.110 M (NAFNet 17.112 M) / ~63-68 GMACs (text/Table 5) |  | no () |
| 4 | FogChamber-NAFNet | arXiv preprint (Optica-format) | 2026 | 2606.29093 | dehaze/defog | backbone | Nothing architectural; contributes a pixel-registered fog-chamber dataset and domain-randomised synthetic fog fine-tuning for plain NAFNet. | - |  /  | https://github.com/theMenonlab/defogging | yes (kaggle) |
| 5 | NAFNet-Baselines-CIFAR10 | arXiv preprint | 2025 | 2506.19845 | denoise+blur (synthetic, CIFAR10 32x32) | NAFNet baseline modified | Adds nothing new; ablates NAFNet components on CIFAR10 corrupted with Gaussian blur+noise: SimpleGate->GELU, SCA->ECA, LayerNorm->GroupNorm, remove attention. Ops: GELU, ECA, GroupNorm. | 0.01 dB on CIFAR10 (synthetic blur+noise) (arXiv 2506.19845 Table I) |  /  | https://github.com/vlad777442/exploring-nafnet-baselines | no () |
| 6 | DocShaDiffusion | arXiv preprint (journal-format; Our Method row labelled CVPR/2024 in tables is a table artefact) | 2025 | 2507.01422 | document image shadow removal | NAFBlock inside own design | Latent-space mean-reverting SDE diffusion with a shadow soft-mask generation module (SSGM), mask-aware guided diffusion (SMGDM), time-conditioned NAFBlocks as denoiser, shadow-robust perceptual feature loss. Ops: diffusion sampling loop, time-embedding modulat | 9.34 dB on Adobe (arXiv 2507.01422 Table III) |  /  |  | unknown () |
| 7 | PECA | arXiv preprint | 2026 | 2606.25962 | stereo (wide+ultrawide) motion deblurring | NAFNet baseline modified | Plug-in cross-view module PECA between dual encoders: softmax cross attention restricted to a 1D epipolar window bounded by an optics-derived max disparity, cosine similarity with temperature, confidence-weighted residual fusion. Ops: unfold + matmul + softmax | 0.76 dB on HSD (own stereo deblur dataset) (arXiv 2606.25962 Table 1) | 34.17 M (NAFNet+PECA; baseline 17.08 M) / 1589.6 G MACs (NAFNet+PECA; baseline 832.6 G) | https://github.com/shinhoju/PECA | yes (gdrive) |
| 8 | DRIFT | arXiv preprint | 2026 | 2604.03402 | multi-frame raw burst denoising, multi-frame 4x super-resolution, HDR exposure fusion / tone-mapping (own tone-map CNN) | backbone | Architecture is unchanged NAFNet (DRIFT-MFP); contribution is a stabilised GAN objective with discriminator feature matching in place of VGG/LPIPS perceptual loss, plus a separate ResBlock-based tone-map network (DRIFT-TM) with local tile encoder, global low-r | - |  /  |  | no () |
| 9 | DHNet | arXiv preprint | 2025 | 2502.19677 | motion deblur, real-world deblur | NAFNet baseline modified | Replaces SimpleGate in the NAFBlock with a Volterra (second-order polynomial, rank Q=4) nonlinear kernel (VBlock) and adds DDRE: a router that mixes experts (convs) per region using blur-degree features from a pretrained estimator. Ops: elementwise products of | 1.13 dB on GoPro (arXiv 2502.19677 Tables 3,4) |  / DHNet 32 G MACs, DHNet-B 111 G MACs (GoPro-size input) |  | unknown () |
| 10 | MaskDCPT | arXiv preprint (IEEE journal template, venue not stated) | 2025 | 2510.13282 | 5-task all-in-one (dehaze, derain, denoise, deblur, low-light), 12-task all-in-one, real-world all-in-one, mixed degradation | NAFNet baseline modified | No architectural change: a pre-training recipe. Random patch-level masking of the degraded input, an extra degradation-type classification head plus the reconstruction head on the backbone, trained on the new UIR-2.5M dataset (19 degradation types); then fine- | 4.32 dB on 5D all-in-one (SOTS dehaze, Rain200L derain, BSD68 denoise, GoPro deblur, LOL low-light) (arXiv 2510.13282 Table I, Intro) |  /  | https://github.com/MILab-PKU/MaskDCPT | yes (hf) |
| 11 | FrDiff | ICCV 2025 | 2025 | 2507.01275 | unpaired dehazing | NAFBlock inside own design | Two-stage unpaired training: stage 1 GAN+PatchNCE; stage 2 a small ResBlock diffusion model (T=8 steps) reconstructs an 'amplitude residual' (from an Amplitude Residual Encoder, FFT amplitude difference hazy vs clear) that is injected into NAFNet via FCLs; Pha | - | 8.76 M / 54.56 G (256x256) | https://github.com/ChengxuLiu/FrDiff | no () |
| 12 | DACG-IR (AGF on NAFNet) | arXiv preprint | 2026 | 2605.01236 | all-in-one: dehaze, derain, denoise (3-task), 5-task all-in-one (+deblur, low-light), adverse weather, CDD11 composite, single-task | NAFNet baseline modified | AGF (Adaptive Gated Fusion) replaces U-Net skip connections with spatial-and-channel dual gating (GAP, 1x1 conv, GroupNorm, ReLU, depthwise 3x3, sigmoid gates) using decoder features to filter encoder features. Rest of DACG-IR (not NAFNet): degradation-aware p | 1.18 dB on 3-task all-in-one (SOTS dehaze, Rain100L derain, CBSD68 denoise sigma 15/25/50) (arXiv 2605.01236 Table VII) | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet+AGF 17.686 M / NAFNet 12.228 G, NAFNet+AGF 13.304 G (224x224) | https://github.com/HlHomes/DACG-IR-code | unknown () |
| 13 | MBMamba | arXiv preprint | 2025 | 2508.12346 | motion deblur | NAFNet baseline modified | Replaces NAFNet's block with MemVSSM (vision state-space/Mamba block with a memory buffer that re-injects local neighbourhood information, without extra scans) and adds an Ising-inspired regularisation loss. Ops: Mamba/SSM selective scan, memory buffer, pre-tr | 1.06 dB on GoPro (arXiv 2508.12346 Tables III, IV) |  / MBMamba-S 54 G, -B 74 G, -L 105 G (GoPro eval; time 0.249/0. |  | unknown () |
| 14 | NGPS | arXiv preprint | 2026 | 2606.23200 | self-supervised volumetric medical denoising (low-dose CT, Rician-noise MRI) | backbone | Nothing in the network. Contribution is a training-target construction: neighbour-slice supervision with a bilateral+median guide, direction-aware static/dynamic masks and Top-K local patch search in adjacent slices to handle through-plane misalignment, plus r | - |  /  | https://github.com/cv-cho/NGPS | no () |
| 15 | LightWorker (ALN diffusion shadow generation) | CVPR 2025 workshop (NTIRE 2025 ALN challenge, runner-up) | 2025 |  | ambient lighting normalization / shadow removal (NTIRE 2025 ALN, WSRD+) | NAFBlock inside own design | Removes the global residual of a NAFNet-style U-Net (residual-free), adds a compact diffusion model that generates diverse shadow masks which are dynamically overlaid on restored images during training (iterative self-refinement), frequency-domain (FFT) loss i | 0.549 dB on NTIRE25 ALN test (CVPRW 2025 Tables 2-4) | 26 M /  |  | unknown () |
| 16 | JD3Net | WACV workshop (WACVW 2026) | 2026 | 2601.00703 | demosaicing, joint demosaicing and denoising (RAW) | NAFBlock inside own design | Removes Simple Channel Attention from NAFBlock, stacks Simplified-NAFBlocks in an isotropic (no U-Net) layout operating on spatially downsampled features (up to 4x), with width/depth chosen by DeepMAD-style mathematical architecture design. Ops: pure convoluti | -0.41 dB on HDD ISO3200 (Single/Quad/Nona) (arXiv 2601.00703 Table 7, Table 5) |  / JD3Net 128 G, JD3Net-S 25 G (256x256 input) |  | unknown () |
| 17 | BiDeMem | arXiv preprint | 2026 | 2606.28112 | all-in-one: denoise (Gaussian 15/25/50), derain, dehaze | NAFNet baseline modified | Adds a degradation memory (12 slots, top-4 retrieval, 128-d values) queried from bottleneck features plus input statistics; selected slots FiLM-modulate the decoder and a slot-routed correction head; training-only forward-degradation consistency branch. Ops: t | 0.262 dB on avg over 8 seen tests (BSD68, Urban100 at 3 sigmas, Rain100L, Haze4K per Sec. 4.1) (arXiv 2606.28112 Table 2, Table 6) | 17.11M NAFNet; 18.02M BiRank Memory / 31.91G NAFNet; 45.88G BiRank Memory (256x256); latency 26.56 |  | unknown () |
| 18 | MS-DehazeNet (Rehazy) | arXiv preprint | 2025 | 2506.12824 | unpaired dehazing | NAFBlock inside own design | Main contribution is training strategy: physics-based 'rehazy' generation (re-haze dehazed output with perturbed beta, ~U(0.1,0.5)) for unpaired training, plus depth/CLIP invariance losses. Architecture MS-DehazeNet = 3-scale multi-input multi-output U-Net, NA | 2.81 dB on SOTS-Indoor (assumed; Table 3 does not name dataset, Table 6 states SOTS-Indoor) (arXiv 2506.12824 Table 3, Table 6) | 1.57M / 11.09 G MACs |  | unknown () |
| 19 | ORCANet | arXiv preprint (journal-format, venue not stated) | 2026 | 2601.00533 | all-in-one video weather removal (rain, haze, snow, compound) | backbone | Bidirectional recurrent propagation with optical-flow warping, CIED (physics-prior coarse haze-intensity dehazing initialisation), FPG flow prompt generation (static segment-level + dynamic frame-level prompts) with label-aware supervision. Ops: optical flow + | 3.3328 dB on MOT17 / DAVIS-test, SEUD Setting 4 (video, rain/haze/snow) (arXiv 2601.00533 Table III) | 70.0 M /  | https://github.com/Friskknight/ORCANet-SEUD | yes (gdrive) |
| 20 | Polarization AIO (IPRB dual-branch, unnamed) | arXiv preprint | 2026 | 2609.30728 | polarization image restoration: deblur, low-light enhancement, demosaicking, composite degradations (PolarCDD) | NAFBlock inside own design | Dual-branch (intensity S0 + polarization S1/S2) NAFNet-style U-Net with IP-ATM intensity-to-polarization FiLM-like affine transfer, InstructIR text-conditioning (ICB) with precomputed embeddings, MoE (4 experts, top-1) in the decoder, pretrained restoration pr | 2.288 dB on PolDeblur (polarization deblur, 100k iters) (arXiv 2609.30728 Table 7a, Table 4) | 43.427 M / 0.185 T (512x512); latency 86.05 ms RTX 4090 (NAFNet 17.112  |  | unknown () |
| 21 | CPL (CPLIR) | IEEE TPAMI | 2025 | 2504.09973 | all-in-one: denoise, dehaze, derain, deblur, low-light, SR, JPEG, desnow, raindrop | NAFNet baseline modified | Plug-in prompt framework: Sparse Prompt Module (SPM, MoE-style top-k=1 routing over a prompt pool) + Contrastive Prompt Regularization (CPR, training-only loss with negative prompts from other degradation types, penalising restoration with wrong prompts). Ops: | 1.81 dB on five-task benchmark (CBSD68, SOTS, Rain100L, GoPro, LOL) (arXiv 2504.09973 Table X) | PromptIR-based CPL model: not stated (PromptIR 5 prompts 35. / 43.18 G (PromptIR+CPL, constant in number of prompts; Prompt | https://github.com/Aitical/CPLIR | yes (gdrive) |
| 22 | OmniLight | CVPR 2026 workshop (NTIRE) | 2026 | 2604.15170 | ambient light normalization, shadow removal, ALN white/color lighting (NTIRE 2026) | NAFBlock inside own design | Extends DINOLight (DINOv2 prior, cross-attention fusion) with a Wavelet-Domain MoE (WD-MoE): 3 low-freq experts (Restormer blocks) + 3 high-freq experts (NAFBlocks), routed with MoCE-IR-style router from pooled encoder+DINO features, with load-balancing loss.  | - |  / 13.71 G MACs (excluding DINOv2, marked dagger); DINOLight 7. | https://github.com/OBAKSA/Lighting-Restoration | yes (gdrive) |
| 23 | GFRRN | arXiv preprint | 2026 | 2602.22695 | single image reflection removal | NAFBlock inside own design | NAFBlock is only a small residual estimator head. Contributions are elsewhere: Mona adapter tuning of a pretrained Swin encoder, Gaussian-based adaptive frequency learning block (G-AFLB), Dynamic Agent Attention (DAA), unified low-frequency reflection label. O | - |  /  |  | unknown () |
| 24 | MS-Demosaic (dual camera) | ICCV | 2025 | 2503.22026 | multispectral demosaicing (4x4 MS mosaic + 2x2 RGB Bayer guidance), 4x MS demosaic+super-resolution | backbone | Plug-and-play two-stage framework: separate NAFNet demosaicers for MS and RGB mosaics, then a fusion NAFNet that takes RGB features aligned by a Spectral Alignment Layer (optical-flow warp + deformable convolution). Ops: deformable conv, optical flow warping. | 1.03 dB on RGB-MS dual-camera dataset (1x MS demosaicing) (arXiv 2503.22026 Table 1/2) | 130.03 (NAFNet+Ours, units printed as 'MB'); NAFNet baseline / 2.53 T MACs (NAFNet+Ours, 1440x2160 input); NAFNet 0.78 T | https://github.com/SamsungLabs/ms-demosaic | yes (other (project page)) |
| 25 | NAFRecon / LSGNet (MRI token-mixing study) | arXiv preprint | 2026 | 2603.01449 | MRI accelerated reconstruction (4x/8x), MRI 4x super-resolution, MRI denoising (carotid SNAP) | NAFNet baseline modified | Analysis paper. Adds a 'large-field' variant (LSG block) that inserts LSConv (large-kernel depthwise conv predicts per-location small-kernel dynamic weights, grouped dynamic conv) between 1x1 conv and SimpleGate in the NAF block. Ops: dynamic kernels, large-ke | 0.16 dB on IXI MRI 4x SR (arXiv 2603.01449 Tables 1-4) |  /  |  | no () |
| 26 | FrENet | NeurIPS | 2025 | 2505.24407 | RAW motion deblur, sRGB motion deblur (FrENet+) | NAFBlock inside own design | U-Net of FrE-Blocks: FACM (FFT -> Adaptive Frequency Perception Module with local and global branches, kernel-bank-generated dynamic kernels per frequency band, SG + SCA, IFFT) plus a frequency-domain skip connection. Ops: FFT/IFFT, dynamic kernels, SimpleGate | - | 19.76 M (FrENet); 48.38 M (FrENet+) / 2.22 G MACs (FrENet), 7.30 G (FrENet+) on 128x128x1 patches | https://github.com/WenlongJiao/FrENet | unknown () |
| 27 | ORNet / Enhanced GT (Beyond the Ground Truth) | CVPR 2026 (per GitHub README title; arXiv preprint v3 otherwise) | 2025 | 2512.03932 | GoPro deblurring, SIDD denoising (post-hoc perceptual refinement of existing models' output) | NAFBlock inside own design | A supervision-enhancement framework: a conditional frequency-mask generator (NAFBlocks + FC, softmax over predefined Gaussian FFT masks) mixes the original GT with super-resolved GT in the frequency domain; the enhanced GT trains a lightweight NAFBlock U-Net o | - | 4.5 M (ORNet) / 20 G MACs at 512x512 (ORNet) | https://github.com/dhryougit/Beyond-the-Ground-Truth | yes (gdrive) |
| 28 | SUPER (CG-SUPER) | arXiv preprint | 2025 | 2511.11015 | monocular depth estimation, thin-crack segmentation, SIDD image denoising (stress test) | NAFBlock inside own design | Plug-and-play decoder unit replacing spatial upscaling (PixelShuffle/upsample) with DWT of the skip feature, learnable selective-suppression operator (NAF block) in wavelet domain, then IDWT. Ops: Haar-style DWT/IDWT, NAF block as suppressor. | - |  / CG-SUPER decoder 9.35 G MACs (vs 28.03 G for CG-Net decoder) |  | no () |
| 29 | CLIP-NTHaze (NTIRE 2026 night dehazing, team07) | arXiv preprint (NTIRE 2026 challenge report-style solution; workshop not stated) | 2026 | 2604.05500 | night-time dehazing | backbone | Nothing architectural. Data recipe: CLIP visual-encoder similarity filtering of daytime dehaze datasets (I-HAZE, Dense-Haze, HAZE1K) to supplement 25 NTHazy pairs (59 pairs total); two-stage training (target domain then +filtered data); inference with TLC (NAF | - |  /  |  | no () |
| 30 | TDP-CR | arXiv preprint | 2026 | 2601.12052 | optical+SAR cloud removal (remote sensing), land-cover segmentation | NAFBlock inside own design | Decoupled optical and SAR encoders (NAFBlocks) fused per stage by Prompt-Guided Fusion (PGF): a 3-conv learnable degradation prompt from the cloudy image; global branch = GAP + FC modality logits (selective-kernel style softmax) and local branch = prompt-condi | - | 5.95 M (Full), 5.92 M (CR-only) / 38.2 G (Full), 34.3 G (CR-only), generator only |  | no () |
| 31 | DA2Diff | arXiv preprint (IEEE journal-template draft, venue not stated) | 2025 | 2504.05135 | all-in-one weather removal: raindrop, rain+haze, snow | NAFBlock inside own design | Diffusion residual-estimation model (3 implicit sampling steps) conditioned on CLIP-learned weather prompts (prompt adapter with a NAFBlock), plus Dynamic Expert Selection Modulator (sparse MoE, router with threshold P, load-balance loss). Ops: diffusion sampl | - |  /  |  | no () |
| 32 | CSUD | CVPR | 2025 | 2503.18703 | unsupervised image deraining (synthetic + real + night rain) | backbone | Training framework only: GAN generator makes pseudo rainy/clean pairs from unpaired data, Channel Consistency Loss (CCLoss, rain-streak channel prior) and Self-Reconstruction (SR) strategy, then NAFNet-32 derainer trained on pseudo pairs jointly. No architectu | - |  /  | https://github.com/GuangluDong0728/CSUD-Unsupervised-Deraining-CVPR2025 | yes (gdrive) |
| 33 | HSI-VAR | arXiv preprint | 2026 | 2602.00749 | all-in-one hyperspectral image restoration (denoise, deblur, SR, inpainting, band completion) | NAFBlock inside own design | Visual autoregressive (next-scale prediction) transformer on a VQVAE latent with latent-condition alignment, degradation-aware guidance and spatial-spectral adaptation (SSA) decoder; NAFNet refiner only compensates VQ residual. Ops: autoregressive transformer  | - | 483.00 M (full model; 466.82 M bare) / 1.91 TFLOPs (full, 10 steps) | https://github.com/xianggkl/HSI-VAR | no () |
| 34 | ALN-R (NTIRE 2025 ALN winner) | CVPR 2025 workshop (NTIRE, CVPRW) | 2025 |  | ambient lighting normalization / shadow removal | NAFBlock inside own design | Two-stage: stage 1 is the IFBlend model (DWT, high-frequency block, wavelet attention WASAM, global context block, frequency prior), stage 2 is a 25-block NAFNet-style refiner without global residual, with progressive patch-size training, L1+SSIM then LPIPS lo | - |  / 429.6 G (ALN-R, Ambient6K setting; IFBlend 417.5 G) |  | no () |
| 35 | BluRef | arXiv preprint | 2026 | 2603.14176 | motion deblur | backbone | No architecture change: an unsupervised training framework that builds pseudo-sharp targets from dense-matched reference video frames (averaging strategies Avg/Seq/Prog with confidence masks); plain NAFNet is the deblurrer. Ops: dense matching (training only), | - |  /  | https://github.com/qualcomm-ai-research/BluRef | no (other) |
| 36 | UniCoRN | WACV 2025 | 2025 | 2503.15868 | all-in-one (METARESTORE mix), dehaze, motion deblur, low-light, denoise, blur+haze, noise+blur, lowlight+blur | NAFBlock inside own design | ControlNet-style multi-head control network (NAFBlock encoders) with task-aware mixture-of-experts adapter, task-switch modulation and curriculum training on a frozen Stable-Diffusion backbone. Ops: latent diffusion, MoE, cross-attention in SD UNet, ControlNet |  dB on METARESTORE (fine-tuned) (Tables 3, 5) |  /  |  | unknown (other) |
| 37 | IMDNet | arXiv preprint | 2025 | 2511.04920 | all-in-one haze/rain/noise combinations, dehaze, derain, denoise, desnow | NAFBlock inside own design | Encoder DIDBlock = NAFBlock + learnable dynamic filter splitting high/low frequency (FFT-style) with cosine-similarity decoupling loss; FBlock fusing degradation info across levels; decoder TABlock that dynamically activates/fuses branches (MoE-like routing).  | 4.18 dB on H+R+N multi-degradation (MDIR) (Table 5) | 24 M /  |  | no (other) |
| 38 | MZNet | WACV 2026 (per Semantic Scholar venue string; paper text not checked for venue) | 2025 | 2507.22407 | moire removal (demoireing) | NAFBlock inside own design | MSDAB (multi-scale dilated attention-style block: sum of 4 dilated 3x3 depthwise convs (MDCM) + SimpleGate + channel attention), MSLKB (large-kernel stripe/square depthwise convs), FFSC (all-encoder-level feature fusion into each decoder skip). Ops: depthwise  | 0.53 dB on UHDM (small variant, 4 blocks/level) (Table 2) | 14.82 M (UHDM config) / 1.190 T MACs at 4K input | https://github.com/sngryongLee/Moire-Zero | yes (gdrive) |
| 39 | NAFNet+PDE | arXiv preprint | 2025 | 2511.06244 | motion deblur | NAFNet baseline modified | Insert 5 advection-diffusion PDE global layers (learned velocity u,v and diffusion Dx,Dy, K=5 iterations, progressive 1-3-5 training) at the bottleneck of NAFNet/FFTformer/Restormer/Stripformer. Ops: iterative finite-difference style stencil with learned coeff | 0.3 dB on GoPro (also RealBlur-J) (Table II, V) |  / NAFNet 63.64 GMACs -> NAFNet+PDE 64.24 GMACs (256x256) |  | no (other) |
| 40 | RouteWinFormer | arXiv preprint | 2025 | 2504.16637 | defocus deblur, desnow, dehaze, derain | NAFBlock inside own design | Window-attention Transformer (Swin-style SWAM + Route-Windows Attention Module RWAM that dynamically picks nearby windows by regional similarity) with NAFBlock-style gated FFN, plus Multi-Scale Structure Regularization on sub-scale outputs. Ops: window self-at | - | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) / 25.29 G (T) / 47.77 G (S) / 89.79 G (B) at 256x256 | https://github.com/QifanLi-vilab/RouteWinFormer | baidu only (baidu) |
| 41 | Poisson2Gaussian | arXiv preprint | 2026 | 2606.23098 | self-supervised raw/microscopy denoising | backbone | A learned noise Gaussianization transform (CayleyMix identity-initialised mixing, density matching) wrapped around any denoiser, with alternating optimisation and an unbiased denoising framework; NAFNet is an unchanged denoiser. Ops: invertible transform + ext | 0.55 dB on SIDD Raw / FMDD / W2S (Sec 4.2 text) |  / P2G-U 145.0 G vs N2N (UNet) 44.9 G on 512x512x1 (no NAFNet r |  | no (other) |
| 42 | MetaScope | ICCV 2025 (Highlight per GitHub README) | 2025 | 2508.03596 | metalens endoscopy restoration, polyp/instrument segmentation | backbone | Optics-informed Intensity Adjustment (OIA, learned optical embeddings from simulated PSF) and Optics-informed Chromatic Correction (OCC, learned offsets + a simple deformable conv layer), gradient-guided distillation from a foundation model. Ops: deformable co | 0.9616 dB on 5 metalens benchmarks (average) (Table 1) |  /  | https://github.com/CUHK-AIM-Group/MetaScope/ | no (other) |
| 43 | CANDLE | arXiv preprint (NTIRE 2026 ALN challenge entry) | 2026 | 2604.02785 | ambient lighting normalization (color, white lighting) | unclear | DINOv3-based illumination-invariant semantic guidance (D.O.G.) injected at multiple encoder layers (adaptive multi-layer fusion, BFACG + SFFB blocks); NAFNet refiner only in the challenge-ensemble. Ops: frozen foundation-model features, attention-style guidanc | - |  / CANDLE 23.52 G MACs (Table 1; NAFNet baseline 4.04 G) | https://github.com/ron941/CANDLE | yes (github release) |
| 44 | SnowMaster | CVPR 2025 | 2025 |  | desnow (real-world) | backbone | No architecture change: RealSnow10K dataset, MMPO-fine-tuned Q-Instruct MLLM as snow-quality scorer, mean-teacher semi-supervised training with pseudo-label database around NAFNet (the framework is model-agnostic). Ops: MLLM at training time only. | - |  /  | https://github.com/alexlai2860/SnowMaster | yes (gdrive) |
| 45 | DeMoE | arXiv preprint | 2025 | 2508.06228 | all-in-one deblurring (motion, local motion, low-light blur, defocus) | backbone | Adds an attention-based router (GAP + MLP + softmax) at the end of the NAFNet encoder that classifies the blur type, and replaces each decoder level with a MoEBlock of N=5 NAFBlock experts weighted by the router (top-k at inference, k=1 gives ~NAFNet MACs). Op | 0.07 dB on AIO-Blur average (5 datasets) (arXiv 2508.06228 Table 1) | 20.15 M (DeMoE k=1, all experts stored); NAFNet 10.08 M / 11.05 G MACs at 256x256 (k=1); NAFNet 11.02 G | https://github.com/cidautai/DeMoE | yes (other (OneDrive/SharePoint)) |
| 46 | FSM-Net | arXiv preprint (NTIRE 2026 Efficient Real-World Deblurring challenge report-style submission) | 2026 | 2605.31400 | real-world motion deblur (RSBlur) | NAFNet baseline modified | Replaces NAFBlocks with FSMBlock (LN, 1x1, 7x7 depthwise, SimpleGate FFN, plus Frequency Attention computed via FFT with complex-domain modulation) and adds a Cross-Gated Vision E-Branchformer at the bottleneck (local CNN branch + 4-head transposed (channel) a | 0.44 dB on RSBlur (3,360 images, 20-epoch schedule) (arXiv 2605.31400 Table 3) | 4.94 M (baseline 4.35 M) / 159.35 GMACs at 1920x1200 (baseline 146.33) |  | no () |
| 47 | DeblurFlow | arXiv preprint | 2026 | 2605.08854 | motion deblur | NAFBlock inside own design | Generative pipeline: a SANA-0.6B latent flow-matching transformer (LoRA r=32) whose trajectory endpoint is the blur image, run as a realism expert on top of a frozen pre-trained NAFNet fidelity expert; plus an r-space (NAFNet-32 encoder-decoder) latent for res | -0.64 dB on GoPro (arXiv 2605.08854 Table 1, Table 6) | 768.5 M / 115.4 GMACs (1-step), 219.1 G (3-step) at 256x256; runtime 0 |  | no () |
| 48 | MLMIR (Multi-tau Liquid-Mamba) | arXiv preprint | 2026 | 2606.22801 | all-in-one (derain, desnow, dehaze, deblur, denoise), task-aligned per-task benchmarks | NAFNet baseline modified | Replaces the NAFBlock with a Mamba/selective-state-space block whose discretization step is input-conditioned over multiple timescales (liquid dynamics) with degradation-aware gating of branch responses, plus a MIMO multi-input/multi-output cross-scale interac | 1.89 dB on all-in-one R+S+H+B+N average (34.23 matches Table I) (arXiv 2606.22801 component ablation table (text of Sec. V)) |  /  |  | no () |
| 49 | F2R (Frames2Residual) | ECCV 2026 (per GitHub README: 'accepted to ECCV 2026'; arXiv paper does not state it) | 2026 | 2603.10417 | self-supervised video denoising (synthetic Gaussian sRGB, real raw CRVD) | NAFBlock inside own design | Two-stage self-supervised scheme: Stage 1 blind temporal estimator (frame-wise blind) on top of a pre-trained NAFNet image denoiser plus PWC-Net optical flow, Stage 2 non-blind spatial refiner with recorruption that reinserts the centre frame to recover high-f | - |  /  | https://github.com/m1NGGi/F2R | yes (gdrive) |
| 50 | SPI/SKD bone scintigraphy (NAFNet+) | arXiv preprint (manuscript in IEEE JBHI template; acceptance not stated) | 2025 | 2503.02321 | medical: rapid bone scintigraphy denoising/enhancement (RBS dataset) | NAFNet baseline modified | Plug-in cascaded two-stage framework (fIR1, fIR2) that injects fine-tuned SAM semantic-mask features via a Semantic Prior Integration (SPI) module, a Semantic Knowledge Distillation (SKD) loss (SAM only needed at training) and a Semantic Consistency Module (VG | 0.87 dB on RBS (rapid bone scintigraphy) (arXiv 2503.02321 Table I) |  /  |  | no () |
| 51 | RGSUD | arXiv preprint | 2026 | 2605.00719 | unsupervised/unpaired deraining | backbone | Training strategy only: IQA-based dynamic reward recycling (keeps best derained outputs seen during training) + self-reinforcement (SR) loss, plus a Degradation Estimation Module (small U-Net), ResNet-6 generator and PatchGAN discriminator for the unpaired GAN | 0.96 dB on Rain200L / SPA-Data / RealRain1K-L (arXiv 2605.00719 Tables 4 and 5) | 29.1 M trainable (whole framework incl. G, D, DEM; as report / 16.3 G at 256x256 |  | no () |
| 52 | TIDY | IROS 2026 (per GitHub README: 'accepted to IROS 2026') | 2026 | 2606.19813 | thermal infrared image denoising (stochastic + stripe noise) | backbone | Runs NAFNet in the Haar DWT domain (level j=1, 4 sub-band channels, IDWT at output, ~4x fewer FLOPs), adds FiLM modulation to preserve global context, and two losses: Wavelet Entropy (LWE) and Wavelet Directional Stripe Index (LWDSI). Ops: Haar DWT/IDWT, FiLM  | 0.0 dB on IRE / SCaN-TIR (arXiv 2606.19813 Table IV) |  / 129.66 GFLOPs (full), 509.06 GFLOPs (pixel-space baseline);  | https://github.com/williamrheeth/TIDY | yes (gdrive) |
| 53 | GLOWDeblur | arXiv preprint | 2026 | 2601.06525 | real-world motion deblur (generalization) | unclear | Mostly orthogonal to NAFNet: Blur Pattern Pretraining on simulated blur then joint finetuning, Motion and Semantic Guidance (motion-offset UNet + text caption), and a lightweight latent diffusion backbone (32x Deep Compression AutoEncoder + Linear DiT with lin | - | 1.6 B (diffusion model, vs SDXL 2.6 B, FLUX-dev 12 B) /  | https://github.com/VegDog007/GLOWDeblur | unknown () |
| 54 | Dual-Input Frequency-Aware TISR | CVPR 2025 Workshops (PBVS) | 2025 |  | thermal image super-resolution x2/x4 | NAFBlock inside own design | Dual-input (low-freq + high-freq) SR network with three parallel branches (NAFBlockSR, MRDAB residual dense attention, EXCA cross-covariance attention), Self-Dual Calibrated Projection Attention (SDCPA) and a Dual Attention Module before sub-pixel upsampling.  | - | 372 K /  |  | unknown () |
| 55 | DeepRFTv2 | arXiv preprint (IEEE-journal format, venue not stated) | 2025 | 2511.21132 | motion deblur, defocus deblur, SR (lightweight) | NAFBlock inside own design | Decoupled multi-scale UNet (DMS-UNet, reversible) built from NAFBlocks and NAFEVSBlocks, plus a Fourier Kernel Estimator (FKE) that predicts a blur kernel in Fourier space and multiplies it with features. Ops: FFT/IFFT, Mamba-style selective scan (VSBlock from | 1.34 dB on GoPro (arXiv 2511.21132 Table 6, Table 7) | DeepRFTv2-B 30.1 M (REDS Table 3 row); GoPro params not give / DeepRFTv2-B 120 G (Table 1 / Table 3) | https://github.com/INVOKERer/DeepRFTv2 | baidu only (baidu) |
| 56 | Instant Video Models (stabilizers) | NeurIPS (per Semantic Scholar venue string; not stated in PDF text) | 2025 | 2512.03014 | video denoising (NAFNet), image enhancement (HDRNet), depth, segmentation, rain/snow robustness | NAFNet baseline modified | Plug-in temporal stabilizer adapters (fusion of current feature with a temporal state, trained with a stability loss) attached after every NAFBlock of a frozen or fine-tuned NAFNet to make a per-frame model temporally consistent and robust to corruptions. Ops: |  dB on RobustSPRING rain / snow (denoising + weather, NAFNet) (arXiv 2512.03014 Table 2) |  /  |  | unknown (other) |
| 57 | RwF | arXiv preprint (BMVC-style template, venue not stated) | 2026 | 2608.23799 | denoise, motion deblur, derain, dehaze, low-light (continual, 5 domains) | backbone | Frozen denoising-pretrained NAFNet plus one network-spanning set of low-rank (LoRA-style, 1x1 down/up, zero-init) adapters per new degradation in each block's channel-mixing branch, and an unsupervised prototype-matching router on encoder-stage-1 GAP+std featu | -1.46 dB on 5-domain benchmark (noise, blur, rain, haze, low-light) (arXiv 2608.23799 Table 1) | NAFNet backbone 30.45M + 1.29M per-domain adapter (4.25% of  /  | https://github.com/AlifAshrafee/Restoring-Without-Forgetting | yes (gdrive) |
| 58 | AIBNet | arXiv preprint (venue not stated) | 2025 | 2502.20880 | motion deblur | NAFBlock inside own design | Decoder-only additions on a frozen pretrained encoder: SFDHBlock (NAFBlock-style with SFEM, a differential-amplifier-style feature-difference module that suppresses common-mode content) and HFSBlock (learnable filters/mask matrices extracting high-frequency fe | 0.7 dB on GoPro (arXiv 2502.20880 Table 3) |  / AIBNet-S 114 G MACs, AIBNet-B 228 G, AIBNet-L 456 G (Table 7 |  | unknown (other) |
| 59 | UCMNet | CVPR 2026 (per project README 'CVPR'26') | 2026 | 2604.00381 | under-display camera (UDC) restoration | NAFBlock inside own design | Frequency Convolution Module (FCM: FFT amplitude/phase convs then NAF-style SG+SCA) in every encoder/decoder block, plus Uncertainty-Prior Transformer (UPT) blocks in the decoder using a Memory Bank and Context Bank retrieved by an uncertainty map, with horizo | - | 3.2 M / 151.13 G | https://github.com/kdhRick2222/UCMNet | unknown (github) |
| 60 | MambaTM | CVPR 2025 (Highlight per GitHub README) | 2025 | 2504.02697 | video atmospheric turbulence mitigation | unclear | Main restorer is a Mamba (selective SSM) network guided by a learned latent phase distortion (LPD) map, with a cVAE ReBlurNet (NAFNet-based, frozen at restoration time) to learn LPD. Ops: selective-scan SSM, cVAE, NAFNet encoder/decoder. | - |  /  | https://github.com/xg416/MambaTM | yes (github) |
| 61 | PSD | arXiv preprint | 2026 | 2609.34795 | underwater image enhancement (UIEB, LSUI, EUVP), downstream detection | NAFNet baseline modified | Training-only output-level distillation: multilevel Haar DWT of teacher/student outputs, band-specific (low/high frequency) transfer weighted by transmission-derived physical weights and ground-truth reliability masks, plus image-space loss. No inference-time  | 1.97 dB on LSUI (arXiv 2609.34795 Tables II, III) | NAFNet student 0.64 M (teacher 67.89 M) / NAFNet student 1.52 GMACs at 256x256 (teacher 126.17); GFLOP |  | unknown (other) |
| 62 | MID | arXiv preprint (venue not stated) | 2025 | 2503.21377 | unpaired real-world denoising (SIDD, DND) | backbone | Training recipe, not architecture: random input masking so the denoiser also inpaints, iterative noise-sampler refinement from residuals, prediction ensembling at test time. Ops: none new in the network. | 1.2 dB on SIDD validation (arXiv 2503.21377 Table 2, Table 4) |  /  |  | unknown (other) |
| 63 | InterIR | arXiv preprint (venue not stated) | 2025 | 2511.10166 | all-in-one (haze/rain/noise combos), dehaze, derain | NAFBlock inside own design | Deep-unfolding network (second-order semi-smooth Newton, from DeepSU-Net) whose blocks are NAFBlock-style EPBlocks using an 'explainable convolution': per-sample binary threshold mask, pooled to kernel size, softmax-normalised, multiplied onto the conv kernel  | - | 27 M / 22 G (Table 8; resolution not stated in text read) |  | unknown (other) |
| 64 | EvenFormer | CVPR 2025 workshop (NTIRE, CVPRW) | 2025 |  | ambient lighting normalization, shadow removal | NAFBlock inside own design | Two-stage pipeline: stage 1 ViT (window attention) with pixel-wise Gaussian shuffling / inverse shuffling ('even' mechanism) on overlapping patches; stage 2 compact NAFNet refines the merged large image to remove window-blocking artifacts. Ops: softmax window  | 0.712 dB on ntire25-shadow-test / ntire25-ALN-test (CVPRW 2025 Tables 3, 4) | 23 M (EvenFormer in challenge tables) /  |  | unknown (other) |
| 65 | Task-aware QUBO | arXiv preprint (ICLR-style 'Preprint' template) | 2026 | 2609.22238 | real denoising (SIDD Small) as quantization testbed, classification (CIFAR-10) | backbone | No architecture change: a QUBO surrogate allocates per-layer weight/activation bit-widths under a BOP budget, optionally refined by PROTES search, then LSQ+ recovery. Ops: fake quantization (training/analysis). | - |  /  |  | unknown (other) |
| 66 | LoRA-IR | arXiv preprint | 2024 | 2410.15385 | all-in-one: denoise, derain, dehaze, desnow, raindrop, low-light, deblur, 10-task (Setting V) | backbone | CLIP-based Degradation-Guided Router (DG-Router, CLIP ViT features + sliding windows) predicts degradation probabilities; DAM (degradation-guided adaptive modulator, channel-wise scale/shift, Fig. 4d) modulates NAFBlock features; stage 2 fine-tunes sparsely to | - | DG-Router 1.48M trainable (Table 7); total model params not  /  | https://github.com/shallowdream204/LoRA-IR | yes (hf) |
| 67 | DarkIR | CVPR 2025 | 2025 | 2412.13443 | low-light enhancement, low-light deblurring, all-in-one (LLIE+deblur) | NAFBlock inside own design | Encoder EBlock = NAFBlock-style spatial module + frequency-domain MLP (FreMLP: FFT amplitude processing); decoder DBlock = dilated spatial attention module (Di-SpAM, multi-dilation depthwise convs + SCA) + gated MLP. Ops: FFT/iFFT, dilated depthwise conv, Simp | 0.66 dB on LOLBlur (256px crops) (Table 6) | DarkIR-s 0.872M / DarkIR-m 3.31M / DarkIR-l 12.96M / 2.04 / 7.25 / 27.19 GMACs at 256px | https://github.com/cidautai/DarkIR | yes (hf + OneDrive (sharepoint)) |
| 68 | NTN-NoiseTranslation | arXiv preprint (code released) | 2024 | 2412.04727 | real denoising (OOD generalisation) | backbone | A 0.29M-param noise-translation network placed before a frozen Gaussian-trained NAFNet that maps real noise to Gaussian-like noise (Gaussian injection block, FFT-based spectral losses at training time only). |  dB on 8 OOD real-noise sets (avg) (Table 2) | NTN 0.29M (+ NAFNet 29.10M) / NTN 1.07 GMACs (NAFNet 16.23) at 256x256 | https://github.com/dhryougit/learning-to-translate-noise | yes (gdrive) |
| 69 | FLOL | IEEE TIP 2026 (per paper header) | 2026 | 2501.09718 | low-light enhancement | unclear | Two-stage tiny network: Fourier-domain illumination stage (amplitude processing, FFT/iFFT) + spatial denoising stage with depthwise convs and SimpleGate. | 0.5 dB on LOLv2-Real (Table VI) | FLOL 0.094M; FLOL+ 0.06M / FLOL 7.62 G (32 ch) per Table VI right | https://github.com/cidautai/FLOL | yes (github repo) |
| 70 | SelfCryoET-VolumeShuffle | WACV 2025 | 2024 | 2411.15248 | denoise (3D cryo-ET, self-supervised) | NAFBlock inside own design | 3D J-invariant blind-spot U-Net: centrally-masked convs, volume unshuffle/shuffle instead of pooling, NAF-style gating. Ops: 3D conv, pixel-(un)shuffle. | - |  /  | https://github.com/Xiwei-web/SelfCryoET | no () |
| 71 | FGS-VideoDenoise | arXiv preprint | 2024 | 2411.09798 | video denoise (fluorescence) | NAFBlock inside own design | Causal video denoisers (BL-SW sliding window, BL-RNN recurrent, BL-A&M) built from NAFBlocks, with a laser-leakage-light noise model. Ops: conv, recurrence. | 1.13 dB on OL-combined synthetic, Sm=50 avg over Lm (Table II) |  /  |  | no () |
| 72 | UniRestore | CVPR 2025 (Highlight) | 2025 | 2501.13134 | perceptual restoration (multi-degradation), task-oriented restoration (cls/seg) | NAFBlock inside own design | Stable-Diffusion based restorer; a Complementary Feature Restoration Module (NAFBlock + group conv) in the VAE encoder and task-feature adapters with prompts. Ops: latent diffusion, prompts, attention. | - | 21.03M tuned parameters /  | https://github.com/unirestore/UniRestore | yes (gdrive) |
| 73 | DExNet | IEEE TPAMI 2025 | 2025 | 2503.01938 | reflection removal | NAFBlock inside own design | Deep unfolding of a convolutional-dictionary exclusion model; NAFBlocks act as learned proximal operators inside each unrolled stage. Ops: conv, transposed conv, NAFBlock. | - | DExNetS 4.52M / DExNetL 9.66M / DExNetS 111.00 GFLOPs (Table 4) | https://github.com/jjhuangcs/DExNet | unknown () |
| 74 | UPADNet | arXiv preprint (code released) | 2026 | 2607.00251 | motion deblur | NAFBlock inside own design | Unrolled phase/amplitude-decomposed deblurring; NAF-style SG+SCA module generates per-stage weights and frequency filters. Ops: FFT phase/amplitude, unrolling. | - | 27.0M /  | https://github.com/SamiraMalek/Phase-Unrolling | no () |

## (c) Reported results per degradation type

Only the paper's own model(s); values copied from the cited table. "params" is the paper-level figure from papers.json (may refer to a different variant).


### Derain (81 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| MaskDCPT | NAFNet + MaskDCPT | Rain200L (5D all-in-one) (derain) | 39.92 | 0.986 | Table I (LPIPS 0.008, FID 4.21) |  |
| MaskDCPT | NAFNet (plain baseline) | Rain200L (5D all-in-one) (derain) | 35.56 | 0.967 | Table I |  |
| DACG-IR (AGF on NAFNet) | DACG-IR | Rain100L (3-task) (derain) | 39.28 | 0.986 | Table I | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | Rain100L (5-task) (derain) | 39.24 | 0.986 | Table II | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | Rain100L (derain (single-task)) | 39.06 | 0.985 | Table IV | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | SPA-Data (derain (single-task)) | 48.36 | 0.992 | Table IV | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | NAFNet + AGF | Rain100L (3-task) (derain) | 33.71 | 0.956 | Table VII | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| BiDeMem | BiRank Memory | BSD68/Urban100/Rain100L/Haze4K avg (all-in-one (denoise+derain+dehaze), average of eight seen tests) | 29.7529 | 0.8865 | Table 2 | 17.11M NAFNet; 18.02M BiRank Memory |
| ORCANet | ORCANet (paper text writes OCRANet) | MOT17 (SEUD video weather (rain/haze/snow) setting 1: single weather type, smoothly varying severity) | 37.88 | 0.9807 | Table I | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | MOT17 (SEUD video weather (rain/haze/snow) setting 2: single type with type transitions (haze/rain/snow)) | 35.22 | 0.9795 | Table I | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | DAVIS-test (SEUD video weather (rain/haze/snow) setting 1: single weather type, smoothly varying severity) | 32.86 | 0.9852 | Table I | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | DAVIS-test (SEUD video weather (rain/haze/snow) setting 2: single type with type transitions (haze/rain/snow)) | 28.43 | 0.9687 | Table I | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | MOT17 (SEUD video weather (rain/haze/snow) setting 3: fixed compound types, time-varying severity) | 32.4 | 0.9721 | Table II | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | MOT17 (SEUD video weather (rain/haze/snow) setting 4: compound types, independently evolving severities) | 30.02 | 0.9743 | Table II | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | MOT17 (SEUD video weather (rain/haze/snow) setting 5: open-world mixture) | 36.06 | 0.9847 | Table II | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | DAVIS-test (SEUD video weather (rain/haze/snow) setting 3: fixed compound types, time-varying severity) | 29.24 | 0.9613 | Table II | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | DAVIS-test (SEUD video weather (rain/haze/snow) setting 4: compound types, independently evolving severities) | 27.14 | 0.945 | Table II | 70.0 M |
| ORCANet | ORCANet (paper text writes OCRANet) | DAVIS-test (SEUD video weather (rain/haze/snow) setting 5: open-world mixture) | 31.96 | 0.9776 | Table II | 70.0 M |
| CPL (CPLIR) | PromptIR+CPL | Rain100L (derain) | 38.77 | 0.985 | Table I | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | Rain100L (derain) | 38.2 | 0.983 | Table II | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: rain) | 40.91 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | Outdoor-Rain (rain+haze) | 32.16 | 0.9417 | Table IV | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | RainDrop (raindrop) | 32.73 | 0.9428 | Table IV | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | WeatherBench (real derain) | 36.57 | 0.958 | Table V | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | NAFNet+CPL | Rain100L (derain) | 37.47 | 0.973 | Table X | PromptIR-based CPL model: not stated (Pr |
| DA2Diff | DA2Diff | RainDrop test (raindrop) | 33.01 | 0.9451 | Table I |  |
| DA2Diff | DA2Diff | Outdoor-Rain (Test1) (rain + haze) | 31.58 | 0.9388 | Table II |  |
| CSUD | CSUD (unsupervised, NAFNet-32) | Rain100L (rain) | 33.28 | 0.954 | Table 1 |  |
| CSUD | CSUD | Rain100H (rain) | 24.42 | 0.808 | Table 1 |  |
| CSUD | CSUD | Rain12 (rain) | 34.56 | 0.951 | Table 1 |  |
| CSUD | CSUD | Rain800 (rain) | 23.58 | 0.795 | Table 1 |  |
| CSUD | CSUD | RealRain1K-L (rain (real)) | 32.71 | 0.959 | Table 1 |  |
| CSUD | CSUD | RealRain1K-H (rain (real)) | 29.67 | 0.928 | Table 1 |  |
| CSUD | CSUD | RealRain1K-L (rain, generalization (trained on Rain100L)) | 29.21 | 0.928 | Table 2 |  |
| CSUD | CSUD | RealRain1K-H (rain, generalization (trained on Rain100L)) | 25.45 | 0.878 | Table 2 |  |
| CSUD | CSUD | SPA-data (rain, generalization (trained on Rain100L)) | 33.57 | 0.939 | Table 2 |  |
| CSUD | CSUD | RainDS (real streak subset) (rain, generalization (trained on Rain100L)) | 22.54 | 0.613 | Table 2 |  |
| CSUD | CSUD | Night-Rain (night rain, generalization) | 25.94 | 0.805 | Table 2 |  |
| IMDNet | IMDNet | MDIR H+R+N (haze+rain+noise) | 31.19 | 0.91 | Table 1 | 24 M |
| IMDNet | IMDNet | MDIR H+R (haze+rain) | 33.21 | 0.973 | Table 1 | 24 M |
| IMDNet | IMDNet | MDIR R+N (rain+noise) | 32.15 | 0.918 | Table 1 | 24 M |
| IMDNet | IMDNet | MDIR R (rain) | 40.14 | 0.988 | Table 1 | 24 M |
| IMDNet | IMDNet | Test100 (derain) | 32.02 | 0.922 | Table 3 | 24 M |
| IMDNet | IMDNet | Test1200 (derain) | 34.46 | 0.939 | Table 3 | 24 M |
| IMDNet | IMDNet | Rain100H (derain) | 32.42 | 0.914 | Table 3 | 24 M |
| IMDNet | IMDNet | Rain100L (derain) | 40.1 | 0.985 | Table 3 | 24 M |
| IMDNet | IMDNet | Average of 4 (derain) | 34.75 | 0.94 | Table 3 | 24 M |
| RouteWinFormer | RWF-S | Rain100H (derain) | 31.49 | 0.904 | Table 5 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-S | Rain100L (derain) | 38.92 | 0.977 | Table 5 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-S | Test1200 (derain) | 33.69 | 0.927 | Table 5 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | all-in-one R+S+H+B+N (3-/5-task mixed setting) (derain) | 31.11 | 0.918 | Table I |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Test100 (derain (task-aligned)) | 32.66 | 0.925 | Table II |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Test1200 (derain (task-aligned)) | 35.02 | 0.941 | Table II |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Rain100H (derain (task-aligned)) | 33.07 | 0.921 | Table II |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Rain100L (derain (task-aligned)) | 40.38 | 0.985 | Table II |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Average (derain (task-aligned)) | 35.28 | 0.943 | Table II |  |
| RGSUD | RGSUD (NAFNet derainer) | Rain100L (derain (unsupervised, trained on each dataset's unpaired data)) | 34.41 | 0.967 | Table 1 | 29.1 M trainable (whole framework incl.  |
| RGSUD | RGSUD (NAFNet derainer) | Rain200L (derain (unsupervised, trained on each dataset's unpaired data)) | 33.89 | 0.961 | Table 1 | 29.1 M trainable (whole framework incl.  |
| RGSUD | RGSUD (NAFNet derainer) | DID-Data (derain (unsupervised, trained on each dataset's unpaired data)) | 29.07 | 0.866 | Table 1 | 29.1 M trainable (whole framework incl.  |
| RGSUD | RGSUD (NAFNet derainer) | DDN-Data (derain (unsupervised, trained on each dataset's unpaired data)) | 29.59 | 0.898 | Table 1 | 29.1 M trainable (whole framework incl.  |
| RGSUD | RGSUD (NAFNet derainer) | SPA-Data (derain (unsupervised, trained on each dataset's unpaired data)) | 35.5 | 0.957 | Table 1 | 29.1 M trainable (whole framework incl.  |
| RGSUD | RGSUD (NAFNet derainer) | RealRain1K-L (derain (unsupervised, trained on each dataset's unpaired data)) | 32.88 | 0.955 | Table 1 | 29.1 M trainable (whole framework incl.  |
| RGSUD | RGSUD (NAFNet derainer) | Night-Rain (derain (unsupervised, trained on each dataset's unpaired data)) | 30.54 | 0.897 | Table 1 | 29.1 M trainable (whole framework incl.  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers, frozen base | RobustSPRING (NAFNet) (rain (+noise sigma 0.1)) | 28.63 | 0.88 | Table 2 |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers, unfrozen base | RobustSPRING (NAFNet) (rain (+noise sigma 0.1)) | 32.61 | 0.938 | Table 2 |  |
| RwF | RwF-NAFNet | own 5-domain DIV2K-based benchmark, final avg A_B (5-domain avg (noise, blur, rain, haze, low-light), oracle routing) | 24.03 | 0.8003 | Table 1 | NAFNet backbone 30.45M + 1.29M per-domai |
| InterIR | InterIR | MDIR set (own combos of H,R,N) (haze+rain+noise) | 30.22 | 0.88 | Table 1 | 27 M |
| InterIR | InterIR | MDIR set (haze+rain) | 32.46 | 0.963 | Table 1 | 27 M |
| InterIR | InterIR | MDIR set (rain+noise) | 31.85 | 0.885 | Table 1 | 27 M |
| InterIR | InterIR | MDIR set (rain) | 39.33 | 0.984 | Table 1 | 27 M |
| InterIR | InterIR | Test100 (derain) | 32.65 | 0.919 | Table 3 | 27 M |
| InterIR | InterIR | Test1200 (derain) | 35.02 | 0.94 | Table 3 | 27 M |
| InterIR | InterIR | Rain100H (derain) | 31.5 | 0.898 | Table 3 | 27 M |
| InterIR | InterIR | Rain100L (derain) | 40.83 | 0.985 | Table 3 | 27 M |
| InterIR | InterIR | Average (4 sets) (derain) | 35.0 | 0.936 | Table 3 | 27 M |
| LoRA-IR | LoRA-IR | Outdoor-Rain (derain+dehaze) | 32.62 | 0.9447 | Table 1b | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | RainDrop (raindrop) | 33.39 | 0.9489 | Table 1c | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Rain100L (3-task) (derain) | 37.75 | 0.979 | Table 2 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | WeatherStream (real adverse weather: rain) | 25.22 |  | Table 3 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | merged deraining (Setting IV) (deraining (5 sets)) | 32.35 | 0.924 | Table 4 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Rain&Haze [23] (rain&haze mixed (unseen)) | 15.41 | 0.642 | Table 9 | DG-Router 1.48M trainable (Table 7); tot |

### Dehaze (43 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| FogChamber-NAFNet | NAFNet | Fog-chamber 552-image test (dehaze) | 24.33 | 0.7912 | Abstract / Sec. 4 |  |
| FogChamber-NAFNet | NAFNet | O-HAZE+NH-HAZE mixed non-overlapping split (paired fine-tune) (dehaze) | 20.71 | 0.683 | Abstract |  |
| FogChamber-NAFNet | NAFNet | NTIRE 2026 night dehaze 2-image internal probe (night dehaze) | 24.77 | 0.77 | Sec. 4 (probe only) |  |
| MaskDCPT | NAFNet + MaskDCPT | SOTS (5D all-in-one) (dehaze) | 31.4 | 0.978 | Table I (LPIPS 0.012, FID 3.39) |  |
| MaskDCPT | NAFNet (plain baseline, same training) | SOTS (5D all-in-one) (dehaze) | 25.23 | 0.939 | Table I |  |
| FrDiff | FrDiff | SOTS-Indoor (haze (unpaired training)) | 27.43 | 0.957 | Table 1 | 8.76 M |
| FrDiff | FrDiff | SOTS-Outdoor (haze (unpaired training)) | 22.75 | 0.914 | Table 1 | 8.76 M |
| FrDiff | FrDiff | HSTS-Synth (haze (unpaired training)) | 23.24 | 0.923 | Table 1 | 8.76 M |
| FrDiff | FrDiff | I-HAZE (haze (unpaired training)) | 15.35 | 0.763 | Table 1 | 8.76 M |
| DACG-IR (AGF on NAFNet) | DACG-IR | SOTS (3-task) (dehaze) | 31.6 | 0.983 | Table I | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | SOTS (5-task) (dehaze) | 31.63 | 0.981 | Table II | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | SOTS-outdoor (dehaze (single-task)) | 32.21 | 0.983 | Table IV | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | SOTS-indoor (dehaze (single-task)) | 40.52 | 0.996 | Table IV | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | NAFNet + AGF | SOTS (3-task) (dehaze) | 29.04 | 0.969 | Table VII | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| MS-DehazeNet (Rehazy) | MS-DehazeNet (Ours) | SOTS-Indoor (haze (unpaired training)) | 29.9 | 0.9709 | Table 1 (CIEDE 2.299) | 1.57M |
| MS-DehazeNet (Rehazy) | MS-DehazeNet (Ours) | SOTS-Outdoor (haze (unpaired training)) | 28.15 | 0.961 | Table 1 (CIEDE 3.823) | 1.57M |
| MS-DehazeNet (Rehazy) | MS-DehazeNet (Ours) | I-HAZE (haze (unpaired training)) | 16.93 | 0.8185 | Table 1 (CIEDE 12.020) | 1.57M |
| CPL (CPLIR) | PromptIR+CPL | SOTS (dehaze) | 31.27 | 0.98 | Table I | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | SOTS (dehaze) | 30.82 | 0.978 | Table II | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: haze) | 28.29 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | WeatherBench (real dehaze) | 24.48 | 0.747 | Table V (LPIPS 0.339) | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | NAFNet+CPL | SOTS (dehaze) | 28.18 | 0.951 | Table X | PromptIR-based CPL model: not stated (Pr |
| CLIP-NTHaze (NTIRE 2026 night dehazing, team07) | NAFNet-100k | NHM-20 (public 20-pair split, PSNR-Y/SSIM-Y primary) (night-time haze) | 25.0125 | 0.904238 | Table 3 (PSNR-Y/SSIM-Y; RGB 18.7441/0.782752) |  |
| CLIP-NTHaze (NTIRE 2026 night dehazing, team07) | Weighted Ensemble | NHM-20 (night-time haze) | 24.8875 | 0.905079 | Table 3 (PSNR-Y/SSIM-Y; RGB 18.3813/0.764708) |  |
| CLIP-NTHaze (NTIRE 2026 night dehazing, team07) | Input (hazy baseline) | NHM-20 (night-time haze) | 23.4697 | 0.887581 | Table 3 (PSNR-Y/SSIM-Y; RGB 19.4925/0.811362) - for reference, RGB PSNR of outputs is below the input |  |
| UniCoRN | UniCoRN | Blur+Haze (blur+haze) | 28.83 | 0.673 | Table 2 |  |
| UniCoRN | UniCoRN | RESIDE (dehaze) | 29.9 |  | Table 4 (PSNR/LPIPS only; values read from the Table 4 figure-row text, LPIPS 0.174) |  |
| IMDNet | IMDNet | MDIR H+N (haze+noise) | 29.01 | 0.895 | Table 1 | 24 M |
| IMDNet | IMDNet | MDIR H (haze) | 31.73 | 0.972 | Table 1 | 24 M |
| IMDNet | IMDNet | SOTS-Indoor (dehaze) | 42.17 | 0.996 | Table 2 | 24 M |
| IMDNet | IMDNet | SOTS-Outdoor (dehaze) | 40.64 | 0.992 | Table 2 | 24 M |
| RouteWinFormer | RWF-S | Haze4K (dehaze) | 35.08 | 0.99 | Table 4 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-S | NH-HAZE (dehaze) | 21.49 | 0.69 | Table 4 (SSIM as printed) | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | all-in-one R+S+H+B+N (3-/5-task mixed setting) (dehaze) | 40.86 | 0.996 | Table I |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | SOTS-Indoor (dehaze (task-aligned)) | 42.14 | 0.997 | Table IV |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | SOTS-Outdoor (dehaze (task-aligned)) | 39.55 | 0.989 | Table IV |  |
| InterIR | InterIR | MDIR set (haze+noise) | 29.06 | 0.883 | Table 1 | 27 M |
| InterIR | InterIR | MDIR set (haze) | 31.88 | 0.968 | Table 1 | 27 M |
| InterIR | InterIR | SOTS-Indoor (dehaze) | 41.98 | 0.996 | Table 2 | 27 M |
| InterIR | InterIR | SOTS-Outdoor (dehaze) | 39.77 | 0.989 | Table 2 | 27 M |
| LoRA-IR | LoRA-IR | SOTS (3-task) (dehaze) | 30.68 | 0.961 | Table 2 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | WeatherStream (real adverse weather: haze) | 24.39 |  | Table 3 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | RESIDE (Setting IV) (dehaze) | 35.74 | 0.986 | Table 4 | DG-Router 1.48M trainable (Table 7); tot |

### Desnow (22 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| CPL (CPLIR) | PromptIR+CPL | Snow100K-S (snow) | 37.82 | 0.9667 | Table IV | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | Snow100K-L (snow) | 32.27 | 0.928 | Table IV | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | WeatherBench (real desnow) | 30.02 | 0.863 | Table V | PromptIR-based CPL model: not stated (Pr |
| DA2Diff | DA2Diff | Snow100K-L (snow) | 31.42 | 0.9158 | Table III |  |
| DA2Diff | DA2Diff | Snow100K-real (snow (real, no-reference)) |  |  | Table IV: NIQE 2.9586, CLIP-IQA 0.5151, MANIQA 0.3996 |  |
| IMDNet | IMDNet | CSD (desnow) | 38.44 | 0.98 | Table 8 (appendix) | 24 M |
| IMDNet | IMDNet | SRRS (desnow) | 33.98 | 0.96 | Table 8 | 24 M |
| IMDNet | IMDNet | Snow100K (desnow) | 34.71 | 0.96 | Table 8 | 24 M |
| RouteWinFormer | RWF-S | CSD (desnow) | 40.08 | 0.99 | Table 3 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-S | SRRS (desnow) | 32.37 | 0.98 | Table 3 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| SnowMaster | SnowMaster (NAFNet-based) | Snow100K-realistic (desnow (real, no-ref metrics)) |  |  | Table 2: BRISQUE 16.305, NIQE 2.797, PIQE 30.162, PAQ2-PIQ 70.042 (no PSNR/SSIM) |  |
| SnowMaster | SnowMaster (NAFNet-based) | RealSnow10K (desnow (real, no-ref metrics)) |  |  | Table 2: BRISQUE 17.546, NIQE 3.058, PIQE 29.742, PAQ2-PIQ 70.304 (no PSNR/SSIM) |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | all-in-one R+S+H+B+N (3-/5-task mixed setting) (desnow) | 34.01 | 0.961 | Table I |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | CSD (desnow (task-aligned)) | 38.35 | 0.98 | Table III |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | SRRS (desnow (task-aligned)) | 33.86 | 0.98 | Table III |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Snow100K (desnow (task-aligned)) | 34.45 | 0.96 | Table III |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers, frozen base | RobustSPRING (NAFNet) (snow (+noise sigma 0.1)) | 31.34 | 0.914 | Table 2 |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers, unfrozen base | RobustSPRING (NAFNet) (snow (+noise sigma 0.1)) | 35.2 | 0.956 | Table 2 |  |
| LoRA-IR | LoRA-IR | Snow100K-S (desnow) | 37.89 | 0.9683 | Table 1a | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Snow100K-L (desnow) | 32.28 | 0.9296 | Table 1a | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | WeatherStream (real adverse weather: snow) | 23.31 |  | Table 3 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Snow100K (2 sets, Setting IV) (desnow) | 34.16 | 0.941 | Table 4 | DG-Router 1.48M trainable (Table 7); tot |

### Denoise (115 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| UNet-- | NAFNet+UNet-- | SIDD (real denoise) | 40.01 | 0.96 | Table 4 | 29.98 MB (reported in MB; NAFNet 29.16 M |
| NAFNet-Baselines-CIFAR10 | NAFNet baseline | CIFAR10 (blur+noise (synthetic)) | 29.37 | 0.9565 | Table I |  |
| NAFNet-Baselines-CIFAR10 | A3 LayerNorm->GroupNorm | CIFAR10 (blur+noise (synthetic)) | 29.38 | 0.9562 | Table I |  |
| DRIFT | DRIFT-MFP | own held-out test set, 150 12MP images (multi-frame noise (raw burst)) | 37.49 | 0.97 | Table 1 (LPIPS 0.05, FID 10.734) |  |
| MaskDCPT | NAFNet + MaskDCPT | BSD68 (5D, as labelled Denoising; sigma not stated in extracted row) (denoise) | 31.41 | 0.894 | Table I (LPIPS 0.076, FID 26.55) |  |
| MaskDCPT | NAFNet (plain baseline) | BSD68 (5D) (denoise) | 31.02 | 0.883 | Table I |  |
| DACG-IR (AGF on NAFNet) | DACG-IR | CBSD68 (3-task) (denoise sigma15) | 34.25 | 0.938 | Table I | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | CBSD68 (3-task) (denoise sigma25) | 31.6 | 0.892 | Table I | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | CBSD68 (3-task) (denoise sigma50) | 28.35 | 0.808 | Table I | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | CBSD68 (5-task) (denoise sigma25) | 31.57 | 0.89 | Table II | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | NAFNet + AGF | CBSD68 (3-task) (denoise sigma15/25/50) |  |  | Table VII: 33.32/0.920, 30.73/0.872, 27.43/0.772 | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| NGPS | NGPS (NAFNet-32) | AAPM-Mayo (low-dose CT noise (quarter dose)) | 36.68 | 0.8986 | Table 2 |  |
| NGPS | NGPS (NAFNet-32) | IXI-T1 MRI (Rician noise 5%) | 30.83 | 0.8879 | Suppl. Table S1 |  |
| NGPS | NGPS (NAFNet-32) | IXI-T1 MRI (Rician noise 7%) | 27.04 | 0.8135 | Suppl. Table S1 |  |
| NGPS | NGPS (NAFNet-32) | IXI-T1 MRI (Rician noise 9%) | 24.21 | 0.7459 | Suppl. Table S1 |  |
| JD3Net | JD3Net | HDD (joint demosaic+denoise (unified, ISO400-3200, single/quad/nona)) | 51.05 |  | Table 4 (Avg of unified model) |  |
| JD3Net | JD3Net-S | HDD (joint demosaic+denoise (unified)) | 50.6 |  | Table 4 (Avg) |  |
| JD3Net | JD3Net | HDD (joint demosaic+denoise ISO3200 Single) | 49.36 |  | Table 4 / Table 7 |  |
| JD3Net | JD3Net | HybridEVS (MIPI) synthetic, Kodak (quad-Bayer demosaicing) | 39.63 | 0.991 | Table 5 |  |
| JD3Net | JD3Net | Kodak (Bayer demosaicing) | 43.65 |  | Table 6 |  |
| JD3Net | JD3Net-S | Kodak (Bayer demosaicing) | 42.27 |  | Table 6 |  |
| CPL (CPLIR) | PromptIR+CPL | CBSD68 (denoise sigma15) | 34.15 | 0.933 | Table I (3-task) | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | CBSD68 (denoise sigma25) | 31.5 | 0.889 | Table I | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | CBSD68 (denoise sigma50) | 28.23 | 0.8 | Table I | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | CBSD68 (denoise sigma25 (5-task)) | 31.41 | 0.887 | Table II (5-task; sigma stated not given in text, single column) | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: noise) | 31.28 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | NAFNet+CPL | CBSD68 (denoise (5-task)) | 31.15 | 0.883 | Table X | PromptIR-based CPL model: not stated (Pr |
| NAFRecon / LSGNet (MRI token-mixing study) | NAFNet (minimal baseline) | SNAP carotid (MRI denoising (coil absence)) | 19.48 | 0.4452 | Table 4 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | LSGNet | SNAP carotid (MRI denoising (coil absence)) | 19.56 | 0.453 | Table 4 |  |
| ORNet / Enhanced GT (Beyond the Ground Truth) | FFTformer+ORNet | GoPro test (GoPro deblur OOD (extra Gaussian blur sigma=2.5)) | 24.58 | 0.767 | Table 2 (PSNR vs original GT; vs enhanced GT 23.81/0.7405) | 4.5 M (ORNet) |
| ORNet / Enhanced GT (Beyond the Ground Truth) | FFTformer+ORNet | GoPro test (GoPro deblur OOD (extra white noise sigma=9)) | 24.41 | 0.6179 | Table 3 (vs original GT; vs enhanced GT 23.97/0.6057) | 4.5 M (ORNet) |
| ORNet / Enhanced GT (Beyond the Ground Truth) | NAFNet+ORNet | SIDD (SIDD denoise (ID)) |  |  | Table 1 reports only perceptual metrics (MUSIQ 35.87, MANIQA 0.4380); no PSNR/SSIM | 4.5 M (ORNet) |
| SUPER (CG-SUPER) | CG-SUPER | SIDD (real noise denoising) | 40.416 | 0.964 | Table 3 (40.416 +/- 0.003, n=10) |  |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (i.i.d Gaussian denoise (sigma 30/50/70)) | 33.94 | 0.921 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (i.i.d Gaussian denoise (sigma 30/50/70)) | 29.57 | 0.87 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (complex denoise (four cases)) | 33.46 | 0.918 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (complex denoise (four cases)) | 29.41 | 0.867 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| UniCoRN | UniCoRN | Div2k Noise+Blur (noise+blur) | 28.55 | 0.717 | Table 2 |  |
| UniCoRN | UniCoRN | CBSD68 (denoise) | 29.3 |  | Table 4 (LPIPS 0.301) |  |
| IMDNet | IMDNet | MDIR N (noise) | 33.86 | 0.932 | Table 1 | 24 M |
| IMDNet | IMDNet | CBSD68 (denoise sigma15) | 34.77 |  | Table 4 | 24 M |
| IMDNet | IMDNet | CBSD68 (denoise sigma25) | 32.14 |  | Table 4 | 24 M |
| IMDNet | IMDNet | CBSD68 (denoise sigma50) | 29.17 |  | Table 4 | 24 M |
| IMDNet | IMDNet | Kodak24 (denoise sigma15) | 35.55 |  | Table 4 | 24 M |
| IMDNet | IMDNet | Kodak24 (denoise sigma25) | 33.01 |  | Table 4 | 24 M |
| IMDNet | IMDNet | Kodak24 (denoise sigma50) | 30.09 |  | Table 4 | 24 M |
| IMDNet | IMDNet | Urban100 (denoise sigma15) | 34.87 |  | Table 4 | 24 M |
| IMDNet | IMDNet | Urban100 (denoise sigma25) | 32.34 |  | Table 4 | 24 M |
| IMDNet | IMDNet | Urban100 (denoise sigma50) | 29.39 |  | Table 4 | 24 M |
| Poisson2Gaussian | P2G-NAF | SIDD Raw (raw denoise (self-supervised)) | 50.53 | 0.992 | Table 1 |  |
| Poisson2Gaussian | P2G-NAF | FMDD (microscopy denoise (self-supervised)) | 36.85 | 0.925 | Table 1 |  |
| Poisson2Gaussian | P2G-NAF | W2S (microscopy denoise (self-supervised)) | 34.27 | 0.875 | Table 1 |  |
| Poisson2Gaussian | P2G-U (UNet) | SIDD Raw (raw denoise (self-supervised)) | 46.45 | 0.984 | Table 1 |  |
| Poisson2Gaussian | P2G-U (UNet) | FMDD (microscopy denoise (self-supervised)) | 37.54 | 0.939 | Table 1 |  |
| Poisson2Gaussian | P2G-U (UNet) | W2S (microscopy denoise (self-supervised)) | 35.44 | 0.91 | Table 1 |  |
| Poisson2Gaussian | NAFNet (supervised) | SIDD Raw (raw denoise (supervised reference)) | 51.05 | 0.989 | Table 1 |  |
| Poisson2Gaussian | NAFNet (supervised) | FMDD (microscopy denoise (supervised reference)) | 36.5 | 0.917 | Table 1 |  |
| Poisson2Gaussian | NAFNet (supervised) | W2S (microscopy denoise (supervised reference)) | 33.98 | 0.875 | Table 1 |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | all-in-one R+S+H+B+N (3-/5-task mixed setting) (denoise sigma15) | 33.76 | 0.963 | Table I |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | CBSD68 (denoise sigma15 (task-aligned)) | 34.44 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | CBSD68 (denoise sigma25 (task-aligned)) | 31.69 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | CBSD68 (denoise sigma50 (task-aligned)) | 28.5 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Kodak24 (denoise sigma15 (task-aligned)) | 35.38 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Kodak24 (denoise sigma25 (task-aligned)) | 32.89 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Kodak24 (denoise sigma50 (task-aligned)) | 29.86 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Urban100 (denoise sigma15 (task-aligned)) | 34.94 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Urban100 (denoise sigma25 (task-aligned)) | 32.56 |  | Table VI |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | Urban100 (denoise sigma50 (task-aligned)) | 29.54 |  | Table VI |  |
| F2R (Frames2Residual) | F2R | DAVIS (video Gaussian denoise sigma=10) | 40.25 | 0.976 | Table 1 |  |
| F2R (Frames2Residual) | F2R | DAVIS (video Gaussian denoise sigma=20) | 37.33 | 0.958 | Table 1 |  |
| F2R (Frames2Residual) | F2R | DAVIS (video Gaussian denoise sigma=30) | 35.56 | 0.94 | Table 1 |  |
| F2R (Frames2Residual) | F2R | DAVIS (video Gaussian denoise sigma=40) | 34.3 | 0.923 | Table 1 |  |
| F2R (Frames2Residual) | F2R | DAVIS (video Gaussian denoise sigma=50) | 33.28 | 0.906 | Table 1 |  |
| F2R (Frames2Residual) | F2R | DAVIS (video Gaussian denoise sigma=average) | 36.14 | 0.941 | Table 1 |  |
| F2R (Frames2Residual) | F2R | Set8 (video Gaussian denoise sigma=10) | 37.85 | 0.958 | Table 1 |  |
| F2R (Frames2Residual) | F2R | Set8 (video Gaussian denoise sigma=20) | 35.38 | 0.935 | Table 1 |  |
| F2R (Frames2Residual) | F2R | Set8 (video Gaussian denoise sigma=30) | 33.82 | 0.913 | Table 1 |  |
| F2R (Frames2Residual) | F2R | Set8 (video Gaussian denoise sigma=40) | 32.68 | 0.894 | Table 1 |  |
| F2R (Frames2Residual) | F2R | Set8 (video Gaussian denoise sigma=50) | 31.75 | 0.875 | Table 1 |  |
| F2R (Frames2Residual) | F2R | Set8 (video Gaussian denoise sigma=average) | 34.3 | 0.915 | Table 1 |  |
| F2R (Frames2Residual) | F2R | CRVD indoor (real raw video denoise ISO 1600) | 49.41 |  | Table 2 |  |
| F2R (Frames2Residual) | F2R | CRVD indoor (real raw video denoise ISO 3200) | 47.52 |  | Table 2 |  |
| F2R (Frames2Residual) | F2R | CRVD indoor (real raw video denoise ISO 6400) | 45.66 |  | Table 2 |  |
| F2R (Frames2Residual) | F2R | CRVD indoor (real raw video denoise ISO 12800) | 43.03 |  | Table 2 |  |
| F2R (Frames2Residual) | F2R | CRVD indoor (real raw video denoise ISO 25600) | 42.82 |  | Table 2 |  |
| F2R (Frames2Residual) | F2R | CRVD indoor (real raw video denoise ISO average) | 45.69 |  | Table 2 |  |
| SPI/SKD bone scintigraphy (NAFNet+) | NAFNet+ | RBS (rapid-scan noise (medical)) | 39.39 | 0.9227 | Table I |  |
| SPI/SKD bone scintigraphy (NAFNet+) | Restormer+ | RBS (rapid-scan noise (medical)) | 38.0 | 0.9238 | Table I |  |
| SPI/SKD bone scintigraphy (NAFNet+) | SwinIR+ | RBS (rapid-scan noise (medical)) | 34.14 | 0.9163 | Table I |  |
| TIDY | TIDY | IRE (thermal denoise (synthetic stripe/noise)) | 36.49 | 0.9547 | Table I |  |
| TIDY | TIDY | SCaN-TIR (thermal denoise (real clean-noisy indoor)) | 14.11 | 0.3578 | Table I |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers | NFS (NAFNet) (Gaussian denoising of video + patch drop) | 35.46 |  | Table 1 (instability 20.42) |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers | NFS (NAFNet) (denoise + elastic distortion) | 30.78 |  | Table 1 |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers | NFS (NAFNet) (denoise + frame drop) | 27.34 |  | Table 1 (base 33.42, lower) |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers | NFS (NAFNet) (denoise + JPEG) | 32.19 |  | Table 1 |  |
| Instant Video Models (stabilizers) | NAFNet + stabilizers | NFS (NAFNet) (denoise + impulse noise) | 32.04 |  | Table 1 |  |
| MID | MID | SIDD validation (real denoise (unpaired)) | 38.05 | 0.949 | Table 1 |  |
| MID | MID | SIDD benchmark (real denoise (unpaired)) | 38.03 | 0.906 | Table 1 (dagger value as printed) |  |
| MID | MID | DND benchmark (real denoise (unpaired)) | 38.38 | 0.942 | Table 1 |  |
| InterIR | InterIR | MDIR set (noise) | 32.75 | 0.926 | Table 1 | 27 M |
| Task-aware QUBO | NAFBlock HalfUNet | SIDD Small (640 patches, own split) (denoise (4.482% BOPs, QUBO+PROTES, LSQ+, 6.25% target block)) | 37.171 | 0.9308 | Table 1 |  |
| Task-aware QUBO | NAFBlock HalfUNet | SIDD Small (denoise (FP32 reference)) | 37.263 | 0.9328 | Table 1 |  |
| Task-aware QUBO | NAFNetSmall | SIDD Small (denoise (4.107% BOPs, QUBO+PROTES, LSQ+)) | 34.079 | 0.8514 | Table 2 |  |
| Task-aware QUBO | NAFNetSmall | SIDD Small (denoise (FP32 reference)) | 34.743 | 0.871 | Table 2 |  |
| LoRA-IR | LoRA-IR | BSD68 (denoise sigma15) | 34.06 | 0.935 | Table 2 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | BSD68 (denoise sigma25) | 31.42 | 0.891 | Table 2 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | BSD68 (denoise sigma50) | 28.18 | 0.803 | Table 2 | DG-Router 1.48M trainable (Table 7); tot |
| NTN-NoiseTranslation | NAFNet+NTN | SIDD val (real denoise) | 39.24 | 0.957 | Table 2 | NTN 0.29M (+ NAFNet 29.10M) |
| NTN-NoiseTranslation | NAFNet+NTN | OOD avg (Poly, CC, HighISO, iPhone, Huawei, OPPO, Sony, Xiaomi) (real denoise) | 39.94 | 0.9826 | Table 2 | NTN 0.29M (+ NAFNet 29.10M) |
| NTN-NoiseTranslation | NAFNet+NTN | SIDD val (denoiser fine-tuned) (real denoise) | 39.56 | 0.958 | Table 5 | NTN 0.29M (+ NAFNet 29.10M) |
| SelfCryoET-VolumeShuffle | Ours | SHREC2020 (denoise (AWGN sigma=0.2)) | 35.79 | 0.936 | Table 6 |  |
| SelfCryoET-VolumeShuffle | Ours | SHREC2021 (denoise (AWGN sigma=0.2)) | 37.64 | 0.784 | Table 6 |  |
| SelfCryoET-VolumeShuffle | Ours | PolNet (denoise (AWGN sigma=0.2)) | 36.51 | 0.932 | Table 6 |  |
| FGS-VideoDenoise | BL-SW | OL-combined (Sm=50, avg Lm) (video denoise) | 39.77 | 0.84 | Table II |  |
| FGS-VideoDenoise | BL-RNN | OL-combined (Sm=50, avg Lm) (video denoise) | 39.33 | 0.87 | Table II |  |

### Deblur (123 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| SFAFNet | SFAFNet | GoPro (motion deblur) | 33.52 | 0.964 | Table I |  |
| SFAFNet | SFAFNet-B | GoPro (motion deblur) | 34.25 | 0.971 | Table I |  |
| SFAFNet | SFAFNet | HIDE (motion deblur) | 31.62 | 0.946 | Table I |  |
| SFAFNet | SFAFNet-B | HIDE (motion deblur) | 31.92 | 0.949 | Table I |  |
| SFAFNet | SFAFNet | RealBlur-R (motion deblur) | 40.83 | 0.98 | Table II |  |
| SFAFNet | SFAFNet | RealBlur-J (motion deblur) | 32.95 | 0.947 | Table II |  |
| SFAFNet | SFAFNet | DPDD combined (defocus deblur) | 26.79 | 0.815 | Table III |  |
| UNet-- | NAFNet+UNet-- | GoPro (motion deblur) | 33.06 | 0.962 | Table 5 | 29.98 MB (reported in MB; NAFNet 29.16 M |
| EdgeDeblur-Samsung | optimized NAFNet | GoPro (motion deblur) | 33.76 | 0.942 | Table 3 | 17.110 M (NAFNet 17.112 M) |
| EdgeDeblur-Samsung | optimized NAFNet | DPDD indoor (fine-tuned) (defocus deblur) | 26.87 | 0.818 | Table 5 | 17.110 M (NAFNet 17.112 M) |
| EdgeDeblur-Samsung | optimized NAFNet | DPDD outdoor (fine-tuned) (defocus deblur) | 21.89 | 0.656 | Table 5 | 17.110 M (NAFNet 17.112 M) |
| PECA | NAFNet + PECA | HSD (asymmetric stereo motion blur) | 32.92 | 0.9669 | Table 1 | 34.17 M (NAFNet+PECA; baseline 17.08 M) |
| PECA | XYDeblur + PECA | HSD (asymmetric stereo motion blur) | 32.22 | 0.962 | Table 1 | 34.17 M (NAFNet+PECA; baseline 17.08 M) |
| PECA | Restormer + PECA | HSD (asymmetric stereo motion blur) | 32.47 | 0.9636 | Table 1 | 34.17 M (NAFNet+PECA; baseline 17.08 M) |
| DHNet | DHNet | GoPro (motion deblur) | 33.28 | 0.964 | Table 1 |  |
| DHNet | DHNet-B | GoPro (motion deblur) | 34.75 | 0.973 | Table 1 |  |
| DHNet | DHNet | HIDE (motion deblur) | 31.75 | 0.948 | Table 1 |  |
| DHNet | DHNet-B | HIDE (motion deblur) | 32.37 | 0.953 | Table 1 |  |
| DHNet | DHNet | RealBlur-R (real motion deblur) | 41.3 | 0.984 | Table 2 |  |
| DHNet | DHNet-B | RealBlur-R (real motion deblur) | 41.33 | 0.983 | Table 2 |  |
| DHNet | DHNet | RealBlur-J (real motion deblur) | 33.78 | 0.952 | Table 2 |  |
| DHNet | DHNet-B | RealBlur-J (real motion deblur) | 34.28 | 0.953 | Table 2 |  |
| MaskDCPT | NAFNet + MaskDCPT | GoPro (5D all-in-one) (deblur) | 31.4 | 0.92 | Table I (LPIPS 0.092, FID 7.61) |  |
| MaskDCPT | NAFNet (plain baseline) | GoPro (5D) (deblur) | 26.53 | 0.808 | Table I |  |
| DACG-IR (AGF on NAFNet) | DACG-IR | GoPro (5-task) (deblur) | 29.58 | 0.891 | Table II | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| DACG-IR (AGF on NAFNet) | DACG-IR | GoPro (deblur (single-task)) | 33.06 | 0.959 | Table IV | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| MBMamba | MBMamba-S | GoPro (motion deblur) | 33.89 | 0.968 | Table I |  |
| MBMamba | MBMamba-B | GoPro (motion deblur) | 34.33 | 0.969 | Table I |  |
| MBMamba | MBMamba-L | GoPro (motion deblur) | 34.68 | 0.972 | Table I |  |
| MBMamba | MBMamba-S | HIDE (motion deblur) | 31.72 | 0.947 | Table I |  |
| MBMamba | MBMamba-B | HIDE (motion deblur) | 31.89 | 0.949 | Table I |  |
| MBMamba | MBMamba-L | HIDE (motion deblur) | 32.22 | 0.953 | Table I |  |
| MBMamba | MBMamba-S | RealBlur-R (real motion deblur) | 41.08 | 0.977 | Table II |  |
| MBMamba | MBMamba-B | RealBlur-R (real motion deblur) | 41.12 | 0.98 | Table II |  |
| MBMamba | MBMamba-L | RealBlur-R (real motion deblur) | 41.21 | 0.981 | Table II |  |
| MBMamba | MBMamba-S | RealBlur-J (real motion deblur) | 32.88 | 0.946 | Table II |  |
| MBMamba | MBMamba-B | RealBlur-J (real motion deblur) | 33.23 | 0.951 | Table II |  |
| MBMamba | MBMamba-L | RealBlur-J (real motion deblur) | 33.41 | 0.953 | Table II |  |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | PolDeblur (Zhou 2025a) (polarization motion deblur (PSNR_I/SSIM_I)) | 34.029 | 0.933 | Table 2a | 43.427 M |
| CPL (CPLIR) | PromptIR+CPL | GoPro (deblur) | 28.72 | 0.874 | Table II | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: blur) | 32.24 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | NAFNet+CPL | GoPro (deblur) | 28.78 | 0.829 | Table X | PromptIR-based CPL model: not stated (Pr |
| FrENet | FrENet | Deblur-RAW (RAW motion deblur) | 44.73 | 0.993 | Table 1 | 19.76 M (FrENet); 48.38 M (FrENet+) |
| FrENet | FrENet+ | Deblur-RAW (RAW motion deblur) | 45.63 | 0.994 | Table 1 | 19.76 M (FrENet); 48.38 M (FrENet+) |
| FrENet | FrENet+ | GoPro (sRGB motion deblur) | 34.11 | 0.969 | Table 2 | 19.76 M (FrENet); 48.38 M (FrENet+) |
| FrENet | FrENet+ | HIDE (sRGB motion deblur) | 31.92 | 0.949 | Table 2 | 19.76 M (FrENet); 48.38 M (FrENet+) |
| FrENet | FrENet+ | RealBlur-R (sRGB motion deblur) | 40.74 | 0.975 | Table 2 | 19.76 M (FrENet); 48.38 M (FrENet+) |
| FrENet | FrENet+ | RealBlur-J (sRGB motion deblur) | 33.87 | 0.939 | Table 2 | 19.76 M (FrENet); 48.38 M (FrENet+) |
| ORNet / Enhanced GT (Beyond the Ground Truth) | FFTformer+ORNet | GoPro (GoPro deblur (ID)) |  |  | Table 1 reports only no-reference perceptual metrics (MUSIQ 64.57, MANIQA 0.5949, TOPIQ 0.4924, LIQE 2.4664), no PSNR/SSIM | 4.5 M (ORNet) |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (Gaussian deblur (radius 9/15/21)) | 33.18 | 0.902 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (Gaussian deblur (radius 9/15/21)) | 29.78 | 0.857 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| BluRef | NAFNet-BluRef (Prog.) | GoPro (delta=1 frame) (motion deblur) | 31.94 | 0.96 | Table 1 |  |
| BluRef | NAFNet-BluRef (Prog.) | GoPro (delta=10) (motion deblur) | 31.87 | 0.955 | Table 1 |  |
| BluRef | NAFNet-BluRef (Prog.) | GoPro (delta=20) (motion deblur) | 31.52 | 0.947 | Table 1 |  |
| BluRef | NAFNet-BluRef (Prog.) | RB2V (delta=1) (motion deblur) | 27.87 | 0.821 | Table 1 |  |
| BluRef | NAFNet-BluRef (Prog.) | RB2V (delta=10) (motion deblur) | 27.72 | 0.82 | Table 1 |  |
| BluRef | NAFNet-BluRef (Prog.) | RB2V (delta=20) (motion deblur) | 27.24 | 0.812 | Table 1 |  |
| BluRef | NAFNet-BluRef (Seq.) | GoPro (delta=1) (motion deblur) | 29.82 | 0.947 | Table 1 |  |
| BluRef | NAFNet-BluRef (Avg.) | GoPro (delta=1) (motion deblur) | 29.32 | 0.933 | Table 1 |  |
| BluRef | NAFNet (supervised, reference) | GoPro (supervised upper bound) (motion deblur) | 33.32 | 0.962 | Table 1 |  |
| BluRef | NAFNet (supervised, reference) | RB2V (supervised upper bound) (motion deblur) | 28.54 | 0.824 | Table 1 |  |
| UniCoRN | UniCoRN | LOL+Blur (low-light+blur) | 28.47 | 0.777 | Table 2 |  |
| UniCoRN | UniCoRN | GoPro (motion deblur) | 28.9 |  | Table 4 (LPIPS 0.155) |  |
| NAFNet+PDE | NAFNet+PDE | GoPro (motion deblur) | 34.01 | 0.969 | Table II |  |
| NAFNet+PDE | NAFNet+PDE | RealBlur-R (motion deblur) | 40.1 | 0.974 | Table II |  |
| NAFNet+PDE | NAFNet+PDE | RealBlur-J (motion deblur) | 32.98 | 0.932 | Table II |  |
| RouteWinFormer | RWF-T | DPDD combined (defocus deblur) | 26.49 | 0.825 | Table 1 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-B | DPDD combined (defocus deblur) | 26.64 | 0.832 | Table 1 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-B | DPDD indoor (defocus deblur) | 29.54 | 0.892 | Table 1 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| RouteWinFormer | RWF-B | DPDD outdoor (defocus deblur) | 23.89 | 0.775 | Table 1 | 11.15 M (T) / 23.23 M (S) / 43.06 M (B) |
| DeMoE | DeMoE k=1 | DPDD (defocus deblur) | 28.96 | 0.884 | Table 3 (values also in Table 1 row; mapping by Table 3) | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 | RealBlur-J (motion deblur) | 34.52 | 0.925 | Table 3 (mapping by Table 3) | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 | ReLoBlur (local motion deblur) | 25.56 | 0.797 | Table 3 | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 | LOLBlur (low-light blur) | 26.84 | 0.878 | Table 3 | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 | GoPro (motion deblur) | 30.06 | 0.9 | Table 1 | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 | AIO-Blur average (all-in-one deblur) | 29.19 | 0.877 | Table 1 | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 (auto router) | RSBlur (OOD motion) | 19.23 | 0.64 | Table 2 | 20.15 M (DeMoE k=1, all experts stored); |
| DeMoE | DeMoE k=1 (manual expert) | RSBlur (OOD motion) | 27.53 | 0.763 | Table 2 | 20.15 M (DeMoE k=1, all experts stored); |
| FSM-Net | FSM-Net | NTIRE 2026 challenge public test (2nd place, TTA x4) (real motion deblur) | 33.144 | 0.8516 | Table 1 | 4.94 M (baseline 4.35 M) |
| FSM-Net | FSM-Net | RSBlur (real motion deblur) | 33.16 | 0.8533 | Table 2 | 4.94 M (baseline 4.35 M) |
| FSM-Net | FSM-Net | RealBlur-R (motion deblur) | 36.95 | 0.9585 | Table 2 | 4.94 M (baseline 4.35 M) |
| FSM-Net | FSM-Net | RealBlur-J (motion deblur) | 29.45 | 0.884 | Table 2 | 4.94 M (baseline 4.35 M) |
| FSM-Net | FSM-Net | GoPro (motion deblur) | 30.6 | 0.9068 | Table 2 | 4.94 M (baseline 4.35 M) |
| DeblurFlow | DeblurFlow (1-step) | GoPro (motion deblur) | 33.05 | 0.9634 | Table 1 | 768.5 M |
| DeblurFlow | DeblurFlow (1-step) | HIDE (motion deblur) | 30.9 |  | Table 2 | 768.5 M |
| DeblurFlow | DeblurFlow (1-step) | RealBlur-J (motion deblur) | 30.6 |  | Table 2 | 768.5 M |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | all-in-one R+S+H+B+N (3-/5-task mixed setting) (deblur) | 31.41 | 0.946 | Table I |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | GoPro (deblur (task-aligned)) | 34.47 | 0.97 | Table V |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | HIDE (deblur (task-aligned)) | 32.92 | 0.957 | Table V |  |
| GLOWDeblur | GLOWDeblur | GoPro (motion deblur) | 25.21 | 0.787 | Table 3 (perceptual-metric oriented; MANIQA 0.538, NRQM 5.252) | 1.6 B (diffusion model, vs SDXL 2.6 B, F |
| GLOWDeblur | GLOWDeblur | HIDE (motion deblur) | 24.12 | 0.763 | Table 3 | 1.6 B (diffusion model, vs SDXL 2.6 B, F |
| GLOWDeblur | GLOWDeblur | RWBI / RWBlur400 (real blur) |  |  | Table 4 (no-reference metrics only, e.g. RWBI MANIQA 0.635, RWBlur400 MANIQA 0.604) | 1.6 B (diffusion model, vs SDXL 2.6 B, F |
| DeepRFTv2 | DeepRFTv2-B | GoPro (motion deblur) | 34.52 | 0.971 | Table 1 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | HIDE (motion deblur) | 32.22 | 0.953 | Table 1 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | RealBlur-R (aligned eval, as in Table 2 top block) (motion deblur) | 41.39 | 0.977 | Table 2 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | RealBlur-J (aligned eval) (motion deblur) | 34.46 | 0.945 | Table 2 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | RealBlur Average (motion deblur) | 37.93 | 0.961 | Table 2 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | RealBlur-R (unaligned/gray-row eval) (motion deblur) | 38.26 | 0.971 | Table 2 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | RealBlur-J (unaligned/gray-row eval) (motion deblur) | 31.1 | 0.933 | Table 2 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | RealBlur Average (unaligned/gray-row eval) (motion deblur) | 34.68 | 0.952 | Table 2 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-B | REDS-val-300 (motion deblur + JPEG) | 29.42 | 0.872 | Table 3 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-S | DPDD combined (defocus deblur) | 26.54 | 0.827 | Table 4 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-S | DPDD indoor (defocus deblur) | 29.5 | 0.89 | Table 4 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| DeepRFTv2 | DeepRFTv2-S | DPDD outdoor (defocus deblur) | 23.73 | 0.766 | Table 4 | DeepRFTv2-B 30.1 M (REDS Table 3 row); G |
| AIBNet | AIBNet-S | GoPro (motion deblur) | 34.47 | 0.971 | Table 1 |  |
| AIBNet | AIBNet-B | GoPro (motion deblur) | 34.69 | 0.972 | Table 1 |  |
| AIBNet | AIBNet-L | GoPro (motion deblur) | 34.95 | 0.974 | Table 7 |  |
| AIBNet | AIBNet-S | HIDE (motion deblur) | 32.19 | 0.949 | Table 1 |  |
| AIBNet | AIBNet-B | HIDE (motion deblur) | 32.35 | 0.952 | Table 1 |  |
| AIBNet | AIBNet-S | RealBlur-R (motion deblur) | 41.12 | 0.98 | Table 2 |  |
| AIBNet | AIBNet-B | RealBlur-R (motion deblur) | 41.23 | 0.98 | Table 2 |  |
| AIBNet | AIBNet-L | RealBlur-R (motion deblur) | 41.44 | 0.981 | Table 2 |  |
| AIBNet | AIBNet-S | RealBlur-J (motion deblur) | 33.88 | 0.956 | Table 2 |  |
| AIBNet | AIBNet-B | RealBlur-J (motion deblur) | 33.97 | 0.955 | Table 2 |  |
| AIBNet | AIBNet-L | RealBlur-J (motion deblur) | 34.09 | 0.958 | Table 2 |  |
| LoRA-IR | LoRA-IR | GoPro/HIDE/RealBlur (Setting IV) (deblur) | 32.05 | 0.927 | Table 4 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Low-light&Blur [91] (low-light&blur mixed (unseen)) | 20.59 | 0.719 | Table 9 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Blur&JPEG [45] (blur&JPEG mixed (unseen)) | 25.05 | 0.716 | Table 9 | DG-Router 1.48M trainable (Table 7); tot |
| DarkIR | DarkIR-m | LOLBlur (low-light+blur) | 27.0 | 0.883 | Table 1 | DarkIR-s 0.872M / DarkIR-m 3.31M / DarkI |
| DarkIR | DarkIR-l | LOLBlur (low-light+blur) | 27.3 | 0.898 | Table 1 | DarkIR-s 0.872M / DarkIR-m 3.31M / DarkI |
| UPADNet | UPADNet | GoPro (motion deblur) | 34.63 | 0.975 | Table 1 | 27.0M |
| UPADNet | UPADNet | RealBlur-R (motion deblur) | 41.29 | 0.979 | Table 1 | 27.0M |
| UPADNet | UPADNet | RealBlur-J (motion deblur) | 34.35 | 0.946 | Table 1 | 27.0M |

### Low-light (15 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| MaskDCPT | NAFNet + MaskDCPT | LOL (5D all-in-one) (low-light) | 26.31 | 0.888 | Table I (LPIPS 0.071, FID 25.88) |  |
| MaskDCPT | NAFNet (plain baseline) | LOL (5D) (low-light) | 20.49 | 0.809 | Table I |  |
| DACG-IR (AGF on NAFNet) | DACG-IR | LOL (5-task) (low-light) | 23.35 | 0.864 | Table II | DACG-IR 30.86 M; NAFNet 17.112 M, NAFNet |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | LLIE (Zhou 2023) (polarization low-light enhancement) | 40.512 | 0.982 | Table 2b | 43.427 M |
| CPL (CPLIR) | PromptIR+CPL | LOL (low-light) | 23.65 | 0.855 | Table II | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: low-light) | 40.55 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | NAFNet+CPL | LOL (low-light) | 22.27 | 0.827 | Table X | PromptIR-based CPL model: not stated (Pr |
| UniCoRN | UniCoRN | LOL (low-light) | 28.3 |  | Table 4 (LPIPS 0.159) |  |
| LoRA-IR | LoRA-IR | LOL/DCIE/MEF/NPE (Setting IV) (low-light enhancement) | 26.42 | 0.926 | Table 4 | DG-Router 1.48M trainable (Table 7); tot |
| DarkIR | DarkIR-mt (multi-task) | LOLv2-Real (low-light) | 23.87 | 0.88 | Table 3 | DarkIR-s 0.872M / DarkIR-m 3.31M / DarkI |
| DarkIR | DarkIR-mt | LOLv2-Synthetic (low-light) | 25.54 | 0.934 | Table 3 | DarkIR-s 0.872M / DarkIR-m 3.31M / DarkI |
| DarkIR | DarkIR-mt | LSRW (low-light) | 18.93 | 0.583 | Table 4 | DarkIR-s 0.872M / DarkIR-m 3.31M / DarkI |
| FLOL | FLOL+ | LOLv2-Real (low-light) | 22.93 | 0.832 | Table VI | FLOL 0.094M; FLOL+ 0.06M |
| FLOL | FLOL+ | LSRW (low-light) | 19.52 | 0.567 | Table VI | FLOL 0.094M; FLOL+ 0.06M |
| FLOL | FLOL | LOLv2-Real (low-light) | 21.75 |  | Table VI | FLOL 0.094M; FLOL+ 0.06M |

### All-in-one average (28 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| DocShaDiffusion | DocShaDiffusion | average over all datasets (document shadow) | 32.0 | 0.97 | Table IV |  |
| MaskDCPT | NAFNet + MaskDCPT vs NAFNet | 5D all-in-one (average of 5 tasks) | 32.09 |  | Fig. 1 (NAFNet baseline 27.76) |  |
| JD3Net | JD3Net | HybridEVS Avg (quad-Bayer demosaicing) | 37.64 | 0.988 | Table 5 |  |
| JD3Net | JD3Net-S | HybridEVS Avg (quad-Bayer demosaicing) | 36.734 | 0.986 | Table 5 |  |
| BiDeMem | BiRank Memory | unseen/mixed corruptions (avg of ten unseen/mixed tests) | 24.9556 | 0.8056 | Table 3 | 17.11M NAFNet; 18.02M BiRank Memory |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | AIO3 average (average of three tasks) | 37.518 | 0.949 | Table 2d | 43.427 M |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | PolarCDD (average composite) | 37.376 | 0.953 | Table 3 average block (PSNR_I/SSIM_I) | 43.427 M |
| CPL (CPLIR) | PromptIR+CPL | avg (3-task average) | 32.78 | 0.917 | Table I | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | avg (5-task average) | 30.55 | 0.915 | Table II | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task average) | 33.3 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | avg (weather average) | 33.74 | 0.9437 | Table IV | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | PromptIR+CPL | WeatherBench (real avg) | 30.35 | 0.856 | Table V | PromptIR-based CPL model: not stated (Pr |
| CPL (CPLIR) | NAFNet+CPL | avg (5-task average) | 29.57 | 0.893 | Table X | PromptIR-based CPL model: not stated (Pr |
| GFRRN | GFRRN | Average494 (single image reflection removal) | 27.33 | 0.929 | Table 1 |  |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (average of all degradations) | 33.23 | 0.915 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (average of all degradations) | 29.06 | 0.862 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| UniCoRN | UniCoRN | METARESTORE zero-shot (all-in-one (METARESTORE)) | 27.93 | 0.436 | Table 1 |  |
| UniCoRN | UniCoRN | METARESTORE fine-tuned (all-in-one (METARESTORE)) | 28.54 | 0.517 | Table 1 |  |
| IMDNet | IMDNet | MDIR avg (average of 7) | 33.04 | 0.941 | Table 1 | 24 M |
| MetaScope | MetaScope | Average of 5 (metalens) | 33.3714 | 0.9724 | Table 1 |  |
| MLMIR (Multi-tau Liquid-Mamba) | MLMIR | all-in-one R+S+H+B+N (3-/5-task mixed setting) (average of 5 tasks) | 34.23 | 0.957 | Table I |  |
| RwF | RwF-NAFNet | own benchmark (5-domain, mean over incremental stages (A-bar)) | 24.8 | 0.7722 | Table 1 | NAFNet backbone 30.45M + 1.29M per-domai |
| InterIR | InterIR | MDIR set (average of 7 settings) | 32.51 | 0.927 | Table 1 | 27 M |
| LoRA-IR | LoRA-IR | Table 2 average (3-task average) | 32.42 | 0.914 | Table 2 | DG-Router 1.48M trainable (Table 7); tot |
| LoRA-IR | LoRA-IR | Setting V (DA-CLIP benchmark) (10-task all-in-one) | 28.64 | 0.878 | Table 8 | DG-Router 1.48M trainable (Table 7); tot |
| UniRestore | UniRestore | Table 1 last column (label not parsed; likely average) (multi-degradation) | 26.0 | 0.8668 | Table 1 | 21.03M tuned parameters |
| DExNet | DExNetL | Real20+SIR2 avg (474) (reflection removal (transmission)) | 25.96 | 0.912 | Table 2 | DExNetS 4.52M / DExNetL 9.66M |
| DExNet | DExNetS | Real20+SIR2 avg (474) (reflection removal (transmission)) | 25.66 | 0.907 | Table 2 | DExNetS 4.52M / DExNetL 9.66M |

### Super-resolution (20 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| DRIFT | DRIFT-MFP | own held-out test set, 150 12MP images (multi-frame 4x SR) | 36.22 | 0.94 | Table 2 (LPIPS 0.10, FID 20.84) |  |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: SR) | 26.22 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| MS-Demosaic (dual camera) | NAFNet+Ours | RGB-MS dual-camera dataset (proposed) (multispectral demosaicing (1x, 4x4 MS + 2x2 RGB)) | 41.92 | 0.981 | Table 2 | 130.03 (NAFNet+Ours, units printed as 'M |
| MS-Demosaic (dual camera) | MCAN+Ours | RGB-MS dual-camera dataset (proposed) (multispectral demosaicing (1x, 4x4 MS + 2x2 RGB)) | 41.85 | 0.981 | Table 2 | 130.03 (NAFNet+Ours, units printed as 'M |
| MS-Demosaic (dual camera) | Restormer+Ours | RGB-MS dual-camera dataset (proposed) (multispectral demosaicing (1x, 4x4 MS + 2x2 RGB)) | 41.48 | 0.981 | Table 2 | 130.03 (NAFNet+Ours, units printed as 'M |
| MS-Demosaic (dual camera) | NAFSR+Ours | RGB-MS dual-camera dataset (proposed) (4x MS demosaicing/SR) | 37.67 | 0.964 | Table 3 | 130.03 (NAFNet+Ours, units printed as 'M |
| NAFRecon / LSGNet (MRI token-mixing study) | NAFNet (minimal baseline) | IXI (MRI 4x SR) | 32.1 | 0.9415 | Table 3 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | LSGNet | IXI (MRI 4x SR) | 32.26 | 0.9422 | Table 3 |  |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (SR (x2/4/8)) | 32.65 | 0.891 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (SR (x2/4/8)) | 28.53 | 0.835 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| Dual-Input Frequency-Aware TISR | ProposedNet | PBVS-2020 FLIR (thermal SR x4) | 36.09 | 0.9534 | Table 1 | 372 K |
| Dual-Input Frequency-Aware TISR | ProposedNet | PBVS-2020 Axis (thermal SR x2) | 38.45 | 0.9785 | Table 1 | 372 K |
| Dual-Input Frequency-Aware TISR | Proposed Net | OSU (thermal SR x2) | 34.18 | 0.8482 | Table 2 (FLIR SSIM printed '9007' in paper, null here) | 372 K |
| Dual-Input Frequency-Aware TISR | Proposed Net | FLIR (thermal SR x2) | 36.14 |  | Table 2 (FLIR SSIM printed '9007' in paper, null here) | 372 K |
| Dual-Input Frequency-Aware TISR | Proposed Net | CVC09 (thermal SR x2) | 42.96 | 0.9794 | Table 2 (FLIR SSIM printed '9007' in paper, null here) | 372 K |
| Dual-Input Frequency-Aware TISR | Proposed Net | OSU (thermal SR x4) | 32.16 | 0.7831 | Table 3 | 372 K |
| Dual-Input Frequency-Aware TISR | Proposed Net | FLIR (thermal SR x4) | 33.636 | 0.8318 | Table 3 | 372 K |
| Dual-Input Frequency-Aware TISR | Proposed Net | CVC09 (thermal SR x4) | 38.72 | 0.9378 | Table 3 | 372 K |
| Dual-Input Frequency-Aware TISR | ProposedNet | Thermal6 (thermal SR x2) | 40.328 |  | Table 4 | 372 K |
| Dual-Input Frequency-Aware TISR | ProposedNet | Thermal6 (thermal SR x4) | 38.2453 |  | Table 4 | 372 K |

### Demosaic (7 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| JD3Net | JD3Net | HybridEVS McMaster (quad-Bayer demosaicing) | 37.4 | 0.987 | Table 5 |  |
| JD3Net | JD3Net | HybridEVS BSD100 (quad-Bayer demosaicing) | 37.85 | 0.989 | Table 5 |  |
| JD3Net | JD3Net | HybridEVS Urban100 (quad-Bayer demosaicing) | 37.18 | 0.987 | Table 5 |  |
| JD3Net | JD3Net | HybridEVS WED (quad-Bayer demosaicing) | 36.18 | 0.987 | Table 5 |  |
| JD3Net | JD3Net | McMaster (Bayer demosaicing) | 40.07 |  | Table 6 |  |
| JD3Net | JD3Net-S | McMaster (Bayer demosaicing) | 39.44 |  | Table 6 |  |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | Demosaicking (Zhou 2025b) (polarization demosaicking) | 47.088 | 0.99 | Table 2c | 43.427 M |

### Shadow / ambient light (21 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| DocShaDiffusion | DocShaDiffusion | Adobe (document shadow) | 32.54 | 0.96 | Table I |  |
| DocShaDiffusion | DocShaDiffusion | FSDSRD (document shadow) | 27.28 | 0.97 | Table I |  |
| DocShaDiffusion | DocShaDiffusion | SDCSRD (own synthetic) (document shadow) | 41.66 | 0.99 | Table II |  |
| DocShaDiffusion | DocShaDiffusion | RDD (document shadow) | 26.51 | 0.95 | Table II |  |
| LightWorker (ALN diffusion shadow generation) | Ours (LightWorker) | NTIRE25 ALN test (ambient lighting / shadows) | 26.5 | 0.874 | Table 2 (LPIPS 0.085) | 26 M |
| LightWorker (ALN diffusion shadow generation) | Ours | WSRD+ (ambient lighting / shadows) | 25.012 | 0.818 | Table 4 (LPIPS 0.098) | 26 M |
| OmniLight | OmniLight | Ambient6K (ambient light normalization) | 23.48 | 0.848 | Table 1 (LPIPS 0.105) |  |
| OmniLight | OmniLight | CL3AN (ambient light normalization) | 20.858 | 0.769 | Table 1 (LPIPS 0.186) |  |
| OmniLight | OmniLight | WSRD+ (shadow removal) | 26.9 | 0.848 | Table 2 |  |
| ALN-R (NTIRE 2025 ALN winner) | ALN-R | ALN25-Test (NTIRE 2025 ALN) (ambient lighting / shadow) | 26.31 | 0.878 | Table 1 (LPIPS 0.075; winner of the track) |  |
| ALN-R (NTIRE 2025 ALN winner) | ALN-R | Ambient6K (ambient lighting / shadow) | 25.98 | 0.831 | Table 3 (LPIPS 0.095) |  |
| ALN-R (NTIRE 2025 ALN winner) | ALN-R w/o refinement | ALN25-Test (without NAFNet refinement stage) (ambient lighting / shadow) | 26.02 | 0.873 | Table 2 (refinement adds +0.29 dB; this is stage-2 NAFNet vs stage-1 only, not plain NAFNet) |  |
| CANDLE | CANDLE | CL3AN (ambient lighting normalization) | 21.066 | 0.7788 | Table 1 (LPIPS 0.2325) |  |
| CANDLE | ACVLAB (CANDLE+extras) | NTIRE 2026 ALN color track (challenge system, +NAFNet joint training) (ALN color lighting) | 21.432 | 0.7431 | Table 5/7 |  |
| CANDLE | ACVLAB (CANDLE+DenseSR) | NTIRE 2026 ALN white track (ensemble with DenseSR) (ALN white lighting) | 24.875 | 0.8639 | Table 6/8 |  |
| CANDLE | NAFNet (baseline, reference) | CL3AN (ambient lighting normalization) | 18.547 | 0.6121 | Table 1 |  |
| EvenFormer | EvenFormer (LUMOS) | ntire25-shadow-test (shadow removal) | 25.37736 | 0.837628 | Table 1 (LPIPS 0.094996; rank 2/17) | 23 M (EvenFormer in challenge tables) |
| EvenFormer | EvenFormer | ntire25-shadow-test (shadow removal) | 25.377 | 0.838 | Table 3 | 23 M (EvenFormer in challenge tables) |
| EvenFormer | EvenFormer (GLEAMY) | ntire25-ALN-test (ambient lighting normalization) | 26.35949 | 0.872938 | Table 2 (rank 3/10) | 23 M (EvenFormer in challenge tables) |
| EvenFormer | EvenFormer | ntire25-ALN-test (ambient lighting normalization) | 26.359 | 0.873 | Table 3 | 23 M (EvenFormer in challenge tables) |
| EvenFormer | EvenFormer | Ambient6K (ambient lighting normalization) | 26.043 | 0.826 | Table 5 | 23 M (EvenFormer in challenge tables) |

### Reflection (7 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| GFRRN | GFRRN | Real20 (single image reflection removal) | 25.84 | 0.847 | Table 1 |  |
| GFRRN | GFRRN | Object200 (single image reflection removal) | 27.73 | 0.936 | Table 1 |  |
| GFRRN | GFRRN | Postcard199 (single image reflection removal) | 26.8 | 0.937 | Table 1 |  |
| GFRRN | GFRRN | Wild55 (single image reflection removal) | 28.29 | 0.926 | Table 1 |  |
| GFRRN | GFRRN | Nature20 (single image reflection removal) | 27.39 | 0.861 | Table 1 |  |
| GFRRN | GFRRN | GF40 (new, 40 pairs) (single image reflection removal) | 25.95 | 0.876 | Table 6 |  |
| DExNet | DExNetL | Real20 (reflection removal (transmission)) | 23.5 | 0.817 | Table 2 | DExNetS 4.52M / DExNetL 9.66M |

### Moire (3 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| MZNet | MZNet | UHDM (moire) | 23.632 | 0.8096 | Table 1 (LPIPS 0.2237) | 14.82 M (UHDM config) |
| MZNet | MZNet | FHDMi (moire) | 26.12 | 0.8624 | Table 1 (LPIPS 0.1042) | 14.82 M (UHDM config) |
| MZNet | MZNet | TIP2018 (moire) | 30.18 | 0.921 | Table 1 | 14.82 M (UHDM config) |

### Underwater (6 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| PSD | NAFNet student + PSD | UIEB (underwater enhancement) | 22.47 | 0.9027 | Table II | NAFNet student 0.64 M (teacher 67.89 M) |
| PSD | NAFNet student + PSD | LSUI (underwater enhancement) | 27.28 | 0.8889 | Table II | NAFNet student 0.64 M (teacher 67.89 M) |
| PSD | NAFNet student + PSD | EUVP (merged) (underwater enhancement) | 23.91 | 0.8661 | Table II | NAFNet student 0.64 M (teacher 67.89 M) |
| PSD | NAFNet teacher | UIEB (underwater enhancement) | 22.2 | 0.8969 | Table II (reference) | NAFNet student 0.64 M (teacher 67.89 M) |
| PSD | NAFNet teacher | LSUI (underwater enhancement) | 26.84 | 0.8971 | Table II (reference) | NAFNet student 0.64 M (teacher 67.89 M) |
| PSD | NAFNet teacher | EUVP (merged) (underwater enhancement) | 24.22 | 0.8752 | Table II (reference) | NAFNet student 0.64 M (teacher 67.89 M) |

### Other (38 rows)

| paper | model | dataset | PSNR | SSIM | source | params |
|---|---|---|---|---|---|---|
| DRIFT | DRIFT-TM | own held-out 100 images (tone-mapping to reference) | 40.59 | 0.99 | Table 5 |  |
| NGPS | NGPS (NAFNet-32) | LIDC-IDRI (ultra-low-dose CT (simulated)) | 31.03 | 0.8102 | Table 2 |  |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | PolarCDD (one composite degradation) | 31.759 | 0.922 | Table 3a | 43.427 M |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | PolarCDD (dual composite degradations) | 29.904 | 0.901 | Table 3b | 43.427 M |
| Polarization AIO (IPRB dual-branch, unnamed) | Ours (dual-branch IPRB + MoE) | PolarCDD (triple composite degradations) | 33.464 | 0.929 | Table 3c | 43.427 M |
| CPL (CPLIR) | PromptIR+CPL | DF2K-synth (seven-task: JPEG) | 33.61 |  | Table III | PromptIR-based CPL model: not stated (Pr |
| NAFRecon / LSGNet (MRI token-mixing study) | NAFRecon (minimal baseline) | fastMRI knee (MRI accel 4x (single-coil)) | 32.74 | 0.7375 | Table 1 (slice-wise SSIM) |  |
| NAFRecon / LSGNet (MRI token-mixing study) | NAFRecon (minimal baseline) | fastMRI knee (MRI accel 8x (single-coil)) | 31.21 | 0.6763 | Table 1 (slice-wise SSIM) |  |
| NAFRecon / LSGNet (MRI token-mixing study) | LSGRecon | fastMRI knee (MRI accel 4x (single-coil)) | 32.51 | 0.7312 | Table 1 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | LSGRecon | fastMRI knee (MRI accel 8x (single-coil)) | 31.1 | 0.6742 | Table 1 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | NAFRecon | fastMRI knee (MRI accel 8x (multi-coil)) | 37.13 | 0.8911 | Table 2 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | NAFRecon | Stanford2D (MRI accel 8x (multi-coil)) | 37.1 | 0.9261 | Table 2 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | LSGRecon | fastMRI knee (MRI accel 8x (multi-coil)) | 36.71 | 0.8832 | Table 2 |  |
| NAFRecon / LSGNet (MRI token-mixing study) | LSGRecon | Stanford2D (MRI accel 8x (multi-coil)) | 36.64 | 0.9197 | Table 2 |  |
| TDP-CR | TDP-CR (Full) | LuojiaSET-OSFCR (cloud removal (optical + SAR)) | 33.1 | 0.925 | Table I | 5.95 M (Full), 5.92 M (CR-only) |
| TDP-CR | TDP-CR (CR-only) | LuojiaSET-OSFCR (cloud removal (optical + SAR)) | 32.41 | 0.922 | Table I | 5.95 M (Full), 5.92 M (CR-only) |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (inpainting (mask rate 0.7/0.8/0.9)) | 34.16 | 0.93 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (inpainting (mask rate 0.7/0.8/0.9)) | 29.05 | 0.872 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ICVL (hyperspectral) (band completion (rate 0.1/0.2/0.3)) | 31.97 | 0.924 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| HSI-VAR | HSI-VAR | ARAD (hyperspectral) (band completion (rate 0.1/0.2/0.3)) | 27.7 | 0.861 | Table 2 | 483.00 M (full model; 466.82 M bare) |
| MetaScope | MetaScope | Meta-CVC-Clinic (metalens (chromatic/intensity)) | 34.8483 | 0.9854 | Table 1 |  |
| MetaScope | MetaScope | Meta-CVC-Colon (metalens) | 35.6603 | 0.9856 | Table 1 |  |
| MetaScope | MetaScope | Meta-Kvasir-Seg (metalens) | 32.4454 | 0.9818 | Table 1 |  |
| MetaScope | MetaScope | Meta-EndoVis-17 (metalens) | 32.0365 | 0.9619 | Table 1 |  |
| MetaScope | MetaScope | Meta-EndoVis-18 (metalens) | 31.8664 | 0.9474 | Table 1 |  |
| DeMoE | DeMoE k=1 | RealDOF (OOD defocus) | 24.59 | 0.758 | Table 2 | 20.15 M (DeMoE k=1, all experts stored); |
| UCMNet | UCMNet | POLED test (UDC) | 33.81 | 0.9625 | Table 1 | 3.2 M |
| UCMNet | UCMNet | TOLED test (UDC) | 38.37 | 0.9802 | Table 1 | 3.2 M |
| UCMNet | UCMNet | POLED validation (UDC) | 34.74 | 0.964 | Table 2 | 3.2 M |
| UCMNet | UCMNet | TOLED validation (UDC) | 39.17 | 0.9816 | Table 2 | 3.2 M |
| UCMNet | UCMNet | SYNTH (UDC) | 46.71 | 0.9942 | Table 3 | 3.2 M |
| MambaTM | MambaTM | ATSyn-dynamic (turbulence (weak)) | 30.8736 | 0.8991 | Table 2 |  |
| MambaTM | MambaTM | ATSyn-dynamic (turbulence (medium)) | 30.0816 | 0.8903 | Table 2 |  |
| MambaTM | MambaTM | ATSyn-dynamic (turbulence (strong)) | 28.6142 | 0.8601 | Table 2 |  |
| MambaTM | MambaTM | ATSyn-dynamic (turbulence (overall)) | 29.9151 | 0.8843 | Table 2 |  |
| MambaTM | MambaTM | TMT dynamic dataset (turbulence) | 28.9049 | 0.8561 | Table 3 (55.4 FPS on A100, 512x512) |  |
| MambaTM | MambaTM | ATSyn-static (turbulence (static)) | 27.0082 | 0.8044 | Table 4 |  |
| UniRestore | UniRestore | Table 1 first column (seen set) (multi-degradation (seen PIR set)) | 24.32 | 0.8434 | Table 1 / Table 4 | 21.03M tuned parameters |


## (d) Blocks and ideas added on top of NAFNet, ranked by usefulness for S48

Ranking criteria, in order:
1. Is there evidence **on a NAFNet baseline** for derain or dehaze?
2. Is the block **NPU-legal**? That means no softmax attention, FFT, deformable conv, dynamic kernels, gather/top-k, Mamba scans or diffusion loops.
3. What does it cost?

"Training-only" means the deployed graph is unchanged NAFNet, so the idea is free on the NPU.

| rank | idea (paper) | type | what it is (ops) | evidence on NAFNet (source) | cost | NPU-legal? | weights |
|---|---|---|---|---|---|---|---|
| 1 | **AGF adaptive gated skip fusion** (DACG-IR, arXiv 2605.01236) | block (skip connections) | decoder-guided spatial + channel gates on each encoder skip: GAP, 1x1, GroupNorm, ReLU, dw3x3, sigmoid, multiply | 3-task AiO (SOTS / Rain100L / CBSD68): NAFNet 29.67 to NAFNet+AGF 30.85 avg; **dehaze 24.11 to 29.04**, derain 33.64 to 33.71, denoise +0.26/+0.26/+0.31 (Table VII) | +0.57 M params, +1.08 GFLOPs at 224 | **yes** (GroupNorm and sigmoid are fine; check that GN maps to the NPU) | no |
| 2 | **Contrastive Prompt Regularisation (CPR)** (CPL, TPAMI, 2504.09973) | training loss (+ prompt module) | negative prompts from other degradation types penalise restoring with the wrong prompt; Sparse Prompt Module = top-1 prompt routing | 5-task AiO: NAFNet avg 27.76 to 29.57; **dehaze 25.23 to 28.18, derain 35.56 to 37.47** (Table X) | CPR free at inference; SPM small | CPR yes; SPM's top-k routing should be replaced by a fixed degradation embedding / FiLM | yes (PromptIR-CPL WeatherBench only) |
| 3 | **MaskDCPT pre-training** (2510.13282) | training recipe | masked-degradation-classification pre-training on UIR-2.5M, then fine-tune | 5D AiO: plain NAFNet to NAFNet+MaskDCPT, **dehaze 25.23 to 31.40, derain 35.56 to 39.92**, denoise 31.02 to 31.41 (Table I) | none at inference | **yes** (plain NAFNet) | **yes**: HF, about 544 MB NAFNet 5D/12D/mixed checkpoints, a possible stronger teacher |
| 4 | **PSD wavelet-band output distillation** (2609.34795) | KD recipe | Haar-DWT band losses between teacher and student outputs, weighted by a transmission prior and a reliability mask | 0.64 M plain-NAFNet student: LSUI 25.31 to 27.28 (beats its 67.9 M teacher's 26.84), UIEB +0.35, EUVP +0.06 (Tables II/III) | none at inference | **yes** | unknown |
| 5 | **Rehazy training** (MS-DehazeNet, 2506.12824) | training recipe (unpaired dehaze) | re-haze the dehazed output with a perturbed beta (ASM) for self-consistency | plain NAFNet dehazer: 26.47 to 29.28 on SOTS-Indoor (Table 3; unpaired setting) | none at inference | **yes** | unknown |
| 6 | **Unpaired derain recipes**: CSUD (CVPR 2025, 2503.18703) and RGSUD (2605.00719) | training recipe (unpaired derain) | GAN pseudo-pairs + channel-consistency loss (CSUD); IQA-reward recycling + self-reinforcement (RGSUD) | RGSUD on NAFNet: Rain200L 32.93 to 33.89, SPA 34.80 to 35.50, RealRain1K-L 31.31 to 32.88 (Table 5); CSUD NAFNet-32 Rain100L 33.28 unsupervised (Table 1) | none at inference | **yes** | CSUD yes (gdrive, NAFNet-32 derain) |
| 7 | **DAM degradation-guided channel modulation** (LoRA-IR, 2410.15385) | block | channel-wise scale/shift of NAFBlock features from a degradation embedding (their router is CLIP + MoE LoRA) | no isolated DAM ablation extracted; AiO weather results in papers.json | small | DAM yes; CLIP router and MoE no | yes (HF, setting I weather) |
| 8 | **Volterra gate VBlock replacing SimpleGate** (DHNet, 2502.19677) | block | 2nd-order polynomial product of conv branches (rank Q=4) instead of x1*x2 | GoPro: SimpleGate 34.12 to VBlock 34.75 (+0.63) for +5 GMACs (Table 4) | +5 % MACs | **yes** (elementwise products) | no |
| 9 | **Multi-dilation depthwise mixer**: MDCM/MSDAB (MZNet, WACV 2026, 2507.22407); Di-SpAM (DarkIR, CVPR 2025) | block | sum of 4 dilated dw3x3 + SimpleGate + SCA in place of the single dw3x3 | MZNet UHDM moire +0.34 (MSDAB only), +0.53 full vs all-NAFBlock (Table 2); DarkIR LOLBlur all-NAFBlock 26.24 to 26.90 (Table 6) | small | **yes** (dilated dw conv) | yes (MZNet gdrive; DarkIR HF) |
| 10 | **Drop SCA / flat low-res stack** (JD3Net, WACVW 2026, 2601.00703) and **per-block NPU latency profiling** (Samsung, 2601.11685) | deployment evidence | removing SCA; isotropic stack at 1/4 resolution; swapping NAF blocks for hardware-friendly variants chosen by on-device profiling | JD3Net: adding SCA *lowers* PSNR by 0.41 to 0.48 dB on the large model (Table 7); Samsung: SCA cited as a latency bottleneck on the Galaxy S24 NPU, 177 to 147 ms | saves latency | **yes** | no |
| 11 | **Haar-DWT-domain NAFNet + FiLM** (TIDY, IROS 2026, 2606.19813) | efficiency | run NAFNet on 4 Haar sub-bands (like pixel-unshuffle) + FiLM | same PSNR at about 4x fewer FLOPs (509 to 129 GFLOPs), +0.77 dB with FiLM and losses (thermal, Table IV) | -75 % FLOPs | **yes** | yes (gdrive, 443 MiB) |
| 12 | **UNet-- aggregated skip** (2412.18276) | memory | one aggregated multi-scale skip + re-expansion module | SIDD +0.04, GoPro +0.19; skip memory -93 % (Tables 4/5) | +8 % MACs | yes | no |
| 13 | **Zero-init LoRA 1x1 adapters per task** (Restoring Without Forgetting, 2608.23799) | continual learning | frozen NAFNet + per-degradation low-rank adapters + prototype router | 5-domain avg 24.03, vs 25.49 for joint AiO NAFNet (Table 1); only useful for adding tasks later | +4 % params per task | yes (1x1) | yes (gdrive) |
| 14 | **Degradation-routed expert decoder** (DeMoE, 2508.06228) | block | GAP+MLP+softmax router, 5 NAFBlock experts per decoder level | AIO-Blur avg +0.07 (GoPro +0.50) (Table 1) | 2x params, same MACs at k=1 | partly (data-dependent branch) | yes (OneDrive) |
| 15 | **Large AiO gains but NPU-hostile**: IMDNet (2511.04920), MLMIR Liquid-Mamba (2606.22801), InterIR (2511.10166), BiDeMem (2606.28112) | blocks | dynamic frequency filter + MoE routing (IMDNet); Mamba scans (MLMIR); per-sample dynamic kernels (InterIR); top-k memory slots (BiDeMem) | IMDNet H+R+N: NAFNet 27.01 to 31.19 (Table 5); MLMIR +1.89 avg; BiDeMem +0.26 avg | +7 to 13 M params | **no** | no |
| 16 | FFT / attention add-ons on deblur NAFNets: SFAFNet, FrENet, FSM-Net, DeepRFTv2, MBMamba, AIBNet, PDE layers | blocks | FFT filters, softmax cross-attention, Mamba, PDE solvers | GoPro gains of +0.3 to +1.3 dB over NAFNet (see table b) | varies | mostly **no** (PDE layer about 1 % MACs, needs checking) | some |

### Short take for S48 (derain/dehaze, phone NPU)
- **Cheapest wins are training-side.** CPR loss (#2), MaskDCPT-style pre-training or teacher (#3), wavelet-band output distillation (#4) and the rehazy / unpaired derain recipes (#5, #6) all leave the deployed NAFBlock graph unchanged.
- **Only one architectural add-on has derain/dehaze evidence on NAFNet and is NPU-legal:** AGF skip gating (#1). Its dehaze gain is measured against a weak NAFNet baseline (24.11 dB SOTS), and its derain gain is negligible (+0.07 dB).
- **Possible NPU-legal block swaps** with gains on other tasks: multi-dilation depthwise mixers (#9), Volterra gating (#8), and DAM-style degradation FiLM (#7).
- **Deployment evidence:** two independent sources (JD3Net, Samsung) say SCA can be dropped or is a latency hotspot on NPUs. Running NAFBlocks on Haar sub-bands (#11) cut FLOPs about 4x at equal PSNR in one paper.
- **No paper in the window shows an NPU-legal block that improves *derain* on a NAFNet baseline by more than about 0.1 dB.** The derain gains come from training recipes (CPR +1.91 dB, MaskDCPT +4.4 dB against the weak baseline, RGSUD +0.7 to 1.6 dB unpaired).


## (e) Open weights (for Agent B)

| id | tasks of checkpoints | host | url | size | note |
|---|---|---|---|---|---|
| SFAFNet | deblur (GoPro) | gdrive | https://drive.google.com/drive/folders/1t4tGzh2rwtH4ghbMMAUQRtLQtDU5rN9M | unknown | README says 'code will be released after the paper is published' but already links pre-trained models; repo contains SFAFNet.py only |
| FogChamber-NAFNet | fog-chamber dehaze, synthetic-fog fine-tuned dehaze, mixed | kaggle | https://www.kaggle.com/models/alingold/fog-removal | unknown |  |
| PECA | NAFNet-w64 + PECA on HSD (also XYDeblur, Restormer variants) | gdrive | https://drive.google.com/file/d/1CDL0MpdMgDTCjyo1YtxOHihvL8ZCMTws/view?usp=drive_link | unknown |  |
| MaskDCPT | NAFNet 5D all-in-one (dehaze/derain/denoise/deblur/low-light), NAFNet 12D all-in-one, NAFNet mixed-degradation | hf | https://huggingface.co/Jiakui/MaskDCPT | ~544 MB per NAFNet checkpoint (nafnet_maskdcpt_5d.pth 543,582,250 B; also 12d and mixed variants; PromptIR 285 MB, Restormer 209 MB, SwinIR 92 MB) | README: inference scripts + pretrained models released 2025-10-15; train scripts not yet released; UIR-2.5M dataset 'will be uploaded' |
| ORCANet | ORCANet pretrained models (experiment/pretrained_models) trained on SEUD video weather | gdrive | https://drive.google.com/drive/folders/1b6IpTLh-SJOuDo8oYSREKRpLY5zhxpiq?usp=sharing | unknown |  |
| CPL (CPLIR) | WeatherBench pretrained model only (README lists one benchmark); results zip also on gdrive | gdrive | https://drive.google.com/file/d/1XOwUCThKIKLov2FYWtyUA0AIB3rO7E_m/view?usp=sharing | unknown |  |
| OmniLight | pretrained weights for the repo (DINOLight WSRD bench confirmed in README; OmniLight checkpoint not explicitly listed in grep) | gdrive | https://drive.google.com/drive/u/0/folders/1NsOvvodp2KoSCvwzqdVpqb_52KGl8H3o | unknown |  |
| MS-Demosaic (dual camera) | MS demosaicing stage1/stage2 checkpoints | other (project page) | https://ms-demosaic.github.io | unknown | repo README says pretrained checkpoints are available on the project page (page links github, dataset on sync.com); not verified which link holds chec |
| ORNet / Enhanced GT (Beyond the Ground Truth) | CFMG (mask generator), ORNet (refinement) | gdrive | https://github.com/dhryougit/Beyond-the-Ground-Truth | unknown |  |
| CSUD | unsupervised deraining NAFNet-32 checkpoints (README: weights for all models; test with NAFNet width 32) | gdrive | https://drive.google.com/drive/folders/1QYcP8mR-18SrXYNn_Tqzel03vaQIKyk5?usp=sharing | unknown |  |
| MZNet | Medium and Small checkpoints; Large checkpoint pending per README | gdrive | https://drive.google.com/drive/folders/1qvPRNQ4KHpR409xMntJbBfEW1jnyKbV1?usp=sharing | unknown |  |
| RouteWinFormer | DPDD (dim 32/64), CSD, SRRS, Haze4K, NH-HAZE, deraining (per README test commands) | baidu | https://pan.baidu.com/s/1ChCiMJ_zESaV1_dliezApQ?pwd=pngt | unknown |  |
| CANDLE | CANDLE color ALN checkpoint (Git LFS, in repo) | github release | https://github.com/ron941/CANDLE/blob/main/pretrained_ckpt/candle.ckpt | unknown |  |
| SnowMaster | pretrained snow removal model (same folder as RealSnow10K data) | gdrive | https://drive.google.com/drive/folders/1PYi1NGT2ASLRQ3vKyWdX0dUDGFNFIDk0?usp=sharing | unknown |  |
| DeMoE | all-in-one deblur (AIO-Blur) | other (OneDrive/SharePoint) | https://cidautes-my.sharepoint.com/:u:/g/personal/alvgar_cidaut_es/EV2qVhGiwahKmnaTEQriziwBGAYB4DO89yFOmg5iF0aqag?e=znBKH1 | unknown | README: 'Code will be updated upon acceptance'; HF demo space Cidaut/DeMoE |
| F2R (Frames2Residual) | pre-trained NAFNet image denoisers (nafnet_rgb.pth, nafnet_raw.pth); F2R checkpoints raw.pth, rgb_sigma30.pth 'will be provided separately' | gdrive | https://drive.google.com/drive/folders/1REk44iw0usXG9QTjQUH21Epu2MNLBk40?usp=sharing | unknown |  |
| TIDY | thermal IR denoising (tidy.pth) | gdrive | https://drive.google.com/file/d/1C0qBxbgoZjGgQ6WFHB5QBsyl6ZQD53h2/view?usp=sharing | 443 MiB (README) |  |
| DeepRFTv2 | ckpts folder (tasks not itemised in README); separate Baidu link for results images | baidu | https://pan.baidu.com/s/1qBAv43rvyWa68RlQGVrWPA?pwd=2t7a | unknown | PDF links DeepMed-Lab-ECNU/Single-Image-Deblur (model zoo page pointing to INVOKERer/DeepRFTv2) |
| RwF | RwF adapter paths D2-D5 + prototypes for Restormer and NAFNet backbones; D1 uses official NAFNet-SIDD-width32 | gdrive | https://drive.google.com/file/d/1iahWY4R8QfuQ3KIqleOXEYI_XJmLBuMO/view?usp=drive_link | unknown |  |
| MambaTM | pretrained ReBlurNet code/LPD_learning/model_zoo/NAF_decoder.pth confirmed in README; MambaTM restoration weights not confirmed | github | https://github.com/xg416/MambaTM | unknown |  |
| LoRA-IR | Setting I (4-task adverse weather) released 2024.10.20 per README; other settings not confirmed | hf | https://huggingface.co/shallowdream204/LoRA-IR/tree/main | unknown |  |
| DarkIR | LOLBlur / multi-task low-light | hf + OneDrive (sharepoint) | https://huggingface.co/Cidaut/DarkIR/ | unknown |  |
| NTN-NoiseTranslation | pretrained NAFNet + noise translation network | gdrive | https://drive.google.com/drive/folders/1Wy7lSRM7yrceQs5DGUJFBo8Mh9kQNExj | unknown |  |
| FLOL | LLIE (UHD-LL, all) | github repo | https://github.com/cidautai/FLOL/tree/main/weights | ~0.44 MB each (flolv2_UHDLL.pt, flolv2_all_111439.pt) |  |
| UniRestore | stage1 + stage2 checkpoints | gdrive | https://drive.google.com/file/d/1m2a-8SUtVZaG5ovysJKWqc_mzgGCtDrx/view | unknown |  |

Note for Agent B: checkpoints were not downloaded; sizes are only given where a README states them. All papers.json entries also carry `github` and `sources`.
