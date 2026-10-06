# NAFNet-family checkpoints: measured vs reported (Agent B)

Generated from `tested.json` (2026-10-04). Host aberdeen, GPU 1 (Quadro RTX 6000, fp32), shared with a running training job, so latencies are noisy and only comparable within this file.

## Harness validation

- Our protocol (`eval_three.py`, copied verbatim from `src/eval/metrics.py`, `src/data/datasets.py`, `src/data/degradations.py`): RGB, [0,1], clip, centre-crop to x16 on input and GT, per-image PSNR/SSIM (skimage, win 7) averaged; BSD68 noise uint8-cast with per-file seed sha256(filename). Every row also records the PSNR of the untouched degraded input and the fraction of output pixels outside [-0.05, 1.05]; one input/output/GT PNG per set is saved on aberdeen (`results/png`).
- Our own S11-W24-KD seed0 checkpoint through this harness: denoise mean 30.9587 (known 30.959), Rain100L 36.2227 (36.222), SOTS-clean 30.3711 (30.372): all within 0.001 dB (`harness_verification_s11.json`).
- Official NAFNet: SIDD-w64 on SIDD val 40.3045 (paper 40.30); GoPro-w64 (NAFNetLocal) on GoPro test 33.7246 (paper 33.69, +0.03).
- The very low BSD68 numbers of the official NAFNet SIDD/GoPro models are real model behaviour, not a harness bug: the outputs diverge on synthetic AWGN (99% of output pixels outside [0,1] for GoPro at every sigma and for SIDD at sigma 50; see `png/nafnet_official_awgn_divergence.png`: noisy input, SIDD output at s15/s25/s50, GoPro output at s15). The same harness reproduces S11 to 0.001 dB and the in-domain SIDD/GoPro numbers to 0.04 dB.

## Measured vs paper-reported (paper's own benchmark, paper-style protocol)


### deblur

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| DeMoE | DeMoE.pt [task=auto] | GoPro_test | 1111 | no | 30.066 | 30.06 | +0.006 |
| MaskDCPT | nafnet_maskdcpt_5d.pth | GoPro_test | 1111 | no | 31.409 | 31.40 | +0.009 |
| nafnet_official_gopro | - | GoPro_test | 1111 | no | 33.725 | 33.69 | +0.035 |

### defog (real chamber)

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| FogChamber-NAFNet | fog_chamber_nafnet_model_state_20260615.pth [residual_rgb] | FogChamber_test_552 | 552 | no | 13.632 | 24.33 | -10.698 **(>0.3)** (released inference wrapper x+core(x); the same weights with the training-time sigmoid wrapper reproduce exactly) |
| FogChamber-NAFNet | fog_chamber_nafnet_model_state_20260615.pth [sigmoid] | FogChamber_test_552 | 552 | no | 24.330 | 24.33 | -0.000 |

### dehaze

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| MaskDCPT | nafnet_maskdcpt_5d.pth | SOTS_outdoor_500 | 500 | no | 31.421 | 31.40 | +0.021 |

### denoise

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| MaskDCPT | nafnet_maskdcpt_5d.pth | CBSD68_s25_fullres | 68 | no | 31.358 | 31.41 | -0.052 |

### denoise (real)

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| NTN-NoiseTranslation | NAFNet+NTN | SIDD_val_1280crops | 1280 | no | 39.164 | 39.24 | -0.076 |
| nafnet_official_sidd | - | SIDD_val_1280crops | 1280 | no | 40.305 | 40.30 | +0.005 |

### derain

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| CSUD | net_rain100l.pth [params] | Rain100L_fullres | 100 | no | 33.177 | 33.28 | -0.103 |
| MaskDCPT | nafnet_maskdcpt_5d.pth | Rain100L_fullres | 100 | no | 39.947 | 39.92 | +0.027 |

### low-light

| paper | checkpoint | set | n | our protocol? | measured PSNR | reported PSNR | gap (measured - reported) |
|---|---|---|---|---|---|---|---|
| DarkIR | DarkIR_384.pt (width 32) | LOLv2_Real_test | 100 | no | 19.999 | 23.87 | -3.871 **(>0.3)** (checkpoint variant unknown, DarkIR-m size; compared to the -mt value) |
| FLOL | flolv2_all_111439.pt | LOLv2_Real_test | 100 | no | 21.750 | 21.75 | -0.000 (repo formula peak=max(GT), unclamped; standard clipped PSNR 22.10) |

## All tested checkpoints on OUR protocol (BSD68 s15/s25/s50, Rain100L, SOTS-clean 424)

`in` = PSNR of the untouched degraded input (baseline). Labels: in-domain / closest-task / out-of-domain as recorded per row in tested.json.

| paper | checkpoint | BSD68 s15 | s25 | s50 | Rain100L | SOTS-clean | params (M) | latency 256 (ms) |
|---|---|---|---|---|---|---|---|---|
| FogChamber-NAFNet | fog_chamber_nafnet_model_state_20260615.pth [residual_rgb] | 9.36° | 9.20° | 8.86° | 8.68° | 11.32~ | 29.16 | 35.62 |
| FogChamber-NAFNet | fog_chamber_nafnet_model_state_20260615.pth [sigmoid] | 12.31° | 11.90° | 11.17° | 11.48° | 14.32~ | 29.16 | 34.26 |
| FogChamber-NAFNet | synthetic_finetuned_nafnet_model_state_20260615.pt [residual_rgb] | 21.78° | 18.84° | 14.16° | 20.61° | 20.99~ | 29.16 | 35.56 |
| nafnet_official_sidd | - | 25.72 | 14.61 | 4.96 | 23.79° | 15.40° | 115.98 | 51.07 |
| nafnet_official_gopro | - | 5.07° | 5.13° | 5.07° | 23.57° | 15.71° | 67.89 | 56.13 |
| CPL (CPLIR) | CPLIR_Weatherbench.pth (CPLIR decoder=True; yml type SparsePromptIR does not exist in the repo) | 22.63° | 18.40° | 14.69° | 30.20~ | 16.59~ | 35.38 | 222.55 |
| CSUD | net_rain100l.pth [params] | 24.41° | 20.15° | 14.77° | 33.29 | 15.86° | 29.16 | 36.76 |
| DarkIR | DarkIR_384.pt (width 32) | 11.49° | 11.44° | 12.43° | 10.71° | 7.19° | 3.32 | 25.02 |
| DeMoE | DeMoE.pt [task=auto] | 25.53° | 22.30° | 13.03° | 23.22° | 15.24° | 20.15 | 235.03 |
| F2R (Frames2Residual) | nafnet_rgb.pth [bgr input] | 33.89 | 30.94 | 26.64 | 25.50° | 15.85° | 26.14 | 60.3 |
| FLOL | flolv2_all_111439.pt | 17.27° | 15.99° | 13.31° | 16.87° | 9.67° | 0.09 | 29.09 |
| LoRA-IR | LoRA-IR Setting I (fp32 router) | 24.84° | 20.04° | 7.79° | 25.39~ | 16.07° | 81.66 | 1779.84 |
| MZNet | MZNet_M_UHDM.pth (UHDM_m.yml) | 18.69° | 17.59° | 15.06° | 18.50° | 17.81° | 12.61 | 38.14 |
| MaskDCPT | nafnet_maskdcpt_5d.pth | 33.96 | 31.36 | 28.16 | 39.94 | 29.82 | 67.89 | 32.09 |
| NTN-NoiseTranslation | NAFNet (their pretrained denoiser alone) | 34.18° | 25.37° | 17.85° | 21.58° | 6.52° | 29.14 | 30.42 |
| NTN-NoiseTranslation | NAFNet+NTN | 30.65° | 24.30° | 17.66° | 25.09° | 15.77° | 29.43 | 36.18 |
| ORNet / Enhanced GT (Beyond the Ground Truth) | ORNet (cond 0.3) | 27.04° | 22.37° | 16.32° | 25.39° | 15.79° | 17.89 | 26.72 |
| OmniLight | omnilight_bench.pth + DINOv2 vitb14_reg (torch.hub) | 15.37° | 14.53° | 13.32° | 16.35° | 15.28° | 28.95 | 1023.61 |
| PECA | PECA_NAFNet_w64.pth (guide = input) | 20.33° | 17.00° | 14.20° | 24.97° | 15.75° | 34.17 | 122.42 |
| RwF | net_g_latest.pth | 28.53 | 26.13 | 19.69 | 29.73 | 26.54 | 34.33 | 60.55 |
| SnowMaster | checkpoint_0318.pth (NAFNetLocal w32, as src/engine/inference.py) | 23.66° | 20.06° | 15.14° | 26.56° | 16.12° | 17.11 | 34.08 |
| TIDY | tidy.pth | 16.98~ | 16.88~ | 16.56~ | 17.04° | 16.11° | 116.00 | 36.87 |
| *(degraded input)* | | 24.83 | 20.54 | 15.00 | 25.52 | 15.86 | | |

No mark = in-domain for that checkpoint; `~` = closest task; `°` = out-of-domain (model never trained for that degradation).

Reference (our project, same harness): AdaIR all-in-one teacher 31.253 (BSD68 mean) / 38.641 / 30.072; S11-W24-KD 30.959 / 36.222 / 30.371.

### Best in-domain model per set on our protocol

- bsd68_s15: **MaskDCPT** (nafnet_maskdcpt_5d.pth) 33.957 dB
- bsd68_s25: **MaskDCPT** (nafnet_maskdcpt_5d.pth) 31.363 dB
- bsd68_s50: **MaskDCPT** (nafnet_maskdcpt_5d.pth) 28.160 dB
- rain100L: **MaskDCPT** (nafnet_maskdcpt_5d.pth) 39.939 dB
- sots_clean: **MaskDCPT** (nafnet_maskdcpt_5d.pth) 29.821 dB

## Skipped / failed

| id | status |
|---|---|
| SFAFNet | failed: released model code is redacted -- SFAFNet.py has the bodies of FreG, Gate.__init__, Fusion and Fusion2 removed (IndentationError at line 580; FreG.forward references undefined low_part). README: code to be released after publication. Checkpoints download and load as state_dicts (2332 tensors, keys fg.qkv, gate.conv_mean/conv_std, fusion.cam12/13/23), but the network cannot be built without guessing the missing modules, so no forward pass was run. |
| UNet-- | skipped: no public weights (papers.json weights.available = no) |
| EdgeDeblur-Samsung | skipped: no public weights (papers.json weights.available = no) |
| NAFNet-Baselines-CIFAR10 | skipped: no public weights (papers.json weights.available = no) |
| DocShaDiffusion | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| DRIFT | skipped: no public weights (papers.json weights.available = no) |
| DHNet | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| FrDiff | skipped: no public weights (papers.json weights.available = no) |
| DACG-IR (AGF on NAFNet) | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| MBMamba | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| NGPS | skipped: no public weights (papers.json weights.available = no) |
| LightWorker (ALN diffusion shadow generation) | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| JD3Net | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| BiDeMem | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| MS-DehazeNet (Rehazy) | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| ORCANet | skipped: video all-in-one weather model (needs SpyNet flow + Depth-Anything sub-networks and multi-frame clips); its SEUD test data is 'under preparation' (unreleased) and our 3 sets are single images, so no meaningful test without fabricating a temporal sequence |
| Polarization AIO (IPRB dual-branch, unnamed) | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| GFRRN | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| MS-Demosaic (dual camera) | skipped: multispectral demosaicing (4x4 MS mosaic + RGB Bayer guide), a different input modality; not applicable to RGB restoration sets; checkpoint location on the project page not verified |
| NAFRecon / LSGNet (MRI token-mixing study) | skipped: no public weights (papers.json weights.available = no) |
| FrENet | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| SUPER (CG-SUPER) | skipped: no public weights (papers.json weights.available = no) |
| CLIP-NTHaze (NTIRE 2026 night dehazing, team07) | skipped: no public weights (papers.json weights.available = no) |
| TDP-CR | skipped: no public weights (papers.json weights.available = no) |
| DA2Diff | skipped: no public weights (papers.json weights.available = no) |
| HSI-VAR | skipped: no public weights (papers.json weights.available = no) |
| ALN-R (NTIRE 2025 ALN winner) | skipped: no public weights (papers.json weights.available = no) |
| BluRef | skipped: no public weights (papers.json weights.available = no) |
| UniCoRN | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| IMDNet | skipped: no public weights (papers.json weights.available = no) |
| NAFNet+PDE | skipped: no public weights (papers.json weights.available = no) |
| RouteWinFormer | skipped: weights on Baidu Netdisk only (not downloadable here) |
| Poisson2Gaussian | skipped: no public weights (papers.json weights.available = no) |
| MetaScope | skipped: no public weights (papers.json weights.available = no) |
| CANDLE | skipped: inference needs per-image pre-extracted DINO tokens and surface normals from an external depth model (utils/aln_dataset.py ALNDatasetGeom) plus a 223 MB Git-LFS checkpoint; colour ambient-light normalisation only (CL3AN not downloaded); not run for time |
| FSM-Net | skipped: no public weights (papers.json weights.available = no) |
| DeblurFlow | skipped: no public weights (papers.json weights.available = no) |
| MLMIR (Multi-tau Liquid-Mamba) | skipped: no public weights (papers.json weights.available = no) |
| SPI/SKD bone scintigraphy (NAFNet+) | skipped: no public weights (papers.json weights.available = no) |
| RGSUD | skipped: no public weights (papers.json weights.available = no) |
| GLOWDeblur | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| Dual-Input Frequency-Aware TISR | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| DeepRFTv2 | skipped: weights on Baidu Netdisk only (not downloadable here) |
| Instant Video Models (stabilizers) | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| AIBNet | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| UCMNet | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| MambaTM | skipped: requires the mamba_ssm CUDA extension (selective_scan) which has no wheel for torch 2.5.1/cu124 here and would need a source build; video turbulence model whose restoration weights are Git-LFS objects; ATSyn video test data not downloaded |
| PSD | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| MID | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| InterIR | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| EvenFormer | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| Task-aware QUBO | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| SelfCryoET-VolumeShuffle | skipped: no public weights (papers.json weights.available = no) |
| FGS-VideoDenoise | skipped: no public weights (papers.json weights.available = no) |
| UniRestore | skipped: diffusion-prior model (Stable-Diffusion SCEdit + CFRM + TFA, Lightning CLI) needing SD base weights and the diffusers/lightning stack; perceptual/task-oriented metrics; not run for time |
| DExNet | skipped: weights availability unknown / no checkpoint link found (papers.json weights.available = unknown) |
| UPADNet | skipped: no public weights (papers.json weights.available = no) |

## Notes per tested paper

- **FogChamber-NAFNet**: Plain NAFNet-w32 (29.16M). IMPORTANT: the release's run_defogging_inference.py wraps every checkpoint as x + core(x) ('residual_rgb'), but the fog-chamber checkpoint was trained in fog_rgb_benchmark.py as SigmoidOutput(core) (its provenance points to benchmark checkpoints/nafnet_fc). With sigmoid(core(x)) we reproduce the paper exactly (24.3297 dB / 0.7912 vs 24.33 / 0.7912; first test image 23.5637 dB = their metrics.csv); with the released residual wrapper the same weights give ~13.6 dB. The synthetic fine-tuned checkpoint is evaluated with its config's residual_rgb wrapper. Our 3 sets are all out of domain for these models (SOTS = closest task) and both fall far below the untouched input on BSD68/Rain100L: they apply a strong global contrast/colour stretch (verified visually on a PNG). Experimental Kaggle variations (depth_dependent, mixed_chamber) are post-submission extras, not tested. Our-set tiling: the release's own 512/64 ramp-blended tiled_inference; paper set: whole 512x512 forward as in the benchmark.
- **nafnet_official_sidd**: Reference model, not a 2024-2026 paper. Built with the repo's own NAFNet_arch (strict load); GoPro uses NAFNetLocal (TLC, train_size 256) exactly as options/test/GoPro/NAFNet-width64.yml. latency on aberdeen GPU 1 (Quadro RTX 6000, fp32), which is SHARED with a running training job (S11-DB-BAND), so absolute latency is inflated/noisy; compare models only within this file | Divergence check: frac_pixels_out_of_range (output outside [-0.05,1.05]) is 0.99 for GoPro at every sigma and 0.31/0.99 for SIDD at sigma 25/50, i.e. the network output explodes on AWGN; the harness itself reproduces our own S11-W24-KD checkpoint within 0.001 dB (results/harness_verification_s11.json) and the in-domain SIDD/GoPro numbers within 0.04 dB. latency on aberdeen GPU 1 (Quadro RTX 6000, fp32), which is SHARED with a running training job (S11-DB-BAND), so absolute latency is inflated/noisy; compare models only within this file
- **nafnet_official_gopro**: Reference model, not a 2024-2026 paper. Built with the repo's own NAFNet_arch (strict load); GoPro uses NAFNetLocal (TLC, train_size 256) exactly as options/test/GoPro/NAFNet-width64.yml. latency on aberdeen GPU 1 (Quadro RTX 6000, fp32), which is SHARED with a running training job (S11-DB-BAND), so absolute latency is inflated/noisy; compare models only within this file | Divergence check: frac_pixels_out_of_range (output outside [-0.05,1.05]) is 0.99 for GoPro at every sigma and 0.31/0.99 for SIDD at sigma 25/50, i.e. the network output explodes on AWGN; the harness itself reproduces our own S11-W24-KD checkpoint within 0.001 dB (results/harness_verification_s11.json) and the in-domain SIDD/GoPro numbers within 0.04 dB. latency on aberdeen GPU 1 (Quadro RTX 6000, fp32), which is SHARED with a running training job (S11-DB-BAND), so absolute latency is inflated/noisy; compare models only within this file
- **CPL (CPLIR)**: Only the WeatherBench model is released (the 3-task/5-task models behind the CBSD68/SOTS/Rain100L numbers are not). Built as CPLIR(decoder=True) (the yml's type 'SparsePromptIR' does not exist in the repo), reflect-pad 16 as SwinIRModel.test. WeatherBench not downloaded; paper reports Y-channel PSNR.
- **CSUD**: NAFNet w32 from the repo's basicsr/archs/NAFNet_arch.py, key 'params' (SRModel default; test yml leaves param_key commented). A first run with 'params_ema' gave 17.07 dB on Rain100L (EMA weights of the unsupervised training are unusable); that run is superseded.
- **DarkIR**: Only the HF checkpoint DarkIR_384.pt was obtainable (OneDrive folder needs a browser session). Width 32 / 3.32M params = DarkIR-m size; whether it is the LOLBlur-only or multi-task (-mt) model is not stated; the LOLv2-Real paper value used for the gap is DarkIR-mt (multi-task) 23.87, so the gap is indicative only. Width inferred from the checkpoint; blocks per options/inference/LOLBlur.yml; zero-pad x8 as inference.py.
- **DeMoE**: GitHub archs/DeMoE.py + options/inference/DeMoE.yml (k_used=1), zero-pad x16, clamp, task='auto' router, as inference.py.
- **F2R (Frames2Residual)**: Only the released per-frame NAFNet image denoiser (nafnet_rgb.pth, models/nafnet_rgb.py Baseline) is single-image and testable on our sets. The F2R video checkpoints (rgb_sigma30.pth, raw.pth, in the repo) need multi-frame clips + PWC-Net and their paper sets (DAVIS/Set8/CRVD) are video; not run. F2R feeds cv2 BGR frames, so we feed BGR.
- **FLOL**: create_model() = FLOL(nf=16), weights shipped in the repo (flolv2_all_111439.pt, the checkpoint options/LOLv2-Real.yml uses). The repo's evaluation.py PSNR = 20 log10(max(GT)/rmse) on the UNclamped output: with that formula we get 21.7496 = the paper's FLOL (not FLOL+) LOLv2-Real 21.75, so this checkpoint is FLOL and the paper used that formula; the standard clipped peak-1 PSNR on the same outputs is 22.10. Gap in TESTED.md uses the repo formula.
- **LoRA-IR**: PriorFtModelL + CLIPDeRouter (openai/clip-vit-large-patch14-336) as test_3input.py, router in fp32 instead of bf16. Only Setting I is released; its paper sets (Snow100K, Outdoor-Rain, RainDrop) not downloaded; the 3-task BSD68/Rain100L/SOTS numbers belong to an unreleased setting. Latency includes the CLIP router and its CPU-side PIL preprocessing (multi-crop resize), hence ~1.8 s. At sigma 50 the output collapses (7.8 dB, below the 15.0 dB input).
- **MZNet**: Released: Medium and Small only (Large, the paper's main model, withheld). Tested MZNet-M (UHDM) via MZNetLocal + configs/UHDM_m.yml, reflect-pad 32, clip. UHDM/FHDMi test sets are multi-GB, not run.
- **MaskDCPT**: NAFNetBaseline w64 [1,1,1,28] from the repo's basicsr/archs/nafnet_arch.py, params_ema (as test_NAFNet_5d.yml), reflect-pad x16 (SRModel window_size 16), strict load. Paper table labels the rain set 'Rain200L' but the repo yml evaluates Rain100L (rainy/norain); our Rain100L full-res 39.95 matches the 39.92 claim, so it is Rain100L. CBSD68 uses our filename-seeded noise (their realisation differs). 12D and mixed checkpoints not tested (same arch; time). LOL not run (LOL-v1 eval set not downloaded).
- **NTN-NoiseTranslation**: Built from models/modules/{NAFNet,NTNet}_arch.py with options/test/nafnet_trans.yml settings, strict load; NTNet injects random noise (level 100) so torch is seeded 0 per set. The plain pretrained denoiser row is their NAFNet without the translator (reference). SSIM gap vs paper is a metric-implementation difference (we use Wang 11x11 on uint8-rounded RGB; PSNR is the comparable number).
- **ORNet / Enhanced GT (Beyond the Ground Truth)**: ORNet(img_channel=4, w64) with cond=0.3 as test_refinement.py. It refines OTHER models' outputs; applied here directly to the degraded inputs (out-of-domain). Paper metrics are perceptual (pyiqa) on enhanced GT; no comparable PSNR row.
- **OmniLight**: OmniLight(channels=32) + DINOv2 vitb14_reg (torch.hub) as test_*.py; reflect-pad to x112 whole-image instead of their fixed 448 tiling of 960x1280 inputs. Paper sets (Ambient6K, CL3AN, WSRD+) not downloaded.
- **PECA**: StereoNAFNetLocal from options/PECA_NAFNet_w64.yml, strict load. Stereo model: our single-image sets are fed with guide view = input (degenerate). HSD test split is 5.1 GB (> 2 GB limit), so the paper benchmark was not run.
- **RwF**: RwF-NAFNet final checkpoint (Degradations_NAFNet_D1_D2_D3_D4_ft_D5_Adapters), NAFNetAdapters built from the repo yml; loaded with strict=False exactly like test_degradations_nafnet.py (0 missing / 0 unexpected keys after pre-allocating 3 committed adapters). Oracle adapter per set (D1 backbone for BSD68, D3 for Rain100L, D4 for SOTS). Paper numbers are on the authors' own DIV2K-synthesised 5-domain benchmark, not comparable to ours; prototype routing not run.
- **SnowMaster**: NAFNetLocal w32 [1,1,1,28] exactly as src/engine/inference.py. No ground-truth paired test in the paper (RealSnow10K is no-reference), so no paper-protocol row; our 3 sets are out-of-domain (no desnow GT set available here: our CSD copy has no targets).
- **TIDY**: TIDYNet() + tidy.checkpoint.load_checkpoint (strict). SCaN-TIR is 35 GB; IRE not obtained; no paper-protocol row.
