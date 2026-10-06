# Phase-Locked Decoder Block (PLDB)

## Idea

PLDB replaces each plain two-NAFBlock decoder stage at D2 and D1 with one composite block. It retains the two trained NAFBlocks so an S48 checkpoint maps exactly, then adds a wide, low-resolution processor **inside the replacement block**. The processor reads 2×2 means of the pair’s output, mixes them with horizontal and vertical depthwise filters and dense channel layers, and returns a correction that is constant within each 2×2 feature cell. This spends parameters where spatial MACs are cheaper. The added path cannot change the zero-mean differences *within* those cells; S48’s original path and its measured-useful streak gates continue to handle fine detail. PLDB has no new global statistic or colour head, avoiding the crop-size failure documented in `FOLD_FAILURE.md:51-70`.

```text
stage input ── S48 NAFBlock 0 ── S48 NAFBlock 1 ──────────────── add ── output
                                      │                          ▲
                                      AvgPool 2×2                │
                                      1×1: C→E, ReLU             │
                                      split E/2 + E/2            │
                                      DW 1×9 | DW 9×1            │
                                      concat, 1×1: E→E, ReLU      │
                                      zero-init 1×1: E→C         │
                                      nearest resize ×2 ─────────┘
```

## Diagnosis and placement

D2 and D1 are `decoders.2` and `decoders.3`: 48×128² and 24×256² at a 256² input (`DIAGNOSIS.md:3-4`). Bypassing them loses 10.65 and 17.18 dB on derain, while they have only about 75k parameters together (`DIAGNOSIS.md:11-12,18-25`). Streak pixels contain about 74% of remaining derain error; 84% of that error’s energy is in the measured low and mid bands (`DIAGNOSIS.md:27-30`). Denoise has 55% high-band error (`DIAGNOSIS.md:33`), so the added path is restricted to block means. The existing D2/D1 oriented streak gates stay after PLDB: removing them cost 2.06/3.26 dB on derain (`DIAGNOSIS.md:14`). The two strip gates also stay for this first controlled comparison; their near-zero ablations (`DIAGNOSIS.md:15`) do not make their removal function-preserving.

## Exact operation

Let `N₀,N₁` be the original S48 blocks, `A₂` non-overlapping average pooling, and `U₂` nearest-neighbour 2× resize. With even spatial dimensions,

```text
Y = N₁(N₀(X))                                      [B,C,H,W]
M = A₂(Y)                                          [B,C,H/2,W/2]
Z = ReLU(W_in(M))                                  [B,E,H/2,W/2]
Z_h,Z_v = Split(Z, E/2)                            each [B,E/2,H/2,W/2]
V = Concat(DW_1×9(Z_h), DW_9×1(Z_v))               [B,E,H/2,W/2]
R = W_out(ReLU(W_mix(V)))                           [B,C,H/2,W/2]
PLDB(X) = Y + U₂(R)                                [B,C,H,W]
```

`W_in`, `W_mix`, and `W_out` are biased 1×1 convolutions. The two depthwise convolutions are biased and use same-size zero padding. `W_out` weights and bias are zero at construction. Thus `PLDB(X)=N₁(N₀(X))` exactly at initialization, and `W_out` can receive gradients on the first step. No extra normalization is introduced.

For `P=U₂A₂`, `P²=P` in real arithmetic. Because `U₂(R)` is constant within each 2×2 cell,

```text
(I−P) PLDB(X) = (I−P) Y.
```

This is a **cell-detail invariant**, not a Fourier high-frequency guarantee: a block-constant correction can have energy at cell boundaries. It protects the three zero-mean spatial phase components of each cell from this new path. S48’s NAFBlocks and streak gates can still change them during training.

At D2, `(C,E,H,W)=(48,160,128,128)` and the wide processor runs at 64². At D1, `(24,64,256,256)` and it runs at 128². A nine-cell oriented kernel spans 18 input pixels at D2 and nine at D1; it supplies directional structure at the broad-ghost scale, rather than trying to enlarge an already near-global receptive field (`DIAGNOSIS.md:43`). Both stages use the same block definition with separate weights.

## Three mechanisms considered and live literature check

| Candidate and diagnosis | Closest work | Decision |
|---|---|---|
| **Phase-expanded latent mixer:** PixelUnshuffle the entire D1 feature map, use a wide channel mixer, then PixelShuffle a correction. It targets the 75k-parameter bottleneck (`DIAGNOSIS.md:25`). | [PAIR’s split-convolution block](https://openaccess.thecvf.com/content/WACV2024/papers/Shyam_PAIR_Perception_Aided_Image_Restoration_for_Natural_Driving_Conditions_WACV_2024_paper.pdf) already uses PixelUnshuffle, pointwise/depthwise mixing, PixelShuffle and a residual. [Hybrid Pixel-Unshuffled Network](https://arxiv.org/abs/2203.08921) also uses packed low-resolution processing. | Drop: the operation is substantially established, and processing all four phases spends MACs on the denoise-sensitive detail components. |
| **Cross-stage proposal/veto:** D2 predicts a broad correction; a D1 feature gate decides where it passes. It targets the 74% streak-pixel error (`DIAGNOSIS.md:28-30`). | [MSDT](https://ojs.aaai.org/index.php/AAAI/article/view/27865) gates inter-scale derain features; [MPRNet](https://openaccess.thecvf.com/content/CVPR2021/papers/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.pdf) propagates coarse restoration information. | Drop: its defining cross-scale gate is too close to established fusion, and it adds full-resolution gating work. |
| **Phase-locked block-mean processor (PLDB):** add wide oriented processing only in the range of `P`, leaving `(I−P)Y` unchanged. It targets broad rain residue and protects cell detail relevant to denoise (`DIAGNOSIS.md:28-33`). | [FDResNet](https://arxiv.org/abs/2109.12556) has separate low/high connections; [SPDNet](https://openaccess.thecvf.com/content/ICCV2021/papers/Yi_Structure-Preserving_Deraining_With_Residue_Channel_Prior_Guidance_ICCV_2021_paper.pdf) uses wavelet levels for deraining; [MRLPFNet](https://openaccess.thecvf.com/content/ICCV2023/papers/Dong_Multi-Scale_Residual_Low-Pass_Filter_Network_for_Image_Deblurring_ICCV_2023_paper.pdf) studies low-pass residual processing. | Keep as a bounded design hypothesis. The searched work establishes low/high branches and multiscale processing; it does not establish this exact cell-detail invariant combined with a widened, directional, warm-startable fine decoder stage. This is not a claim of exhaustive priority. |

The oriented filters alone are established components—S48 already has them (`student_v3.py:372-383`) and [RAINet](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/ell2.70471) uses directional convolutions. PLDB’s proposed contribution is the **restricted destination of the new capacity** and its exact preservation of within-cell detail.

## Parameters, MACs and operators

Counts include convolution biases and the existing two NAFBlocks’ parameters, including affine norms. MACs count convolution multiplies at batch 1 and 256² input; pooling, resize and elementwise operations are excluded. The existing pair’s formula follows `nafnet.py:111-160`: parameters `2(7C²+33C)` and MACs `2[(6C²+18C)HW+C²]`. PLDB adds `CE+E + 10E + E²+E + EC+C` parameters and `(2CE+9E+E²)HW/4` MACs.

| Stage | S48 pair | Added PLDB path | Replacement block |
|---|---:|---:|---:|
| D2, 48×128², E=160 | 35,424 params; 0.481301 GMAC | 42,928 params; 0.173670 GMAC | 78,352 params; 0.654971 GMAC |
| D1, 24×256², E=64 | 9,648 params; 0.509609 GMAC | 7,960 params; 0.126878 GMAC | 17,608 params; 0.636487 GMAC |
| **Total** | **45,072 params; 0.990910 GMAC** | **50,888 params; 0.300548 GMAC** | **95,960 params; 1.291458 GMAC** |

The replacement more than doubles these two stages’ block parameters for 30.3% more pair MACs, within the **+0.35 GMAC** decoder-change ceiling. Its expected new ONNX compute ops are Conv, AveragePool, Relu, Split, Concat, Resize and Add. The inherited NAFBlocks retain their existing normalization ops; PLDB adds none. The whole-model INT8 Galaxy S24 latency must be measured against `4.84×1.15=5.566 ms`; MACs cannot certify it.

## Expected effect and pre-registered reading

The primary hypothesis is a lower Rain100L streak-mask MSE and higher derain PSNR at matched steps. The 2×2 projection gives a large channel mixer a low spatial cost, while the original pair and streak gates retain fine-detail handling. Dehaze may benefit where the error is a spatially smooth feature bias, but **no improvement in per-image global colour level is assumed**: `DIAGNOSIS.md:31-32` attributes 97.7% of its error to the low band, while `FOLD_FAILURE.md:51-70` shows why crop-trained global estimates can fail. Exact initialization preserves denoise initially; it does not guarantee preservation after training.

Before reading validation, compute S11’s seed spread for each task at the matched step as maximum minus minimum PSNR across its recorded seeds. `FOLD_FAILURE.md:81` reports a 0.56 dB dehaze spread at 90k; use the histories for other tasks and steps. Compare PLDB and S48 at the same 90k steps, seed, EMA evaluator, datasets and crop policy (`DIAGNOSIS.md:1-4`). A **derain lead** requires gain greater than both +0.20 dB and the matched S11 derain seed spread, denoise no worse than its seed spread, and dehaze no worse than its seed spread. A **dehaze lead** requires gain greater than both +0.30 dB and the matched S11 dehaze spread, plus lower per-image RGB mean bias on the same clear-GT subset; it has the same denoise guard. Report streak/off-streak MSE, error-band energies, full-image versus tiled-128 results, and whole-model INT8 phone latency. A one-seed lead is provisional; repeat with two more seeds before claiming a gain.

The cheapest falsification is an S48 inference-only oracle on the same validation images: form the RGB residual to ground truth, project it separately onto 2×2 and 4×4 block-constant corrections, and report recoverable streak-mask MSE and task PSNR. Stream only aggregate JSON into `reports/decoder_block/`. This tests whether the restricted spatial destination has useful error headroom; it is an upper bound, not a predicted trained gain. If the oracle headroom is negligible, stop before training. The main risks are 2×2 cell boundaries, loss of rain detail that the low-band path cannot address, and Resize or memory traffic exceeding its MAC-based latency estimate.


## Falsification oracle: RUN (director, 2026-10-05; `oracle_blockmean.py`, raw `oracle_results.json`)
S48 90k EMA, same sets as DIAGNOSIS. Oracle = add the exact 2x2 (or 4x4) block-mean of the true residual (clean - output) to S48's output:
| task | S48 | + perfect 2x2 block-mean correction | error energy in the 2x2 range | 4x4: PSNR / share |
|---|---:|---:|---:|---:|
| denoise (sigma 25) | 31.15 | 34.12 | 48.8 % | 32.19 / 21.0 % |
| derain | 37.13 | 43.03 (streak-mask MSE 6.8e-4 -> 1.7e-4) | 73.8 % | 39.85 / 46.0 % |
| dehaze (first 100) | 30.43 | 46.61 | 96.3 % | 44.28 / 94.0 % |
Reading: the restricted range is NOT the limiting factor; most remaining derain error is block-mean-representable (upper bounds, not predictions).
Dehaze's correction is global colour, which a local D2/D1 path cannot infer from 128-px crops (FOLD_FAILURE.md), so no dehaze gain is claimed.
Tests: `test_block.py` 8/8 pass (identity at init, exact warm start, cell-detail invariant, ONNX opset-17 allowed ops, param/MAC counts).

## S52 launch (2026-10-05)
- Arms: `S52-PLDB-CONT` (PLDB at D2/D1, hidden 160/64, +50,888 params) and `S52-CTRL-CONT` (no new module), registered in
  src/train/train.py; configs configs/train/s52_{pldb,ctrl}_cont.yaml; code src/models/phase_locked_decoder.py + `pldb_stages` /
  `pldb_hidden` in src/models/student_v3.py (default off); tests tests/test_pldb.py (3 pass).
- Both continue S48-ENCKD's final 90k EMA weights (weights_stable/students/S48-ENCKD_90k[_pldb_init].pth; PLDB init verified max|diff| = 0.0
  vs S48) for 30k iterations, S43 continuation recipe (lr 2e-4, warmup 500, cosine to 1e-6), S48's full loss.
- Host: aberdeen GPU 0 (Quadro RTX 6000), BOTH arms on the same GPU, fp32, batch 4 x accum 8 (= 32). The GPU is shared with Nuwan's SAM2
  fine-tuning, so wall time is long; compare the arms only with each other. Code copy: aberdeen /home/nuwan/workspace/Achintha/fyp-s52
  (s52_src_commit.txt + s52_src_uncommitted.patch record the exact source).
