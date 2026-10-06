# FOLD-Net (FL-V3 macro architecture) — Field-Over-Layer Decomposition network

*Agent B (architecture), 2026-09-29. Files: `arch.py` (model), `arch_targets.py` (per-path targets + losses),
`test_arch.py` (15 CPU tests, pass), `arch_export.py` / `arch_profile.py` (ONNX + AI Hub), `arch_diag*.py` + `arch_diag.json`
+ `arch_targets_check.json` (diagnostics), `device_arch_*.json` (INT8 S24). Block = Agent A's `HaarShrinkBlock` (block.py),
pluggable via `block_factory(c, level)` (`block="naf"` = S11 NAFBlock policy, `"bg"` = FL-V2 BGBlock).*
Tags: **[M]** measured here, **[R]** from repo reports, **[H]** hypothesis (not tested).

---------------------------------------------------------------------------------------------------------------------
## 1 Diagnosis: why FL-V2 lags arm B (S11-FL), and why arm B loses dehaze

### 1.1 Matched-iteration record [R]
| val PSNR dn / dr / dh | 6k | 12k | 18k | 24k |
|---|---|---|---|---|
| S11-W24-KD s0 | 29.55 / 30.57 / 27.31 | 30.29 / 32.91 / 27.96 | 30.53 / 33.90 / 28.60 | 30.66 / 34.65 / 28.63 |
| S11-FL (arm B) | 29.71 / 30.95 / 26.84 | 30.55 / 33.86 / 27.86 | 30.74 / 34.83 / 28.28 | 30.84 / 35.38 / 28.11 |
| B − S11 | +0.16 / +0.38 / −0.47 | +0.26 / +0.95 / −0.09 | +0.21 / +0.93 / **−0.32** | +0.19 / +0.73 / **−0.52** |
| FL-V2 (stopped at 6k) | 29.16 / 30.80 / 25.61 | | | |

The head's derain/denoise gain is stable; **the dehaze deficit of arm B grows with training** (−0.09 → −0.52 dB). So "the
head is neutral on dehaze" is wrong past 12k: the field path is the problem in *both* FL nets, FL-V2 just starts lower.

### 1.2 Path usage (CPU, 12 imgs/task, 256² crops; `arch_diag_paths.py`) [M]
| | haze full / field-only / layer-only | haze a mean / p99 / max | rain full / field-only / layer-only | rain a mean | noise full / field-only / layer-only | noise a mean |
|---|---|---|---|---|---|---|
| FL-V2 6k | 26.52 / 26.59 / 20.13 | 1.34 / 1.75 / 2.74 | 28.47 / **25.72** / 28.42 (input 26.27) | 0.945 | 28.19 / 22.27 / 27.66 | **0.785** |
| S11-FL 9k | 29.08 / 28.96 / 20.14 | 1.24 / 1.56 / 2.01 | 30.25 / 26.31 / 28.94 | 0.964 | 29.12 / 21.69 / 28.49 | 0.858 |
| Alg.1-lite target (GT as J_T, 24 imgs) | field-only **40.83** | 1.34 / 2.25 / p99 max 3.20 | | **0.989** | | **1.002** |

1. **Decomposition is physical in both nets**: haze is carried by the field alone (field-only ≈ full; layer-only = input).
2. **Gain range is NOT the binding constraint** (answers "a_max ≥ 2.5 needed"): the consistent target gain on SOTS has
   p99 2.25 (worst image p99 3.20); FL-V2 already reaches a mean equal to the target mean (1.34) and max 2.74 at 6k, z never
   saturates (FL-V1: 0 %). FL-V2's haze field is at the *right gain* and still 14 dB below the target field → the error is
   elsewhere (1.3). a_max = 4 suffices for SOTS; a_max = 8 is kept for headroom, 16 for LOL (to be measured, §5).
3. **Cross-talk = field shrinkage (P3 take-over)**: on noise the consistent target is a ≈ 1.00 but FL-V2 learns 0.785
   (B 0.858); on rain FL-V2's field alone is *worse than the input* (25.72 < 26.27). The field is doing Wiener shrinkage
   for a layer path that is not yet good enough — the gain-vs-layer fibre of THEORY Th.1(ii).

### 1.3 Where the field's error is: global, per-image, per-channel [M, R]
Oracle corrections of the network OUTPUT on haze (GT used only to measure error structure; `arch_diag_blg.py`):
| haze output | raw | + per-image per-channel DC | + per-channel global affine | + 1/16-grid smooth offset |
|---|---|---|---|---|
| FL-V2 6k | 26.52 | 30.84 (+4.3) | 33.12 (+6.6) | 40.27 |
| S11-FL 9k | 29.08 | 33.97 (+4.9) | 36.62 (+7.5) | 42.34 |
| S11 90k (reports/dehazediag_affine.json, all 424) | 30.37 | 32.66 (+2.3) | 33.44 (+3.1) | lf32 frac of error 0.85 |

**The dominant dehaze error of every student is a per-image global photometric error (airlight / exposure level per
channel)**, not halos, not resolution: 85 % of S11's final dehaze error lives above 32 px (dehazediag_lowfreq); the 1/16
field grid captures it (oracle r16_grid 41.15 dB vs r8 43.40: going to 1/8 buys ≤ 2 dB of a bound we are 12 dB below).
Field-only error near edges vs flat is only 0.3–0.6 dB worse (`field_gap_hi`), so the K = 4 depth-edge bank is not what
is missing. The FL heads estimate the global level only through a GAP·1×1 added to 96 trunk channels (FL-V1/V2/B).

### 1.4 FL-V2 vs arm B: what differs (identical head)
| | FL-V2 | arm B | evidence |
|---|---|---|---|
| params / share in 1/16 middle | 14.64 M / 74 % | 16.80 M / 75 % | [M] same allocation → **allocation is not the cause** |
| body block | BGBlock (LN ≥ 1/4) | NAFBlock (S11 norms) | |
| haze prior / global context | none | DCP at stem, StripPool at mid + D0 | S11 design note: DCP+strip = S11's dehaze fix |
| rain op | none | OrientedStreakGate D2, D3 | +0.385 dB derain (S0.1) [R] |
| field trunk | 2 BGBlock (LN) | 2 BGBlock (norm-free) | B clamp engagement 30 % vs S11 0.1 %; the only norms with measurable at-bound outputs are the field-trunk ones [M: f_blocks 0.2–0.5 % at ±8, pre-max 16] |
Matched 6k: FL-V2 − B = −0.55 / −0.15 / −1.23. Same head, same field trunk, dehaze −1.23: the field's *input features*
(no haze prior, no global operator in the body) explain the gap best **[H, confounded with block; ablation A3 separates]**.
Within B the field trunk is under-provisioned (0.17 M = 1.0 % of params, norm-free, clamping) for a path that carries
**100 % of the dehaze output** — consistent with B's growing dehaze deficit **[H]**.

### 1.5 NPU cost of the FL-V1 head at 1088×1920 [M, R]
Full-res nodes outside the blocks (shape-inferred ONNX): FL-V0 17 ops (3 Resize), **FL-V1 72 ops (9 Resize, 16 Mul,
15 Add, 12 Sub, 12 Relu)** — the K = 4 tent bank (4 × [tent 5 ops + 2 Resize + 2 Mul + 2 Add]) + the separately upsampled μ
and projector. Memory-bound 3-channel full-res elementwise ops explain FL-V1 − FL-V0 = +59.6 ms at 1080p (+1.9 ms at 256²).

---------------------------------------------------------------------------------------------------------------------
## 2 FOLD-Net

### 2.1 Diagram (same terms as fl_v2_architecture.png)
```
Input I (3×H×W) ─┬─ Conv3×3→24 ─ E0 2×blk (24,H) ─ E1 2×blk (48,H/2) ─ E2 4×blk (96,H/4) ─ E3 8×blk (192,H/8) ─ Middle 11×blk (384,H/16)
                 │                    │skip            │skip              │skip ──AvgPool4──┐   │skip ──AvgPool2──┐          │
                 │  LAYER PATH:  D0 2×blk(24,H)+Streak ← D1 2×blk(48)+Streak ← D2 2×blk(96) ← D3 2×blk(192) ←──(1×1+PS2)─┤
                 │     L = Clip(Conv3×3(D0), ±1);  Y = S⁻¹·AvgPool16(L)  (1/16)                                          │
                 ├─ physical node stats (1/16): thumb = AvgPool16(I); dark = 1 − MaxPool16(1 − min_c I)                  │
                 │  FIELD PATH (1/16, own params): f = 1×1([middle, AvgPool2(E3), AvgPool4(E2), thumb, dark]) → 160 ch   │
                 │     → 3×blk(160, level 4) → StripPool gate → global token γ = MLP([GAP f, GMP f]); f += γ
                 │     local heads (zero-init): z_k, d_k (k = 0,1);  global head (zero-init): (z_g, d_g) per image & channel
                 │     A_k = (1 + Clip(z_k+z_g)/16)^16 ∈ [1/4, 8];  D_k = 2σ(d_k+d_g) − 1
                 └─ PACKED COMPOSE: ONE Resize×16 of [A0−1, A1−A0, thumb+D0, D1−D0, thumb−Y] (15 ch);  g = Clip(1×1(I), 0, 1)
                      e = (a−1) = e0 + g·Δa;  m = μ+d = m0 + g·Δd;  X = I − L − q  (= I − P_hi L − μ);  Ĵ = m + X + e⊙X
```
### 2.2 Equations
$\hat J=\mu+\bar d+\bar a\odot(I-P_{hi}\hat L-\mu)$, $\mu=UDI$, $P_{hi}=\mathrm{Id}-US^{-1}D$ (exact, THEORY L2),
$\bar a=\sum_k w_k(g)\,U E_4(z_k+z_g)$, $\bar d=\sum_k w_k(g)\,U\,d_{\max}(2\sigma(d_k+d_g)-1)$, $w_0=1-g,\ w_1=g$ (linear
B-spline bank, K = 2: convex, so $\bar a\in[a_{\min},a_{\max}]$, $|\bar d|\le d_{\max}$). Every coarse term is linear before
the Resize, so the packed form equals the reference compose exactly (test `test_pivot_compose_matches_reference`).
Identity at init: $z=d=\hat L=0\Rightarrow\hat J=I$ (max err 6e-8, all blocks).

### 2.3 What is new at the macro level, and why (each maps to a diagnosis)
1. **Global-local field factorisation** (1.3): per-image $(z_g,d_g)$ from a GAP+GMP token is an additive, zero-init
   path for the dominant error mode (+4.3…+7.5 dB of oracle headroom). Physically: airlight $A$, exposure gain (LOL),
   colour cast / illuminant (composites) are image-global; transmission is local. Static: GAP/MaxPool only.
2. **Field trunk with its own capacity and physics inputs** (1.4): 0.78 M params (4.8 % vs 1.0 %) moved from the middle
   (12 → 11 blocks), LN-normed blocks, multi-scale readout (E2, E3, middle) and the **node-level dark channel** (He's 15×15
   patch min ≈ our 16×16 block, computed by one stride-16 MaxPool — cheaper than S11's full-res DCP stem) + strip pooling
   (haze density ∝ depth, strongly row-structured). The haze prior feeds only the path that uses it.
3. **Band-limited gain gradient (BLG)** (1.2-3): training-only straight-through split
   $\hat J=m+X+e\odot G_\sigma X+\mathrm{sg}(e)\odot(X-G_\sigma X)$ — forward value identical (test), removed at export; the
   gain sees $\partial\ell/\partial a=(G_\sigma X)\odot r$. **[M] at identity init (where the take-over starts)** on noise the
   mean shrinkage push on the node gain drops **47×** (+0.093 → +0.002, ×1e-3 units), rain 2× (0.013 → 0.007), while the
   haze gain gradient keeps 81 % of its norm at cosine 0.95. At a trained B checkpoint the effect is smaller (norm ×0.68
   noise vs ×0.81 haze) — BLG prevents the take-over, it does not undo it.
4. **Packed compose** (1.5): 36 non-block full-res ops, one Resize, vs 72 / 9 in FL-V1; gain carried as $a-1$ so $a=1$ is
   exactly representable in symmetric INT8 (THEORY §4 remedy 1).
5. **Paths with disjoint parameters after the shared encoder** (THEORY P6 assumption): field trunk / layer decoder.

### 2.4 Params [M] (`param_breakdown`, Haar block)
stem 0.001 M · encoder 2.913 · middle 11.678 · layer path 1.140 · field path 0.785 · **total 16.517 M** (S11 16.632;
NAF-block variant 16.19 M). Budget-neutral: −1 middle block, +0.61 M field trunk, −DCP stem, −2 strip gates in the body.

### 2.5 Static graph / ONNX [M] (opset 17; `arch_ops_haar_*.json`)
256² and 1088×1920: 1962 nodes, identical graph. Macro/head ops only: Conv, Add, Sub, Mul, Clip, Relu, Sigmoid, Concat,
Split, Slice (static), AveragePool, MaxPool, GlobalAveragePool, ReduceMean (strip pool, as in S11), DepthToSpace, one
Resize — **zero forbidden ops outside the blocks** (tested). Inside the blocks: 68 × (Pow, Sqrt, Div) + ReduceMean =
LayerNorm2d at levels ≥ 1 (Agent A's S11 norm policy; S11 deploys with the same pattern at 0 fallback) and Abs (Haar gate).

### 2.6 On device (INT8 w8a8, Galaxy S24, AI Hub; random weights; `device_arch_*.json`) [M]
**Runtime caveat (important).** `submit_and_profile` with empty compile options compiles for the **TFLite runtime**
(finding shared with Agent A, `device_block_hsb_tflite.json`); S11's deployed 4.84 ms used `--target_runtime
qnn_context_binary` (scripts/npu_bench_s11.py). FL-V0/V1 (3.52 / 5.40 ms) were profiled with the TFLite default too, so the
STATE comparison "FL-V1 slower than S11" was cross-runtime. The numbers below are TFLite-runtime and **cannot be compared
with 4.84 ms**; they are comparable with each other, with FL-V0/V1 and with Agent A's HSB body.
| model (TFLite runtime, INT8, 0 fallback in all) | 256² | 1088×1920 |
|---|---|---|
| FOLD-Net, Haar block (16.52 M, 2211 NPU layers) | 21.01 ms | 811.3 ms (38.6× for 31.9× pixels) |
| FOLD-Net, NAF block (S11 block + norms, 16.19 M, 1948 layers) | 19.99 ms | — |
| Agent A HaarUNet body + direct head (16.79 M, 1967 layers) | 17.75 ms | — |
| FL-V1 / FL-V0 | 5.40 / 3.52 ms | 193.8 / 134.2 ms |
| S11 (same pipeline) | not run | compile FAILED (QuantizeLinear with empty input, job jgddk1ozg) |
Per-layer attribution of the FOLD-Haar 256² profile (sum of layer times, `execution_detail`): **LayerNorm pieces dominate —
POW 36.6 %, DIV 6.7 %, SQRT 6.3 %, SUB 6.9 %, MEAN 2.3 % (68 LNs, each POW ≈ 1.5 ms of summed time independent of
resolution)**, QUANTIZE 14.2 %, CONV 3.3 %, the full-res 16×16 dark-channel MaxPool 2.6 % (now replaced by two 4×4 pools,
same value), the single packed Resize 0.6 %. At 1088×1920 the shares are the same (POW 36.6 %, QUANTIZE 13.5 %, LN pieces ≈ 60 %); the
16×16 MaxPool is 62 ms of 2463 ms summed (≈ 20 ms wall, pro rata) and the packed Resize 15 ms summed (≈ 5 ms wall). So on this runtime the cost is the LN policy (block + field trunk), not the
field+layer head; FOLD-NAF at 20 ms vs S11's (QNN) 4.84 ms is a runtime artefact until re-profiled on QNN.
**Required next profile (not run — my 3-profile budget is spent):**
`COMPILE_OPTS="--target_runtime qnn_dlc" python reports/field_layer/v3/arch_profile.py 256 256 fold-naf` (and fold-haar),
against Agent A's S11 control on the same options (`block_profile_s11.py`). Pass: ≤ S11 on the same runtime.
Note: Agent A's qnn_dlc S11 control (`device_block_s11_control.json`) also returned no latency (latency_ms null, no error
captured) and my S11 1080p compile failed — the QNN comparison path must be repaired first (check the job pages; the
helper does not surface compile/profile failures).

---------------------------------------------------------------------------------------------------------------------
## 3 Training recipe (changes vs S11-W24-KD; everything else identical: data, 90k cosine, AdamW 1e-3, batch 16×2, EMA,
GT Charbonnier + response KD (AdaIR) w 1.0 + bottleneck feature KD 0.01 on `middle_blks` (384 ch at 1/16, same adapter)
+ wavelet-subband loss on derain)
| change | what | cost |
|---|---|---|
| per-path targets (THEORY Alg. 1-lite, `arch_targets.fl_targets`) | closed-form nodewise Frisch-bracket gain + pivot completion from the teacher output already computed for KD | ≈ 10 pool/conv ops + 1 Div per px; 4.8 ms / 256² image on CPU, negligible on GPU |
| per-path losses `per_path_losses` | $\ell_F=\rho(\mu+d+a(I-L^*-\mu)-J_T)$, $\ell_L=\rho(\mu+d^*+a^*(I-\hat L-\mu)-J_T)$ (P6a: zero cross-path gradient), weight 0.5 → 0 linearly by 20k | 2 extra Charbonnier terms |
| BLG | in `FOLDNet.forward` when `training` (σ = 2) | 1 separable 13-tap depthwise conv on 3 ch |
| none removed | response KD stays the target of record (Theorem 2: common minimiser, no conflict) | |
Target check [M] (`arch_targets_check.json`, GT as teacher proxy, 24 imgs/task): recomposition with the *projected*
layer target 65.5 / 67.9 / 74.6 dB (haze / rain / noise) — the lite completion is consistent to far below 8-bit precision;
low-pass energy removed from $L^*$ ≤ 0.5 %; field-only target 40.83 dB on haze (oracle 41.15); target gain 1.00 on noise,
0.99 on rain, i.e. the target explicitly forbids the shrinkage both FL nets learned. Trainer integration (not done — src/
is out of my scope): call `fl_targets(x_pad, teacher_out_pad)` per batch, `per_path_losses(model.paths, ...)`.

---------------------------------------------------------------------------------------------------------------------
## 4 Novelty (vs. prior art named in STATE; no new literature search was done here)
- **AdaIR / PromptIR / MoCE-IR / DAR-Net**: black-box residual heads with frequency/prompt/expert conditioning; FOLD emits
  *physical operator values* (a, d, L) and has no prompt, routing or expert — degradation is expressed only by the values.
- **MIRAGE(-T)** (key baseline, efficient AiO): black-box output, A100 timing only. FOLD's claim is a measured INT8 phone-NPU
  Pareto point (256² and 1080p) with an interpretable decomposition; must be compiled INT8 and compared (open).
- **FReSH-IR** (edge AiO weather): device/latency still unchecked (STATE) — only threat to "first measured NPU AiO".
- **Dehazing field nets** (4KDehazing CVPR'21 bilateral-affine, LiBrA-Net, DehazeFormer's $J=K\odot I-B+I$ head,
  dark-channel / AOD-Net-style $K(x)$ nets) and **Retinex nets** (illumination × reflectance for LOL): single-degradation,
  a field *without* a projected additive layer; none addresses the gain-vs-layer non-identifiability. FOLD adds (i) the
  exact $P_{hi}$ projector + consistent teacher-forced per-path targets (identifiability by construction, Th. 1-2),
  (ii) BLG, a zero-inference-cost gradient split that makes the field blind to layer-correlated shrinkage incentives,
  (iii) global-local field factorisation, (iv) one static graph for noise/rain/haze/low-light/snow/composites.
- **OPIR** writes $I=H_tJ+b_t$ but task-conditioned; OneRestore/CDD-11 is a formation-model *dataset*, black-box net.

## 5 Generalisation (d) — design reading, all [H] until trained
| degradation | field (a, d) | layer $P_{hi}\hat L$ | FOLD component that serves it |
|---|---|---|---|
| haze | $1/t$, airlight | 0 | local field + dark-channel stat + global token (A) |
| low light (LOL) | exposure gain 3–10× (global) + local tone | amplified noise (denoise-then-gain order is built in: $a\odot(I-\hat L)$) | global $z_g$; **a_max must be set from Alg.1-lite on LOL-train p99.5** (E4 range up to 16 at z_max 3.03; INT8 step on $a-1$ then 0.12 → keep compose in A16) |
| snow | veil $1/(1-\alpha_{lo})$ | flakes $\alpha_{hi}(S-J)$ | field + layer; opaque flakes need inpainting (layer U-Net RF) |
| blur (GoPro) | ≈ (1, 0) | deconvolution residual | layer U-Net only — FOLD adds nothing for blur; risk that the Haar block's RF is short |
| composite (CDD-11) | product of gains, per-image airlight offset absorbed by the pivot | sum of layers | superposition is exact for smooth gain/veil ∘ additive layer (THEORY table) → **zero-shot test**: train on the 4 singles, test composites |

## 6 Pre-registered proxy experiment (launch later; not launched)
**FOLD-V3-P**: `FOLDNet(block="haar")` defaults, S11-W24-KD recipe + §3 changes, seed 0, 90k cosine schedule, **stop at 30k**,
val every 3k (leak-free BSD68 / Rain100L / SOTS-clean). Comparators at matched iteration: S11-W24-KD s0 (18k 30.53 / 33.90 /
28.60; 30k 30.75 / 35.13 / 28.88) and arm B S11-FL (18k 30.74 / 34.83 / 28.28).
- **Pass (30k)**: dn ≥ 30.85 (S11 + 0.10), dr ≥ 35.63 (+0.50), **dh ≥ 29.18 (+0.30)**, mean ≥ S11 + 0.30; and dh ≥ S11-FL(30k) + 0.5.
- **Kill (18k)**: dh < 28.10 (S11 − 0.5) or any task < S11 − 0.3.
- **Mechanism checks (must hold, `arch_diag_paths.py`)**: haze field-only ≥ full − 0.1 dB; noise/rain a mean ∈ [0.97, 1.03];
  haze output + per-image DC oracle gain ≤ +2.0 dB (vs +4.9 in B); clamp engagement ≤ 1 %.
- **Deploy check**: INT8 S24 ≤ 4.84 ms @256² and ≤ S11 @1088×1920, 0 fallback; INT8 PSNR drop ≤ S11's (0.63 / 0.74 / 0.36).
- Caveat: S11 seeds differ by 0.56 dB on dehaze at 90k (s0 30.37, s1/s2 29.81); s0 is the strongest comparator; a paper
  claim needs ≥ 2 seeds.

## 7 Ablation arms (paper; each one variable, 30k proxy then 90k for survivors)
A0 S11 (direct head) · A1 S11-FL (arm B) · **A2 FOLD** · A3 FOLD with NAF block (block vs macro) · A4 FOLD body + direct
head (is the decomposition worth it at equal body) · A5 −global token · A6 −BLG · A7 −per-path targets · A8 −readout/−dark
stat (bottleneck-only field) · A9 K = 1 · A10 −$P_{hi}$ (unprojected layer: identifiability) · A11 CDD-11 singles→composites
zero-shot vs A0 at equal latency · plus INT8-on-device PSNR for A0/A2 and the MIRAGE-T INT8 compile.

## 8 Open risks
1. Every quality claim is untrained [H]; the global token and BLG are motivated by oracle/gradient diagnostics, not by a
   training result. 2. Block confound: A2 vs A1 changes block and macro together — A3/A4 are required. 3. BLG's effect at
   trained checkpoints is modest (×0.68 vs ×0.81); if the take-over is driven by a weak layer path, per-path targets are the
   stronger lever. 4. Global token uses GMP (exported as MaxPool with full kernel): placement verified only via the profile
   below; per-image global statistics make tiling need the thumbnail rule (THEORY P5). 5. INT8: a ∈ [1/4, 8] after the
   Resize has step 0.055 on $a-1$ (symmetric, |a−1| ≤ 7); banding in skies needs the A16 compose (not profiled). 6. LOL gain range unmeasured;
   blur gets no dedicated mechanism. 7. The 256² profile predates the $(a-1)$ packing (one extra full-res Add in the final graph).
