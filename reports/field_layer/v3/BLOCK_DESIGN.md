# FL-V3 building block: HaarShrinkBlock (HSB). Agent A, 2026-09-29

Files (all in `reports/field_layer/v3/`): `block.py` (block, `HaarUNet` skeleton, `drop_in_body`), `test_block.py` (16 pass),
`block_proxy.py` (CPU learning-speed proxy) + `block_proxy_*.json` + `block_proxy_summary.{py,json}`, `block_ckpt_diag.{py,json}`
(trained-checkpoint diagnosis), `block_static.{py,json}` (scale test, ONNX op histogram, params per stage),
`block_profile.py` / `device_block_*.json` (INT8 Galaxy S24).
Evidence labels: **[M]** = measured here, **[H]** = hypothesis, not yet tested.

## 1. Diagnosis: why BGBlock under-performs the StudentV3 NAFBlock

**Op graphs.** NAFBlock (S11): `n=N(x); t=DW3(1x1_{c→2c} n); y=conv3(SCA(a⊙b)·(a⊙b))`, where `[a,b]=split(t)`, then FFN `conv5(p⊙q)`.
It has two **bilinear, non-saturating** products (SimpleGate), a global channel term (SCA), and DW on 2c channels.
Norms: affine+clip8 at full res and **LayerNorm at 1/2 and below**. BGBlock (FL-V1/V2): `DW7(v n)⊙σ(g n)` and `fa z⊙σ(fg z)`.
Every product has one **sigmoid** factor, the gate is pointwise with no spatial input, there is no global term, and
affine+clip8 is used at **full and 1/2 res** (FL-V2 has LN only from 1/4). Params per block are about the same:
NAF ≈ 7c²+26c, BG ≈ 6c²+49c. FL-V2 was capacity-matched (14.64 M) and still lost, so capacity does not explain it.

**Controlled one-factor proxy [M]** (`block_proxy.py`: w16 3-level U-Net with 10 blocks, joint denoise σ25 + Rain100L, 64² patches,
3k it, AdamW 1e-3 cosine, L1, same seed, data and schedule for every arm; eval on 32 BSD68 and 32 Rain100L-test 128² crops; 1 seed).
PSNR is dn/dr, and Δ is relative to NAF at the same iteration:

| arm | params | @1k Δ | @3k dn / dr | @3k Δ |
|---|---|---|---|---|
| NAF (S11 block + norms) | 125.2k | 0 / 0 | 28.81 / 31.62 | 0 / 0 |
| BG (FL-V2 block + norms) | 121.2k | −1.02 / −1.54 | 28.12 / 29.93 | **−0.69 / −1.69** |
| BG + LN at 1/2 (S11 norms) | 121.2k | −0.27 / −0.70 | 28.68 / 31.15 | −0.12 / −0.47 |
| BG, sigmoids → bilinear | 121.2k | −0.62 / −0.95 | 28.52 / 30.68 | −0.28 / −0.94 |
| BG + SCA | 134.8k | −1.08 / −1.55 | 28.11 / 29.71 | −0.69 / −1.91 |
| NAF with sigmoid-bounded gates | 125.2k | −0.40 / −0.58 | 28.67 / 31.12 | −0.13 / −0.51 |

The proxy reproduces the full-scale gap (BG behind NAF, derain behind most). Two factors explain it, and both are measured:
1. **Norm placement.** Affine+clip at 1/2 res instead of LayerNorm gives **+0.57 / +1.22 dB** back when fixed.
   This is the largest factor, and it matches FL-V1's 8 → 52 % clamp engagement.
2. **Saturating sigmoid gates.** Replacing them with bilinear products gives +0.41 / +0.75. Adding sigmoid bounding to the
   NAFBlock costs it −0.13 / −0.51. In the trained **FL-V2 6k checkpoint [M]** (`block_ckpt_diag.json`), **66 % of the
   middle-block gates are saturated** (σ<.02 or >.98), and mean σ′ is 16 % of its maximum. In E3 the figures are 16 % and 48 %.
   So the bottleneck, which holds 10.9 M of 14.6 M params and feeds the field head, learns through nearly dead gates.
   This fits FL-V2's dehaze deficit (−1.70), but that link is **[H]**. FL-V2's full-res encoder also barely updates the
   stream (‖Δ‖/‖x‖ 0.02–0.06, vs S11 0.18–0.49). That comparison is confounded, because S11 exists only at 90k.
3. Global channel attention (SCA) adds nothing in this proxy (−0.0 / −0.2), and neither does the DW width. **[M]; small images,
   so the global term is under-tested [H].**

The linear-growth "stability by bounding every factor" (THEORY / FL-V1 rationale) is real but costs learnability. The
scale test gives BG a constant branch gain for input ×1/10/100. That stability is bought with saturation.

## 2. Design

Mixer (per block, level l). Fixed orthonormal Haar analysis 𝓗 (stride-2 depthwise 2×2, 4 bands per channel) and synthesis 𝓗ᵀ
(grouped 1×1 + DepthToSpace):

  n = N_l(x)   (N_0 = affine + clip8; N_{l≥1} = LayerNorm2d, the S11 policy)
  V = DW3_band( 𝓗 W_a n )                    each subband has its own 3×3 kernel at 1/2 res, so RF ≈ 8×8 per block at 2× fewer spatial ops
  π = E |V| + G·W_g GAP(n)                    E: grouped 1×1 across the 4 bands of the same channel (parent/child energy)
  Y = s(π) ⊙ V,   s = σ (sigmoid gate, ×2 folded into 𝓗ᵀ)   or   s = 1+π (`gate="linear"`, non-saturating)
  x ← x + β ⊙ W_o 𝓗ᵀ Y

FFN: x ← x + γ ⊙ W_2((W_p z) ⊙ (W_q z)) with z = N_l(x), hidden 4c/3, so the total is ≈ 7c² like NAF.
Zero init: β, γ, E, G_exp. The block is exactly the identity at init, and the mixer is an exact linear band filter
(`test_block.py`). Interface: `HaarShrinkBlock(c, level=0, **kw)`. kw: norm, gate, shift, energy, ffn_expand, mix_expand, k.

**Why this form.** The gain acting on a wavelet coefficient is an even function of its own and its sibling bands' magnitudes,
with a threshold shifted by a global statistic. That is the shape of Donoho soft or garrote shrinkage, Sendur–Selesnick
bivariate (parent/child) shrinkage, and the Wiener gain s²/(s²+σ²): noise is white, so it spreads equally over the bands
and sets a global floor, while rain is oriented and sparse (LH vs HL). This is the "layer" prior of I = tJ + b + L, applied
inside every block. The LL band with the global term carries the smooth, field-like part.

**Novelty (closest prior work).** (1) WTConv (Finder et al., ECCV'24): Haar DWT, depthwise convolutions on subbands, then IWT.
It is linear with no gating. HSB adds data-adaptive cross-band shrinkage and is a full restoration block.
(2) DRSN (Zhao et al., TII'20): learned soft thresholds from GAP(|x|) on raw features, channel-wise. HSB instead gates
per coefficient in a tight Haar frame, with parent/child coupling. (3) MWCNN (Liu et al., CVPRW'18) and unrolled shrinkage nets
(LISTA; MGSTNet 2023): wavelet down/up sampling as pooling, or ISTA unrolling, both without an NPU-static bounded gate
inside a U-Net block. The claim is limited: this is a *new combination* with a physical reading, not a new primitive.
Novelty was checked with 2 web searches only [H].

**Stability / INT8 [M].** Scale test (`block_static.json`: 36-block stack, random non-zero residual scales, input ×1/10/100).
Without clip or LN, NAF (affine) is non-finite at ×10, with single-block gain 0.03 → 2651. HSB (affine) is also non-finite at ×10,
because its degree-2 FFN grows the gain linearly: 0.03 → 2.05. BG stays constant. With clip8 or LN, both NAF and HSB stay
bounded (stack out/in 1.00–1.10). So HSB is **not** norm-free: the "free" variant (affine+clip at all levels) fails in the proxy
(−1.81 / −5.41). The design keeps S11's policy, with no LayerNorm at full res. The mixer output is ≤ |V| per coefficient for
σ-gating, and degree 2 in a bounded input for linear gating. The one INT8-specific risk is |V| feeding a gate; |·| keeps linear
range, where a square would double it.

**Static-graph ops [M]** (w24 [2,2,4,8]/12/[2,2,2,2], 256², opset 17, 1694 nodes): Conv 406, Add 249, Mul 216, DepthToSpace 40,
Abs 36, Sigmoid 36, GAP 36, Clip 8, plus the LayerNorm pattern (ReduceMean 128, Pow/Sqrt/Div/Sub 64). That pattern is identical in
count to the deployed S11 graph (Pow 64, Sqrt 64). There is no Gather, Shape, MatMul, Softmax, FFT, If or dynamic shape. The
`shift=True` variant adds 36 static Slice ops only. **Params [M]:** body 16.00 M vs NAF body 15.68 M (+2 %), 8.47 vs 8.42 GMAC @256².
Per stage the difference is +1.6–22 % (level 0: 5.9k vs 4.8k per block).

## 3. Results so far (proxy, same table protocol) [M]

| arm | params | @1k Δ | @3k dn / dr | @3k Δ |
|---|---|---|---|---|
| HSB (σ gate) | 139.1k | −0.06 / −0.02 | 28.70 / 31.43 | −0.10 / −0.20 |
| HSB, param-matched (ffn 1.0) | 125.7k | −0.13 / +0.18 | 28.66 / 31.42 | −0.15 / −0.21 |
| HSB + alternating Haar shift | 139.1k | −0.01 / +0.01 | 28.72 / 31.55 | −0.09 / −0.08 |
| HSB, energy = square | 139.1k | −0.02 / −0.04 | 28.72 / 31.41 | −0.09 / −0.22 |
| HSB, linear gate | 139.1k | +0.01 / −0.03 | 28.72 / 31.32 | −0.09 / −0.31 |
| HSB, linear gate, param-matched | 125.7k | +0.04 / +0.07 | 28.69 / 31.42 | −0.12 / −0.21 |
| NAF seed 1 (seed spread) | 125.2k | −0.17 / +0.01 | 28.78 / 31.74 | −0.03 / +0.12 |

(`gate_sat` in the json is meaningless for the linear gate, which is not a [0,1] gate.)

**Honest reading.** HSB learns as fast as the NAFBlock through 1k it and ends 0.1–0.2 dB behind at 3k, which is inside a
seed-level range, though at the edge: NAF seed 1 vs seed 0 differs by −0.03 / +0.12 at 3k, so the NAF mean is 28.80 / 31.68 and HSB variants sit 0.07–0.14 / 0.13–0.36 below it. The linear gate is not better than σ at 3k. It is **far** ahead of BGBlock (+0.58 / +1.50 at 3k) at equal norm policy and
similar parameters. HSB **does not beat** the NAFBlock on this proxy. Its case rests on matching NAF quality with an
interpretable band-shrinkage structure. Any quality win for the field+layer decomposition is **[H]**.

**Device [M]** (INT8 Galaxy S24, w24 skeleton, direct head, 256², 0 CPU fallback, 1967 NPU layers).
With the **TFLite runtime** (default of `submit_and_profile`) the result is **17.75 ms**. The per-op breakdown is dominated by the deep-stage LayerNorm
(Pow 40 %, Div 7 %, Sqrt 7 %, plus quantize/dequantize around it). The block's own Abs and Sigmoid are 1.6 % and 1.8 %. Agent B's same-pipeline pair
(FOLD+HSB 21.0 ms vs FOLD+NAF 20.0 ms) puts HSB at **+5 % over NAF**. **Caveat found here:** S11's 4.84 ms was compiled with
`--target_runtime qnn_context_binary` (job jgnn418jg). FL-V0/V1 and the numbers above use TFLite, so the two are not comparable.
The current client rejects `qnn_context_binary`. **HSB on `qnn_dlc`: 5.25 ms @256², 1417 NPU layers, 0 fallback** (`device_block_hsb_qnn.json`). That is plain skeleton, direct head, no field/layer head. It is **+8 % over S11's 4.84 ms**, although the runtimes are still not identical, because an S11 control on `qnn_dlc` failed at compile (S11's ONNX has Shape/Gather). **Target ≤ 4.84 ms: NOT met on this evidence.** Levers [H]: drop LN at 1/2 (costly in quality, see §1), `mix_expand`/ffn trim, fewer level-0 blocks.

## 4. Expected failure modes
- Aliasing and 2×2 block artefacts from gating decimated coefficients. Mitigation: `shift=True` on alternate blocks (cycle spinning), measured +0.12 dr.
- Sigmoid-gate saturation, the same disease as BG. Mitigation: `gate="linear"`. Track the `gate_sat` stat (`block.track=True`).
- Short RF for GoPro blur. Levels 0/1 see about 8×8 per block [H].
- Deep levels need LN. Norm-free does not work.
- Odd feature sizes pay for a Pad (never hit at 256² or 1088×1920 with a /32 bottleneck).

## 5. Pre-registered proxy experiment (GPU, launch later)
**HSB-P:** S11-W24-KD recipe and data (3-task KD, 128² patches, batch 16, AdamW 1e-3 cosine, feature KD), the `StudentV3` body with
every NAFBlock → `HaarShrinkBlock(gate="linear", shift=alternate)`, and the S11 stem/strip/streak gates kept. 30k it, seed 0.
Compare against S11-W24-KD s0 at 30k from its history.json.
**PASS** needs all of: (a) mean Δ over dn/dr/dh ≥ −0.10 dB, with no task below −0.30; (b) no non-finite steps and level-0 clamp
engagement ≤ S11's; (c) INT8 S24 latency within +10 % of the NAF body on the same runtime. **WIN** is mean Δ ≥ +0.15 dB and derain ≥ +0.2.
Cheap pre-check (CPU, already scripted): `NT=4 python block_proxy.py HSB-LIN HSB-SHIFT --seed 1`. It must stay within 0.15 dB of NAF
seeds 0/1 at 3k.
