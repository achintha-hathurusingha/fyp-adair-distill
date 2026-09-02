# The Decoder Frequency-Mining Gate (DFMG) — novelty, derivation, and lit review
### 2026-09-03. The frequency-mining block placed between decoder stages, and the first-principles result it is built on.

## Part A — Fresh literature review (positioning)

Frequency-domain restoration splits into two lineages, and both have a blocker for our target:

| line | mechanism | why it does not deploy |
|---|---|---|
| **AdaIR / AFLB** (ICLR'25, arXiv:2403.14614) | frequency mining + bidirectional modulation via `torch.fft`, inside MDTA-attention transformer blocks | `aten::fft_fft2` unsupported on every NPU backend (F7); MDTA → MatMul/Softmax UNKNOWN |
| **SFNet / FSNet** (ICLR'23; TPAMI'24, arXiv:2407.08950) | FFT-free "frequency selection": per-pixel *dynamic* kernels predicted from pooled features, applied via `F.unfold`, recombined by channel attention | `unfold` → 19 export op types (`Shape/Range/Gather/ConstantOfShape/Slice/Transpose`), dynamic-shape → NPU CPU fallback |

2025 adds a distillation-for-edge wave — QDR / Decoder-Free Distillation (INT8, Jetson, 96.5% FP32 recovery), DisasterKD (frequency-guided *cross-decoder* KD), Transformer→SSM edge distillation — confirming the *decoder + frequency + distillation + edge* quadrant is active, but none of it produces an **NPU-static frequency-mining block**. That is the gap.

**Positioning:** DFMG occupies the same functional slot as SFNet/FSNet (frequency selection between decoder stages) and targets AdaIR's behaviour (mine + modulate informative subbands per input), but is the first constructed to survive INT8 NPU export — 6 static op types, no FFT, no unfold, no attention. Prior art gives the *goal*; the derivation below gives a deployable *route* to it.

## Part B — The mathematical foundation (derived and verified, not cited)

**Question.** How can a plain spatial network emit a genuine *frequency* signal with no FFT?

**Answer — Plancherel's theorem, per band.** Let `1_b` be the indicator of frequency band *b* and `g_b = IFFT(1_b)` its band-pass filter. The power of image `x` in band *b* is

> **`P_b(x) = (1/N) Σ_{f∈b} |X(f)|² = mean_pixels[ (g_b * x)² ]`**  … (∗)

The right side is **depthwise convolution → elementwise square → global-average-pool** — three ops a normal NN already has, none an FFT. So `conv → square → pool` *is* a per-band spectral-power estimator: a frequency signal produced by a spatial network.

**Verified, not asserted** (`scripts/plancherel_verify.py`):
- identity (∗) holds to **1.97e-16** for the ideal `g_b`;
- a **finite, deployable k×k conv** approximates band power at **correlation 0.86–0.997** across images (near-exact on high-frequency bands, improving with k), and because the conv is *learnable*, training refines it past the ideal truncation.

**Everything the FFT literature does then becomes spatial:**
- **frequency mining** (accentuate informative subbands per input) → gate each band by a function of the powers, `α_b = σ(MLP(P_1..P_B))`;
- **the Degradation Frequency Curve** (S2.1) → `P_b(residual)/P_b(degraded)`, same `conv→square→pool`, **no teacher, no FFT**;
- **frequency modulation** (bidirectional low↔high) → the cross-band weights of a grouped 1×1 that merges the gated bands.

This is the novelty's spine: not "another frequency block," but the observation that **a convolutional network is already a frequency analyzer by Plancherel, and the entire mining/modulation/DFC apparatus can be rebuilt on that identity in NPU-static ops.**

## Part C — The block

```
DFMG(x):  bands = bank(x)                    # static oriented depthwise bank, C→B·C
          power = pool(bands · bands)         # (∗): the band-power spectrum  ← frequency signal
          α     = σ(excite(relu(squeeze(power))))   # mine gains FROM the spectrum
          y     = out( merge(bands · α) )     # modulate + merge (grouped 1×1)
          return x + y                        # residual
```

- **Bank** initialised as separable-**oriented** band-pass filters — the 98.3% degradation-ID geometry (`dfc_geom.py`) — and being static+linear it **reparameterizes to one k×k conv at deploy** (S3.2).
- **The gate reads the power spectrum the block itself computes**, not raw pooled features — the direct implementation of (∗).
- **`dfc_head`** (training-only, dropped at eval/export) predicts the per-band curve for the DFC auxiliary loss.

**Gate-G1 (measured, `scripts/dfmg_gate_g1.py`):** ops = `Conv, GlobalAveragePool, Mul, Relu, Sigmoid, Add` — **ALL SUPPORTED, zero UNKNOWN/CAUTION on qnn/tflite/tensorrt.** Cost: **22,184 params for two gates at the highest-res decoder stages (+0.30%** of the 7.45M student).

**Placement:** the two highest-resolution decoder stages (channels 32, 16), matching the oriented-streak gates — rain/texture structure is only resolvable there. Wired into `StudentV3` behind `use_decoder_freq_mining` (default **off**; default arch verified byte-identical at shape-sig `4fecbd47ff1e38cd`).

## Part D — Why this is defensibly novel

Against the three closest things:
1. **vs AdaIR AFLB** — same mine+modulate behaviour, but the "spectrum" is band power by (∗), so no FFT and no attention: it *deploys*.
2. **vs SFNet/FSNet** — same decoder-frequency-selection slot, but adaptivity is restricted to **B per-band scalar gains over a static bank** (not per-pixel dynamic kernels), giving the same expressiveness class in **6 op types instead of 19**, with no dynamic-shape fallback.
3. **vs our own S0.4** (which measured a *global, radial, input-space* band gate at ≈0) — DFMG is **decoder-feature placed, oriented-band, gated on the computed power spectrum, and DFC-supervised**. The DFC supervision is the mechanism intended to let a *trained* predictor reach the per-image band-gain **oracle** (S0.4b: +0.51 dB held out) that end-to-end PSNR training alone did not.

**Honest scope.** S0.4 showed the *unsupervised, global* version carries no signal on our corpora. DFMG changes four things at once (placement, geometry, power-spectrum gating, DFC supervision); whether that clears the oracle in a *trained* network is the open experiment this block exists to run — pre-registered against the derain reproducibility floor, not assumed from the derivation.

## Part E — Training recipe & how to run

- Arm `B0V3-DFMG` = `b0v3` + `use_decoder_freq_mining: true` (config `configs/train/b0v3_dfmg.yaml`).
- Loss = Charbonnier + `λ · DFC-aux` (the block's `pop_dfc()` prediction vs the spatially-computed DFC target); start `λ=0` (pure end-to-end) as the control, then `λ>0` as the treatment — a clean ablation of whether the *supervision*, not just the block, is what helps.
- Control = `b0v3` (same arch, DFMG off) — already trained, 3 seeds landing (S4.2), so the comparison needs no new control.

**Scripts/data:** `src/models/decoder_freq_mining.py`, `scripts/plancherel_verify.py`, `scripts/dfmg_gate_g1.py`.
