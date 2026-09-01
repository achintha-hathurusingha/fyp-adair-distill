# Attention in the decoder instead of direct frequency mining — review + plan extension

**The question.** Frequency mining in the decoder is being done with explicit
spatial kernels (S3.1–S3.3). Could an *attention* mechanism do that job instead?

**Short answer: yes, but only the softmax-free family — and one of them (LKA) is
close to what we are already building, with a gating step added.**

Tagged **[theory]**, **[literature]**, **[measured here]**.

---

## 1. The constraint decides most of this

**[measured here]** TEST15 profiled 26 ops on a real Snapdragon 8 Elite against
curated QNN / TFLite / TensorRT tables. **MatMul, Softmax and ReduceL2 are
UNKNOWN on all three backends.** That rules out standard self-attention and
Restormer-style MDTA as *deployed* operators, regardless of quality.

**[literature]** Even where attention *is* supported, softmax is the bottleneck
on NPUs: it accounts for **up to 65% of total attention latency**, because the
dequantise → softmax → requantise detour breaks the integer dataflow that makes
NPUs fast. Mobile NPUs accelerate integer MatMul well and handle float poorly.

Research prototypes exist to fix this — LUT-based softmax, IndexSoftmax,
integer-only attention pipelines — but they are LLM-serving work that assumes
a custom runtime. **None of them survive an ONNX → QNN export**, which is the
gate this project actually has to pass.

> So the question is not "attention or not". It is **which attention has no
> softmax and no matmul.**

---

## 2. We already run softmax-free attention, and it is load-bearing

**[measured here]** NAFNet's **Simplified Channel Attention (SCA)** is already in
every decoder block of our student:

```
SCA(x) = x * Conv1x1(GlobalAvgPool(x))
```

No softmax, no matmul — `GlobalAveragePool`, `Conv`, `Mul`, all three verified
SUPPORTED in our own export gate. NAFNet's own contribution was showing this
degrades gracefully from full channel attention.

That matters for framing: **"add attention to the decoder" is not a new axis for
us — it is a question of making the attention we already have more expressive.**

---

## 3. The ladder, by NPU safety

| mechanism | core ops | NPU status | notes |
|---|---|---|---|
| **SCA** (NAFNet) | GAP, Conv1×1, Mul | ✅ verified | already deployed in our student |
| **SE-Net** (Hu'18) | GAP, FC×2, Sigmoid, Mul | ✅ equivalent | SCA is its stripped form |
| **ECA-Net** (Wang'20) | GAP, Conv1D, Sigmoid, Mul | ✅ likely | replaces FC with 1-D conv; fewer params than SE |
| **CBAM** (Woo'18) | GAP+GMP, Conv7×7, Sigmoid | ✅ likely | adds a *spatial* map; no softmax |
| **Coordinate Attention** (Hou'21) | pool along H and W, Conv, Sigmoid | ✅ likely | **this is essentially our StripPoolingGate** |
| **LKA / VAN** (Guo'22) | DWConv, dilated DWConv, Conv1×1, Mul | ✅ likely | *attention as pure convolution* — see below |
| **LSKA** (Lau'23) | cascaded 1-D H and V kernels | ✅ likely | separable form of LKA |
| **MDTA** (Restormer) | MatMul(C×C), **Softmax** | ⛔ UNKNOWN | channel-wise, so cheap in theory — but softmax blocks export |
| full self-attention | MatMul(HW×HW), Softmax | ⛔ UNKNOWN | also quadratic in resolution |

---

## 4. Large Kernel Attention is the interesting one

**[literature]** LKA (Guo et al., *Visual Attention Network*, 2022) decomposes
attention into three convolutions and a multiply:

```
attn = Conv1x1( DWConv_dilated( DWConv(x) ) )
out  = x * attn
```

A small depthwise conv captures local structure, a **dilated** depthwise conv
gives the long-range dependence that self-attention would provide, and the 1×1
mixes channels. The multiply supplies the adaptivity. VAN reports beating both
ViTs and CNNs on classification, detection and segmentation.

**Why it matters here:** this is *the same shape as our reparam block, plus a
gating multiply.* Our S3.1 block is `x + fuse(core(x))` — an additive residual.
LKA is `x * attn(x)` — multiplicative and therefore content-adaptive. Our
`OrientedStreakGate` already does `x + fuse(bands * gate(bands))`, so we have
built something in the family without naming it that way.

**[literature] LSKA** (Lau et al., 2023) then decomposes LKA's 2-D depthwise
kernel into **cascaded horizontal and vertical 1-D kernels**.

> **[measured here] That is exactly the geometry our own experiment selected.**
> With feature dimension matched at 24, separable oriented bands scored
> **98.3%** against radial 97.5% and square 93.3%, and the entire gain was on
> **rain** — the only anisotropic degradation, and now our only open gap
> (3.482 dB, vs dehaze 0.328 and denoise 0.460).

Two independent routes — our DFC geometry probe and the LSKA line — arriving at
separable 1-D kernels is the strongest signal in this review.

---

## 5. The tension that must be tested, not assumed

**[literature]** LKA's long-range term is a **dilated** depthwise convolution.
Our own frequency review found (Chen et al., CVPR 2024) that by the Fourier
scaling property, dilation `D` scales the kernel by `D` and **attenuates
high-frequency response**, with "gridding" being aliasing.

**[measured here]** Rain is our only remaining gap and is *high-frequency,
sparse and oriented*. It is also **local** — 3-10 px streaks — whereas LKA's
long-range prior comes from classification and detection, where semantic
context matters. The long-range term may be the wrong prior here regardless
of dilation, so a small-kernel variant is worth an arm of its own.

> So the canonical LKA recipe may be actively wrong for our one open task. The
> resolution is empirical: keep LKA's gating and separable structure, but test
> dilated against undilated long-range terms rather than inheriting the default.

---

## 6. Plan extension

Inserted as **S3.4**, after S3.3 reports. It reuses S3.3's infrastructure — same
placement question, same control, same export gate — so it is cheap to add.

### S3.4 · Gated (attention-style) decoder block `[ ]`

**Question.** Does making the decoder block *multiplicative* (attention) beat the
*additive* residual of S3.1, at matched parameters and matched NPU cost?

**Arms**, one variable each, all against the S3.3 control:

| arm | block | isolates |
|---|---|---|
| A | `x + fuse(core(x))` — S3.1 as built | additive baseline (already running) |
| B | `x * sigmoid(fuse(core(x)))` | **gating alone**, same core |
| C | LKA: `x * Conv1x1(DWConv_dil(DWConv(x)))` | the published recipe |
| D | C with the dilated term replaced by a second plain DWConv | **whether dilation hurts rain** |
| E | LSKA: C with cascaded 1-D H/V kernels | separable form — our geometry result |

**Success:** > +0.07 dB over the S3.3 control on **derain**, with denoise and
dehaze not regressing more than 0.07 dB. Derain is the only open gap; the other
two are closed and must be *protected*, not traded.

**Kill:** all five within noise on derain → decoder-side operators are not the
lever, and the plan moves to S1.3 (training protocol) as the remaining
explanation for the 3.482 dB.

**Gates, inherited and non-negotiable:**
- Export gate first (S0.2 style). Any UNKNOWN op = arm dropped before training.
- Byte-identity check with the block disabled, so deltas are attributable.
- **Both arms of every comparison on the same eval regime.** A control scored on
  leaked sets against a treatment on clean sets produced a phantom −3.026 dB
  "collapse" tonight; that must not recur.

**Order (B first, not C).** B changes ONE thing from A — add becomes multiply,
same core — so it answers "does nonlinearity help derain at all" cleanly. C
changes the core, the multiply *and* adds dilation simultaneously; if C wins we
cannot say which did it. Run **B -> D -> C -> E**, and stop early if B is within
noise: that would put the whole multiplicative family in doubt and save three arms.

**Cost:** 1-4 arms x ~9 h depending on where it stops.
**Depends:** S0.2 gate only. **Not** S3.3.

**Why this is the whole point, not a side-effect.**

**[measured here, S0.1b]** On **real** RainTrainL pairs the unconstrained optimal
*linear* frequency filter is worth **+0.223 dB** (25.693 -> 25.917); the
unconstrained spatial oracle reaches +0.274. The +0.848 figure quoted elsewhere
is **synthetic** rain and does not apply to the benchmark.

S3.1's block is **linear by construction** — that is exactly what makes it
mergeable into one convolution. So S3.3 is **capped at ~+0.22 dB against a
3.482 dB derain gap: at most ~6% of the only thing still open.** A clean S3.3 win
still does not close derain.

**LKA's multiply is nonlinear, so it is not bounded by that ceiling.** That is
the reason to run S3.4 — not the inference cost, which is the price. The
consequence for deployment is real but bounded: an LKA block cannot fold into a
single conv (RepVGG/RepLKNet folding needs linear branches), so it ships as
several convs instead of one. It still ships — **[measured here]** depthwise
convs run fully on NPU at k=3..11 with **zero fallback layers** on a real
Galaxy S24 (1.16 ms at k=3), `reports/npu_depthwise_kernel_sweep.json`.

**Therefore S3.4 does NOT depend on S3.3.** They are parallel branches —
capped-and-mergeable versus uncapped-and-not — and gating one behind the other
buys nothing.

---

## References

1. Guo et al. *Visual Attention Network* (LKA). 2022. arXiv:2202.09741
2. Lau et al. *Large Separable Kernel Attention.* 2023. arXiv:2309.01439
3. Zamir et al. *Restormer: Efficient Transformer for High-Resolution Image Restoration.* CVPR 2022. arXiv:2111.09881
4. Chen et al. *Simple Baselines for Image Restoration* (NAFNet / SCA). ECCV 2022. arXiv:2204.04676
5. Hu, Shen & Sun. *Squeeze-and-Excitation Networks.* CVPR 2018. arXiv:1709.01507
6. Wang et al. *ECA-Net: Efficient Channel Attention.* CVPR 2020. arXiv:1910.03151
7. Woo et al. *CBAM: Convolutional Block Attention Module.* ECCV 2018. arXiv:1807.06521
8. Hou, Zhou & Feng. *Coordinate Attention for Efficient Mobile Network Design.* CVPR 2021.
9. Chen et al. *Frequency-Adaptive Dilated Convolution.* CVPR 2024. arXiv:2403.05369
10. *Attention Distribution-Aware Softmax for NPU-Accelerated On-Device Inference.* Electronics 15(6), 2026.
11. Xu et al. *Fast On-device LLM Inference with NPUs.* ASPLOS 2025.

**Our measurements this rests on:** `teacher-experiments/test15/` (op coverage),
`reports/dfc/` (band geometry), `reports/freq_spatial_review/` (dilation and
frequency), `reports/clean_eval_rescore.txt` (the leak-free gaps).
