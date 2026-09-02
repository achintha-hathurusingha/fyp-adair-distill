# Scaled student + spatial frequency mining — staged research plan

**Revision 2.** Student size is a **free variable**, not fixed at 7.45M. The
target is reframed accordingly (see "What we are actually aiming at").

**The idea.** A wider/deeper student; a richer degradation representation taken
after the decoder (replacing PCA-16); and a few AdaIR-style frequency-mining
blocks implemented as *learnable spatial kernels* rather than FFT.

---

## What we are actually aiming at

Not "beat the teacher's PSNR." That framing is both harder and less valuable
than it looks:

- The derain gap is **3.48 dB** [corrected, leak-free sets; teacher 38.641 vs
  B0V3-KD-FEAT 35.159]. **It is now the ONLY real gap** — dehaze is 0.33 dB and
  denoise 0.46 dB, i.e. effectively closed. Scaling w16 → w32 typically buys ~0.3-0.5 dB
  in this family, so capacity alone will not close it. The likely causes are
  training length (teacher 285k+ iters, task-specific tuning, vs our 90k) and
  three-task dilution — **not** parameter count.
- The standard 3-degradation benchmark is **saturated**: DFC-IR's SOTA gain over
  the previous best is **+0.12 dB**. It is a low-value, high-cost axis.

**The defensible target instead: match a Restormer-class model with a purely
convolutional architecture that can actually be deployed.**

Two measurements make that a fair fight rather than wishful thinking:

| evidence | value |
|---|---|
| **[measured, TEST18]** AdaIR retrained *without* any frequency module: 28.572 vs 28.674 for the full architecture | its headline mechanism is worth **0.10 dB** — "AdaIR" is functionally Restormer with a dead frequency branch |
| **[measured]** the teacher cannot export to ONNX at all (`torch.fft` has no ONNX op) | it is **undeployable on our target at any size**; we are 100% NPU-mapped, zero fallback |

So parity plus deployability is a real contribution. Beating it by 3.5 dB is not
required, and probably is not available.

**On "less compute" — be precise.** At w32 we would **not** have fewer
parameters (29.5M vs the teacher's 28.78M, 1.02x). What we would have is fewer
*deployable-op obstacles*: no FFT, no MatMul/Softmax, and attention costs
quadratic in spatial size where convolution is linear — so NAFNet-class wins on
FLOPs at high resolution even at matched parameters. **"Fewer parameters" is not
a claim we can make; "deployable and cheaper at resolution" is.**

---

## Why this direction, from our own measurements

| our measurement | what it licenses |
|---|---|
| KD effect tracks the teacher-student gap — monotonic across all three tasks (dehaze +0.577 / denoise +0.144 / derain −0.388 against gaps 0.328 / 0.459 / 3.482). **n = 3, single comparison; no coefficient quoted** — at n = 3 the minimum attainable two-tailed p is 0.333, so a correlation cannot be a test here | a **bigger student** shrinks the gap, so KD should get *more* useful, not less. **S1.1 is the direct test of this** and is not readable before ~30k |
| B0V3-KD-FEAT leads both parents on the CORRECTED sets (90k: +0.233 vs KD arm, +0.111 vs GT-only v3) | the architecture x distillation interaction is real, but **KD is worth 0.111 dB, not 0.265** — and it **HURTS derain by 0.388 dB** (GT-only v3 wins that task). Keep KD, but it is now a per-task question, not a global one |
| 7x7-11x11 kernels reproduce the full optimal frequency filter | frequency mining **can** be done spatially |
| separable oriented bands 98.3% vs radial 97.5% vs square 93.3% (dims matched at 24) | the band geometry should be **separable and oriented** |
| AdaIR's own alpha/beta collapse toward equality with depth (AFLB3 0.496/0.497) | it *has* the orientation freedom and does not use it — that is the gap to exploit |

**The constraint that shapes everything.** `torch.fft` does not export to ONNX;
attention is UNKNOWN on all three NPU backends. Any frequency behaviour must be
spatial *at inference*.

---

## Parameter budget (measured, not estimated)

| config | StudentV3 | vs teacher |
|---|---:|---:|
| w16 (current) | 7,447,331 | 0.26x |
| w16 deeper | 14,469,731 | 0.50x |
| w24 | 16,632,387 | 0.58x |
| w24 deeper | 24,471,603 | 0.85x |
| **w32** | **29,458,371** | **1.02x** |

> **Every size must carry an on-device latency number, not just PSNR.** Our
> measured INT8 latencies were already in the seconds. A w32 student is ~4x the
> compute of w16 — without a latency column, Phase 1 optimises us straight out
> of the constraint that started the project.

---

## The literature that makes this buildable

### Structural reparameterization — the key enabler

**RepVGG** (Ding et al., CVPR 2021) and **RepLKNet** (Ding et al., CVPR 2022)
train a rich multi-branch block and then **algebraically merge every branch into
a single convolution** for deployment. RepLKNet specifically trains parallel
*large and small* kernels and merges the small into the large afterwards.

> A frequency-mining block built as parallel oriented/multi-scale spatial
> kernels combined **linearly** collapses at deploy time into **one plain conv**.
> Training-time richness, inference cost of a single convolution, nothing for
> the export gate to reject. Linearity is the binding design constraint —
> merging is exact only if branches combine linearly before any nonlinearity.

### Separable filters — independent support for our geometry result

**Rigamonti, Sironi & Lepetit** (*Learning Separable Filters*, CVPR 2013 /
TPAMI 2015): learned filter banks "can be approximated very precisely as linear
combinations of far fewer separable filters." Anisotropic Gaussians are exactly
separable along their principal axis and its perpendicular.

### Capacity and distillation

Cho & Hariharan (ICCV 2019): student performance degrades with an oversized
teacher; **when the student is large, KD can bring it close to the teacher.**
For WideResNet, increasing *depth* beat increasing *width* per parameter — a
concrete steer for S1.1.

### Degradation representation

AirNet (contrastive), PromptIR (prompts), DA-CLIP (decoupling degradation from
content), DFC (explicit spectral quantification). The field has moved from
implicit to **explicit, measurable** degradation coordinates.

---

## Staged plan

Every stage has a **kill criterion**. The yardstick is the seed-noise floor —
but it is **per-task and per-iteration**, not one number. **0.035 dB is the
CONVERGED figure** (combined mean, seeds 0/1, 51k–66k) and does not transfer to
earlier training: the same two seeds differ by 0.211 on the mean and **0.674 on
dehaze at 3k**. Use the windowed per-task floors in `SESSION_CONTEXT.md` §3
(early 3k–18k: denoise 0.121 / derain 0.192 / dehaze 0.166; late 51k–69k:
0.066 / 0.108 / 0.203), and for a single-seed pair the 95% band is
**≈±0.16 / ±0.27 / ±0.50** late. "Anything under ~0.07 dB is not a result" holds
only at convergence.

Status: `[ ]` not started · `[~]` running · `[x]` done · `[!]` killed

---

### PHASE 0 — Establish ceilings before building (no GPU)

**S0.1 · Oracle ceiling for separable oriented kernels** `[x]` **PASS (rain only)**
`scripts/oriented_ceiling.py`, `scripts/oriented_angle_control.py` →
`reports/reparam_gate/s0_1_oriented_ceiling.md`.
- **Result:** oriented − isotropic = **+0.385 dB derain** (synthetic), **+0.278 dB**
  (real RainTrainL) — passes. **denoise +0.009, dehaze +0.001 — killed there.**
  Reproduces the DFC geometry finding (gain entirely on rain) in the restoration
  domain. Kernel anisotropy 3.84× for rain vs 1.04× denoise.
- **Random-support control:** from k=11 (where the oriented support is a genuine
  proper subspace) oriented stays within 0.013 dB of the unconstrained oracle
  while a random support of the *same size* loses 0.86–2.05 dB. The geometry is
  doing the work, not the tap count.
- **Confound found and corrected:** `degradations.add_rain` draws
  `angle ~ U(-15,15)`, so synthetic rain is near-vertical **by construction**.
  On that data axis-aligned `rank3` matches the full oracle at 28% of the
  parameters — which would have said "drop the orientation branches". Refitting
  at controlled angles kills that reading: at **45°**, `rank2`/`rank3` collapse
  (−0.458 / −0.288 vs the oracle) while the 4-orientation bank holds at −0.015.
  The bank is the only family within 0.09 dB of the oracle at **every** angle.
- **Real rain measured:** RainTrainL streaks are coherence 0.910, circular mean
  93.4°, sd 13.2° — also near-vertical. So *neither* corpus contains off-axis
  rain (see S3.3 caution, S4.3).
- CPU, ~25 min actual. Depends: nothing.

**S0.2 · NPU export gate for the proposed ops** `[x]` **PASS**
`scripts/probe_reparam_oriented.py` → `reports/reparam_gate/s0_2_export_gate.md`.
- **Result:** merged deployment graph is **one node — a single depthwise `Conv`**.
  **Zero UNKNOWN and zero CAUTION ops on qnn/tflite/tensorrt, in FP32 and INT8**
  (QDQ per-channel adds only Quantize/DequantizeLinear, both supported).
  Holds across dim ∈ {16,32,64} × k ∈ {7,9,11}. Phase 3 is not export-blocked.
- Merge verified, not assumed: max |multi-branch − merged| = **9.5e-07**, and
  ORT(training graph) vs ORT(merged graph) = **1.2e-06** — the PyTorch merge
  being exact does not prove the *exported* one is, so both are checked.
- Per-branch BatchNorm folds exactly at eval, so the RepVGG recipe is available
  at zero deployment cost. Deployment params come out 2.3–2.7× *below* training.
- **Does not establish:** `op_coverage` sees only `Conv` — not depthwise-vs-dense,
  not kernel size. Real AI Hub conversion (S4.4) remains ground truth.
- Minutes. Depends: nothing.

**S0.3 · How much does PCA-16 throw away?** `[x]` **KILL — keep PCA-16**
`scripts/pca_dim_probe.py` → `reports/reparam_gate/s0_3_pca_dims.md`.
Probed the **student's own** decoder features (the teacher's TEST19 `e_D` basis
is not in this repo), same-scene, 5-fold leave-scene-out, PCA fitted on the
train fold only, 400 scenes / 1,200 samples.
- **Result:** largest gain of *any* dim over 16, from *any* source: **+1.17 pp**,
  and mostly inside fold noise (sd 0.3–1.9 pp). The best 16-dim source
  (`concat`, 99.67%) beats the best 128-dim version of every other stage.
  **A wider post-decoder feature set is not justified by degradation-ID capacity.**
- **Controls clean:** clean images labelled as if degraded sit at **exactly
  33.33%** (chance) at both 16 and full dims; shuffled labels 35.25%.
  Sanity gate: the loaded model restores **+11.50 dB** before any probing, so
  the features are not garbage from bad preprocessing.
- **THE IMPORTANT PART — the probe task is saturated, not just the dim axis.**
  `concat` hits **99.67% at TWO dimensions**. Unsurprising in hindsight: the
  student was trained on exactly these three degradations. This means the
  premise "a richer degradation representation replacing PCA-16" has lost its
  stated motivation — **width is not the bottleneck** — and it breaks S2.1's
  kill criterion (see there).
- CPU, ~10 min actual. Depends: nothing.

**S0.4 · Does input-adaptive band gating escape the static ceiling?** `[~]` **CLOSURE WITHDRAWN — S3.4 REOPENED on radial; oriented unresolved**
`scripts/s0_4*.py` → `reports/reparam_gate/s0_4_adaptive_band_gate.md`.
- **Premise verified exact** (1.78e-15): a band-constant spectral mask *is* an
  input-gated bank of **fixed** filters, so restoring `α_b(x)` costs nothing in
  exportability. Reparameterization removed exactly the `α_b(x)`.
- **Result:** held-out adaptive − static = **+0.510 dB** (B=24), **2.7×** the
  0.192 derain floor, both arms fitted on each image's top half and scored on the
  bottom. Adaptivity is a real image-level signal, not fitted noise.
- **Design steer:** surviving fraction falls 55% → 47% as B goes 4 → 24, so the
  marginal band is increasingly noise. **Prefer small B** — cheapest in ops too.
- **Corrects S3.4's reference ceiling.** S0.1's **+0.22** applies to a
  **mean-preserved** family (`oriented_ceiling.py:133` pins DC) measured on
  128×128 crops. `AdaptiveBandGate` does not pin the mean, so it is not in that
  family. The right bar is the static band-gain ceiling at deployment
  resolution, **+0.789 dB** — harder, not easier.
- **Bounds availability, not reachability.** Every figure is an oracle with GT
  access; a deployed gate predicts α from the degraded image alone.
- CPU, ~1h. Depends: nothing.

---

### PHASE 1 — Scaling (now the centre of the plan)

**S1.1 · Width/depth scaling sweep, GT-only** `[x]` **KILL 2026-09-02 — capacity saturates: +77% params (w24→w32) buys +0.012 dB mean, derain +0.241 inside noise, dehaze −0.240 a resolved LOSS. See the S1.1 evaluation at the end of this file.**
w16 (have) → w16-deeper → w24 → w32, GT-only, 90k, matched schedule. Literature
says prefer **depth over width** per parameter, so w16-deeper and w24-deeper are
the efficient candidates.
- **Deliver:** PSNR, per-task teacher gap, **and on-device latency** vs params.
- **Success:** monotone improvement with the teacher gap visibly shrinking.
- **Kill:** PSNR saturates before the gap closes → capacity is *not* the binding
  constraint. This is the direct test of whether the 3.54 dB derain gap is
  capacity or training protocol. If killed, go to S1.3.
- 3-4 x ~9-30h GPU (cost scales with width). Depends: S0.3.

**S1.2 · Does KD's value change as the student grows?** `[ ]`
Re-run KD at each size. **The sharpest prediction in the plan**, and the direct
answer to "can we forget distillation?": KD harm should shrink monotonically
with capacity, derain (largest gap) flipping last.
- **Success:** monotone trend either way — both directions are informative.
- **Kill:** flat across sizes → the capacity-gap account is wrong and
  `reports/kd_lit_review/review.md` needs correcting.
- 3-4 GPU runs. Depends: S1.1.

**S1.3 · Is the gap training protocol, not architecture?** `[ ]`
Only if S1.1 is killed. Train the *current* w16 to 285k (teacher-matched) and/or
single-task specialists, to separate capacity from schedule and multi-task
dilution.
- **Kill:** if a 285k single-task w16 still trails by >2 dB on derain, the gap is
  neither capacity nor schedule and needs a different explanation entirely.
- 1-2 x ~30h GPU. Depends: S1.1 outcome.

---

### PHASE 2 — Richer degradation representation

**S2.1 · DFC-style representation from decoder features** `[~]`
**← criterion REDEFINED on severity; stage is live**
Band-wise residual-to-degraded ratios on *decoder features*, using the
**separable oriented** bands S0.1 validated. Residual estimated as
degraded-minus-intermediate-restoration (DFC's trick — no GT at inference).
- ~~**Kill:** < +2pp over PCA-16 at matched dimension.~~ **Unsatisfiable.**
  S0.3 measured PCA-16 on decoder features at **99.67%**, so the maximum gain
  physically available is **+0.33 pp**. No representation, however good, can
  clear a +2 pp bar. Running this as written produces a guaranteed kill that
  means nothing.
- **Redefine on a metric with headroom.** Cheapest first:
  1. **Degradation *severity*, not type** — regress σ ∈ {15,25,50}, haze density,
     rain density. Type is trivial; magnitude is what a conditioning signal
     would actually have to carry, and S0.3 shows nothing about whether it is
     present. ~1h CPU extension of `scripts/pca_dim_probe.py`.
  2. **Unseen / composite degradations** (the S4.3 regime) — where a
     representation must generalise rather than recall.
  3. **Downstream PSNR** rather than probe accuracy — the only metric immune to
     ceiling effects, and the one we actually care about.
- **(1) DONE — and severity is NOT saturated, so this stage lives.**
  `scripts/severity_probe.py` → `reports/reparam_gate/s2_1_severity.md`.
  Severity R² from decoder features at PCA-16: denoise **0.979** (saturated,
  +0.015 available), dehaze **0.646** (+0.096), derain **0.470** (+0.114).
  Contrast with type ID, which is 99.67% at *two* dims: **type is free,
  magnitude is expensive** — 2 dims identify which degradation perfectly and
  say nothing about how much (dehaze severity R² 0.012 at 2 dims). Shuffled-
  target control at −0.06 on all three. Derain is worst on both axes (severity
  0.470, teacher gap 3.482 dB), though with n=3 that is a suggestion, not a
  relationship. Note R² *collapses* at full 496 dims (derain −0.256): PCA is
  doing real regularisation, so "use all the features" is not an option.
- **NEW KILL CRITERION** (replacing the withdrawn +2pp-on-type bar): a DFC-style
  representation at **16 dims** must beat PCA-16's severity R² by **≥ +0.10** on
  derain or dehaze — i.e. reach at 16 dims what PCA needs 64 dims for
  (derain 0.470 → 0.584, dehaze 0.646 → 0.742). +0.10 is ~2 fold-sd, and the
  target is exactly the headroom that dimension alone buys, so a representation
  that merely matches "more PCA dims" earns no credit.
- Knock-on for **S2.2**: conditioning on a code that saturates at 2 dims was
  never going to carry information the network lacks, which may be part of why
  v1 FiLM regressed. A severity-carrying code is a different proposition.
- CPU ~3h. Depends: S0.1 `[x]`, S0.3 `[x]`.

**S2.2 · Conditioning that does not fight the KD loss** `[ ]`
v1 FiLM regressed because it modulated the exact tensor feature-KD reads.
Condition on a **different** tensor (decoder-side), with a matched control.
- **Kill:** any regression vs control > 0.07 dB.
- 2 GPU runs. Depends: S2.1, S1.2 (for the size to use).

---

### PHASE 3 — Spatial frequency-mining block

**S3.1 · Build the block, reparameterizable by construction** `[x]` **DONE**
`src/models/reparam_oriented.py`; wired into StudentV3 behind
`use_reparam_oriented` (default **OFF**, so every existing arm is bit-identical).
Checks: `scripts/smoke_reparam_oriented.py`, `scripts/smoke_reparam_oriented_v3.py`.
- **Byte-identity holds**: with the block off, StudentV3's output sha256 matches
  the pre-change golden exactly, same 7,447,331 params and 688 state_dict keys.
  With it on, zero-init residual makes it bit-identical at init too.
- Cost: **+14,960 params** at the two highest-resolution decoder stages (dim 32/16,
  k=11); +153,456 if the middle placement is also enabled.
- One real property found and documented: `fuse` is zero-init, so
  d(out)/d(core) = 0 and the **core is gradient-isolated at exactly step 0**. It
  bootstraps immediately (fuse does get gradient, so from step 1 all 18 core
  tensors train). Same idiom as `OrientedStreakGate`; asserted both halves so a
  future change that leaves the core permanently frozen fails loudly.
Parallel separable oriented kernels (0/45/90/135 + isotropic), learnable
per-band coefficients, combined **linearly** so branches can merge.
- **Deliver:** module + operators-off byte-identity test (the no-confound check
  used for v3).
- **Settled by S0.1/S0.2 — inherit, do not redecide:**
  - **Keep all four orientations.** Only family within 0.09 dB of the oracle at
    every rain angle; the 45°/135° branches are exactly what fails without them.
  - **k = 11.** Gain saturates by then (+0.384 vs +0.385 at k=15, +0.365 at k=7)
    and it is where the oriented support first becomes a real constraint (97 of
    121 taps). Consistent with the 7×7–11×11 convolution-theorem result.
  - **No normalisation and no nonlinearity between the branches and the sum.**
    Any later "improvement" adding either silently destroys the whole deployment
    argument (plan risk 2). S0.2's exactness check is the guard.
  - The working kernel algebra (`full_conv2d_depthwise`, `pad_to`, the
    gradient-masked diagonal support) transfers directly from
    `scripts/probe_reparam_oriented.py`.
  - Orientation is worth +0.009 dB on denoise and +0.001 on haze — if the block
    is ever made task-conditional, it is rain-only.
- ~2h dev. Depends: S0.1 `[x]`, S0.2 `[x]` — **both cleared**.

**S3.2 · Prove the merge is exact** `[x]` **GATE PASSED on the real module**
Merge multi-branch → one conv; assert max |diff| < 1e-5 on random input; export
and confirm a single Conv in the graph.
- **Kill:** merge not exact → a nonlinearity has crept in; redesign.
- **Already passing on the S0.2 stub** (9.5e-07 merge, 1.2e-06 through ORT,
  exactly 1 Conv node). Boundary case checked deliberately: 9×9 inputs with k=7
  are almost entirely boundary, and the merge holds there because zero-padding
  commutes through the separable pair. Note the equivalent kernel is the **full
  linear convolution** of the two branch kernels, not their cross-correlation —
  `conv2d` is correlation, so the merge flips one kernel. A merge that gets that
  wrong still passes an interior-only test.
- **DONE 2026-08-31 against `src/models/reparam_oriented.py`:** merge exact to
  **2.4e-06** worst case across dim {16,32,64} x inputs {13x13, 32x32} (13x13
  with k=11 is almost entirely boundary); block-level merge 7.2e-07; ORT(merged)
  vs eager 7.2e-07. Merged CORE exports as **exactly one Conv node**; merged
  block is Conv x2 + Add x1, **zero UNKNOWN and zero CAUTION** on all three
  backends. Training may proceed.
- ~1h. Depends: S3.1. **Do not train until this passes.**

**S3.3 · Train with the block, ablate placement** `[!]` **ABANDONED in its original form 2026-09-01 — K11 stopped 42k, ORI stopped 3k, ORI-MID never launched, orchestrator killed. See the S3.3 closure section at the end of this file.**
4 arms, not 3: `B0V3-KD-FEAT` (no block, done) · `B0V3-KD-K11` (plain 11x11
CONTROL) · `B0V3-KD-ORI` · `B0V3-KD-ORI-MID`. The plain-k11 control was added
because the decoder is 3x3 and the block is 11x11, so block-vs-no-block
confounds orientation with receptive field. Launched 2026-08-31 23:14,
sequential, ~12h each (`scripts/run_s33.sh`).
Middle-only vs decoder-only vs both, one variable at a time.
- **Success:** > +0.07 dB over the matched no-block control, **on a second
  seed** — see the sampling note below.
- **⚠️ This arm needs a SEED, not a longer run.** At 15k the K11-vs-control
  derain delta was positive at all five checkpoints and rising (+0.050, +0.021,
  +0.188, +0.245, +0.274), which reads as an emerging signal. **It is not
  evidence.** Five checkpoints of one run pair are *one comparison observed five
  times*, not five draws: two trajectories sitting slightly apart agree in sign
  at every checkpoint trivially. Sign-consistency across checkpoints cannot
  distinguish "K11 helps derain" from "these two runs landed slightly apart".
  - The coin-flip null (2·(1/2)⁵ = 0.0625, ≈0.18 across three tasks) is already
    unremarkable — and it is *too generous*, because it assumes an independence
    checkpoints do not have.
  - What varies between genuine draws is the **seed**. The windowed per-task
    floor (denoise 0.121 / derain 0.192 / dehaze 0.166, from the two B0V3 seeds)
    is the only reference sampling that variation. Against it derain cleared
    **2 of 5** — a count that did not move between 3 and 5 checkpoints.
  - **Therefore:** running to 30k makes this pair's difference more *precise*
    without making it more *informative*. A second seed of the K11 arm is the
    only thing that answers the question. Budget accordingly — and treat "same
    sign through 30k" as a **continue** criterion, never an establishing one.
- **Caution from S0.1 — read before believing a positive.** On both corpora we
  have (synthetic ±15°, real RainTrainL 93°±13°) a cheap axis-aligned `rank2`
  kernel scores the same as the full oriented bank; the bank's advantage only
  appears on off-axis rain, which neither corpus contains. **So a win here is
  not coming from the mechanism S0.1 measured**, and needs a different
  explanation before it is claimed as one. The place orientation should pay is
  S4.3.
- **Kill:** three placements all null → the spatial frequency route is closed,
  and that is a publishable negative given the convolution-theorem ceiling.
- 3 GPU runs. Depends: S3.2, S1.1.

---

### PHASE 4 — Integration and honesty checks

**S4.1 · Full model** `[ ]` — best size + representation + block placement, with
KD if S1.2 says it still helps. Depends: S1.2, S2.2, S3.3.

**S4.2 · Multi-seed** `[ ]` — 3 seeds on the final arm and its control. Every
claim so far is single-seed; this is what makes the result reportable.

**S4.3 · Composite / unseen degradations** `[ ]` — DFC's biggest wins were
composite (+1.17 dB) and unseen (+0.59), not standard 3-task (+0.12). **Our
entire evaluation is one-degradation-at-a-time, the regime where this family
helps least.** Build a mixed-degradation test set and evaluate there.
- **Add a rotated-rain condition** (0/22.5/45/67.5/90°). S0.1 showed the oriented
  bank's whole advantage over cheaper families lives at off-axis angles, and
  *neither* of our current corpora contains any. Without this condition the
  orientation machinery cannot be shown to earn its keep anywhere.
  `scripts/oriented_angle_control.py` already generates rain at a fixed angle.

**S4.4 · Final NPU measurement** `[ ]` — real Qualcomm AI Hub latency, FP32 and
INT8, on the merged deployment graph, at the chosen size.

---

## Ordering

```
S0.2 (gate, minutes) ─┐
S0.1 ─────────────────┼─> S3.1 ─> S3.2 (gate) ─> S3.3 ─┐
S0.3 ─> S2.1 ─> S2.2 ─┘                                 ├─> S4.1 ─> S4.2 ─> S4.3 ─> S4.4
S1.1 ─> S1.2 ──────────────────────────────────────────┘
  └──> S1.3 (only if S1.1 killed)
```

Phase 0 is all CPU and can run alongside GPU work. **S0.2 and S3.2 are gates** —
cheap checks that prevent building on an unexportable design.

---

## Risks, stated up front

1. **The linear ceiling is low.** The *full* optimal linear frequency filter is
   worth only +0.68 dB (dehaze) / +0.87 dB (derain). A spatial approximation
   cannot exceed that. Gains beyond it must come from nonlinearity and
   conditioning, not filtering.
2. **Reparameterization requires linearity.** A nonlinearity between branches
   breaks the merge and the NPU advantage evaporates. S3.2 is the guard.
3. **Scaling works against the deployment target.** w32 is ~4x w16's compute and
   our INT8 latencies were already seconds. Latency column mandatory.
4. **Capacity may not be the binding constraint.** **3.482 dB** on derain
   (leak-free) is far more than scaling typically buys. S1.1's kill criterion
   exists to detect this early, and S1.3 is the fallback. **Partial evidence is
   already in:** at 24k, w24 (16.6M) and w32 (29.5M) sat **0.005 dB** apart —
   a 77% parameter increase bounded at **< ~0.27 dB** on the combined mean,
   which excludes the 0.3–0.5 dB scaling would predict. Single seed each, so it
   is a bound and not a null.
5. **Four architecture interventions have produced four nulls.** This may be a
   fifth. Kill criteria exist so that costs days, not a month — and S3.3's
   negative would itself be reportable.

---

## References

1. Ding et al. *RepVGG: Making VGG-style ConvNets Great Again.* CVPR 2021. arXiv:2101.03697
2. Ding et al. *Scaling Up Your Kernels to 31x31* (RepLKNet). CVPR 2022. arXiv:2203.06717
3. Rigamonti, Sironi, Lepetit & Fua. *Learning Separable Filters.* CVPR 2013; TPAMI 2015.
4. Freeman & Adelson. *The Design and Use of Steerable Filters.* TPAMI 13(9), 1991.
5. Cho & Hariharan. *On the Efficacy of Knowledge Distillation.* ICCV 2019. arXiv:1910.01348
6. Mirzadeh et al. *Improved Knowledge Distillation via Teacher Assistant.* AAAI 2020. arXiv:1902.03393
7. Li et al. *All-in-One Image Restoration for Unknown Corruption* (AirNet). CVPR 2022.
8. Potlapalli et al. *PromptIR.* NeurIPS 2023. arXiv:2306.13090
9. Luo et al. *DA-CLIP.* ICLR 2024.
10. Huang et al. *Degradation Frequency Curve.* 2026. arXiv:2605.17506
11. Cui et al. *AdaIR.* ICLR 2025. arXiv:2403.14614
12. Chen et al. *Simple Baselines for Image Restoration* (NAFNet). ECCV 2022. arXiv:2204.04676

**Our measurements this plan is built on:** `reports/kd_lit_review/review.md`,
`reports/dfc/`, `reports/freq_spatial_review/`, `reports/student_v3/`,
`teacher-experiments/test18/`, `scripts/freq_to_spatial.py`, `scripts/dfc_geom.py`.

---

## Plan review — 2026-09-01, after K11 was stopped at 42k

Three findings. The first is the one that changes what we run tonight.

### R1 · S3.3's success bar is unreachable, by about two orders of magnitude in GPU time

S3.3 asks for **> +0.07 dB over the matched control**. Costing that against the
seed floor we measured:

Derain seed-to-seed floor, **window 21k–33k** (the window these arms are read
in): `E|d| = 0.160` → `sigma = 0.142` → `SD(diff, n=1) = 0.200` → **95% band
±0.393 dB** for a one-seed-vs-one-seed comparison.

| seeds / arm | smallest delta resolvable at 95% |
|---|---|
| 1 | ±0.393 dB |
| 2 | ±0.278 dB |
| 3 | ±0.227 dB |
| 4 | ±0.197 dB |
| 10 | ±0.124 dB |

- To resolve **+0.07 dB**: **~32 seeds per arm** — 768 GPU-h, **32 days** on one
  card. Not a budget question; the experiment as specified cannot be run.
- To resolve **+0.22 dB** (the size of S0.1's real-rain linear oracle):
  **~3 seeds per arm** — 96 GPU-h, **4 days**. Achievable.

**The plan already says "on a second seed", and that is still not enough.** Two
seeds per arm resolves ±0.278 — which does not reach +0.07 either. The seed
requirement was added to S3.3 correctly, but the *number* was never costed
against the bar it has to clear.

**Fix:** raise the S3.3 bar from `+0.07` to **`+0.23`** and budget **3 seeds per
arm**. An effect below ~0.22 dB is not distinguishable from run-to-run noise at
any seed count we can afford, and is not worth deploying an 11×11 block for.

### R2 · `B0V3-KD-ORI` as launched will reproduce K11's outcome exactly

ORI started 14:50 as a **single seed against `s33_ctrl_live`** — the same design
that produced K11's four-way-readable, finally-unresolved result. It will consume
~12 h and land inside ±0.393. Nothing about swapping the plain kernel for the
oriented one changes the resolution of the comparison.

Compounding it: the plan's own S0.1 caution says a win here **is not coming from
the mechanism S0.1 measured** — on both corpora we hold (synthetic ±15°, real
RainTrainL 93°±13°) a cheap axis-aligned `rank2` kernel scores the same as the
full oriented bank. So ORI is testing orientation **on data containing no
off-axis rain**, with a design that cannot resolve the result, against a bar
nothing can clear. Three independent reasons the arm cannot produce a finding.

### R3 · Phase 2 is untouched and holds our strongest measured result

`S2.1` and `S2.2` have never been started. Phase 2 is the DFC representation
work — where our own numbers are **separable oriented 98.3% / DFC 97.5% / raw
spectrum 87.5%** degradation ID, a 10.8-point margin measured on real data, not a
0.2 dB delta fighting a 0.39 dB floor. Meanwhile Phase 3 currently holds two of
devon's three GPU slots.

The allocation is backwards: GPU time is going to the question we cannot resolve,
and none is going to the one where we already have a large, clean effect.

### What follows

1. **Re-scope S3.3, do not extend it.** Split the question in two:
   - *Efficacy* (does the block help PSNR?) → **move to S4.3**, on off-axis rain,
     which is the only corpus where S0.1 says the mechanism can show. Needs a
     corpus we have to build.
   - *Non-inferiority + deployment* (does the block cost anything, and does it
     merge and export?) → **this S3.3 can answer at n=1**. A bound of
     `|delta| < 0.393` at 30k is a real result: the block is free. Paired with
     S3.2's already-passed gate (exact merge, one Conv node, zero UNKNOWN on
     three backends), that is the deployable claim, and it does not need a
     PSNR win.
2. **Let ORI run to ~30k for the non-inferiority bound, then stop it** — not to
   36k+ chasing a delta. Under (1) its job is a bound, and 30k gives that.
3. **Start S2.1.** It is CPU-heavy at the front (decoder feature extraction) and
   does not contend for the card the way a fourth arm would.
4. **S1.1 needs a decision, not a queue slot.** Halted at 15k/24k/24k since 09:08.
   It gates S1.2, S1.3 and S4.1's "best size", so nothing in Phase 4 can start
   while it sits. Resume on devon after DERAIN-ONLY finishes, or move it to qbits
   if the vLLM there is ever released.

**Unchanged and still correct:** `DERAIN-ONLY-W16` is the one arm on the card
whose reading bands were derived from its own read window before it launched. It
is the only currently-running arm that can return a finding either way.

### R1 — CORRECTED 2026-09-01 (window mismatch in the original review)

The review above applied the **21k–33k** floor to S3.3's success criterion. That
criterion is for an arm run to **90k**, which is read in the **late** window. The
arithmetic was right; the window was not. Corrected by fyp-6e.

| window | E&#124;d&#124; | sigma | n=1 | n=2 | n=3 | n=4 |
|---|---|---|---|---|---|---|
| 21k–33k — *read at ~30k* | 0.160 | 0.142 | ±0.393 | ±0.278 | ±0.227 | ±0.197 |
| **51k–69k — *read at 90k*** | **0.108** | **0.096** | **±0.265** | **±0.188** | **±0.153** | **±0.133** |

| bar | seeds/arm (late window) | cost |
|---|---|---|
| +0.070 dB *(as written in S3.3)* | **~15** | 360 GPU-h = 15 days |
| +0.22 dB *(S0.1 oracle scale)* | **2** | **48 GPU-h = 2 days** |

**Which window applies depends on the protocol, and both questions here are
legitimate** — quoting one window's floor against the other's protocol is what
produced the 32:

- non-inferiority bound, stop at 30k → 21k–33k, n=1 gives ±0.393
- efficacy detection, run to 90k → 51k–69k, **n=2 gives ±0.188**

**The headline survives: a +0.07 bar is unreachable either way** (15 days is not a
budget we have). **The recommendation changes.** At 48 GPU-h the efficacy run is
half the price it was costed at, and is now affordable — so S3.3 should *not* be
reduced to non-inferiority only. Run it as **2 seeds per arm to 90k against a
+0.23 bar**.

**And reframe what it tests.** S0.1 measured that a cheap axis-aligned `rank2`
kernel matches the full oriented bank on both corpora we hold. A 2-seed S3.3 is
then a **confirmation that S0.1's oracle prediction transfers to the trained
network** — a null is the *predicted* outcome and a real result, not a failed
hunt for a win. That is a better experiment than either "chase +0.07" or "bound
it and move on".

> **Caveat, load-bearing for every number in this section.** Every sigma we have
> comes from **B0V3** (w16, 7.45M, GT-only, 3-task). S3.3 arms are **KD** arms
> with an extra block. That seed variance transfers is **assumed and untested**.
> The 2-seed pair above yields one |d| per arm as a by-product — a single draw
> (CV 0.756), so it is **falsification-capable but not
> confirmation-capable**: a KD-arm spread returning near 0.4 against B0V3's
> 0.108 would falsify the transfer assumption, but a spread returning near
> 0.108 would **not** confirm it — at n=1 that is one draw from a distribution
> with CV 0.756, and agreement is as likely to be luck as evidence.

### R4 · The S3.3 queue is armed and will keep firing

`scripts/run_s33.sh` (**PID 319562**, alive 11h18m) is a sequential loop:
`for ARM in B0V3-KD-K11 B0V3-KD-ORI B0V3-KD-ORI-MID`. **ORI was not launched by
anyone** — stopping K11 at 14:50 advanced the loop.

**The same thing will happen again.** Stopping ORI does not free the card; it
starts **`B0V3-KD-ORI-MID`**. To reduce the arm count, kill **319562 first**,
then the arm. Anyone stopping an S3.3 arm without knowing this gets a new arm
instead of a free slot.

*Also:* the script header still states `B0V3-KD-K11 was 1.335 dB behind its
control` as its rationale. That figure is the **retracted phantom** — an
eval-regime mismatch (control scored on the leaked `demo` sets, treatment on the
leak-free sets), instance 1 of `reports/methodology/measurement_failure_modes.md`.
A withdrawn number is sitting in a live script as its justification.

#### R4b · The edit hazard is real, but it is inode-scoped — measured, not assumed

The concern: bash reads a script incrementally **by byte offset**, so editing a
running script can make it resume at a shifted offset and execute fragments. On a
live orchestrator driving GPU jobs that is a genuine corruption risk.

Both halves measured on devon rather than assumed:

- **bash does hold the script open:** `/proc/319562/fd/255 →
  .../scripts/run_s33.sh`. It reads by offset from that descriptor, on that
  inode (56230555).
- **`sed -i` on this host replaces the inode** (probe: 6045998 → 6045999). It
  writes a temp file and renames.

So the hazard applies to **same-inode writes** — `>` truncate-and-rewrite, or an
editor configured to write in place. It does **not** apply to rename-based edits:
after a `sed -i` or a write-new-then-`mv`, fd 255 still points at the *old*
inode, which is unlinked but intact, and the running loop reads it to completion
unaffected.

**Practical consequence.** The stale `1.335 dB` header comment *can* be corrected
safely right now with a rename-based edit. The running process would keep the old
text until it exits — irrelevant, it is a comment. What must not happen is a
truncating in-place write.

> **The shape worth keeping.** Not "a stale number in a live artifact cannot be
> corrected" — that was the assumed version, and it is too strong. It is: *the
> safety of correcting a live artifact depends on a mechanism detail, so measure
> the mechanism instead of reasoning from the general principle.* The general
> principle ("don't edit running scripts") would have deferred a safe fix
> indefinitely; the measurement says which edits are safe and which are not.

*The correction is left unmade regardless — nobody has asked for it, and there is
no reason to touch the box for a comment mid-run.*

---

## Spatial frequency mining — diagnosis and repair, 2026-09-01

The review above recommended closing this route. That was wrong, and the reason
it was wrong is specific: **we built the static projection of an adaptive
mechanism, then measured it against a ceiling that only binds static filters.**
The idea is sound; the implementation removed the part that carries the value.

### D1 · Why the current block cannot show an effect — two structural reasons

**(a) Reparameterization forces linearity, and linearity forces staticness.**
`PlainLargeKernelBlock` merges to one conv at deploy *because* it is linear.
A merged linear filter is **fixed** — its weights cannot depend on the input.
S0.1 measured the **best possible** fixed linear filter on real rain at
**+0.22 dB**. That is not a property of our block; it is the ceiling of the
entire model class the block belongs to. Against a 2-seed resolution of ±0.188
(late window), the experiment was built to detect an effect bounded by its own
noise floor.

**(b) Its justification was already refuted by our own earlier work.** The block
exists to transfer AdaIR's frequency mining. But `test01` / `test05_5` established
that **AdaIR's frequency mask is mathematically zero at the resolution it trains
at**, and that repairing the mask and retraining with a control was worth
**~0.00 dB** (recorded in `src/models/student_v3.py`, which deletes
`LaplacianFrequencyGate` on exactly these grounds). **There is no adaptive
spectral gating in the teacher to distill.** So the block was a static
approximation of a mechanism that is inert in the source.

Neither reason says frequency-selective processing is worthless. Both say *this
construction* cannot express it.

### D2 · The repair, stated exactly

Adaptive spectral masking with a band-constant mask is **exactly** an
input-gated bank of **fixed** spatial filters:

> Let the spectrum be partitioned into bands `1_b`, and let the mask be
> band-constant, `M(x) = SUM_b alpha_b(x) * 1_b`. Then
>
> `IFFT( M(x) . FFT(x) )  =  SUM_b alpha_b(x) * (g_b conv x)`, where `g_b = IFFT(1_b)`.
>
> The `g_b` are **fixed**. All input dependence lives in `B` scalars.

**Verified numerically to 8.9e-16** over random gates and inputs (4 radial bands,
64x64, partition-of-unity check included).

This is the whole repair. Reparameterization removed the `alpha_b(x)`; restoring
them costs nothing in exportability, because every convolution stays static and
only scalars move.

**Consequence that matters most: S0.1's +0.22 dB ceiling no longer applies.**
That oracle is the best *single* fixed filter. A gated bank realises a *different
effective filter per image*, so it is a strictly larger hypothesis class. A
constructed two-input case where the optimal band gains are opposite confirms the
static optimum cannot reach the adaptive solution. *(That demonstration is
adversarial by construction — it establishes class separation, not magnitude.
Magnitude is what S0.4 below must measure.)*

### D3 · Literature alignment — this is a live SOTA line, not a workaround

**SFNet, ICLR 2023** (*Selective Frequency Network for Image Restoration*, Cui et
al.) — cloned and read at `~/refs/SFNet`. Confirmed by grep: **no FFT, DCT or
wavelet anywhere in the model.** Its `SFconv` is literally
`SUM_b alpha_b(x) * band_b` with `alpha` from global pooling then FC then softmax.
It reports SOTA on deraining, dehazing, deblurring and desnowing — our exact task
set. `FSNet` (TPAMI) and `EvoIR` follow the same line; `student_v3.py`'s own
header already cites them as having dropped forward-pass FFT.

**Where we must differ, and why.** SFNet's `dynamic_filter` predicts *arbitrary*
kernel weights from pooled features and applies them with `F.unfold`. I
export-tested it: it does export (torch decomposes `unfold`, no `Im2Col`), but
emits **19 op types** including `Shape`, `Range`, `ConstantOfShape`, `Gather`,
`Slice`, `Transpose` — dynamic-shape machinery, the classic cause of NPU CPU
fallback — plus a large im2col intermediate. **Restricting adaptivity to mixing
coefficients over a fixed bank keeps the same expressiveness class with 5 op
types.** That restriction is our contribution, and it is forced by our target.

Related: `CondConv` (NeurIPS'19) and `Dynamic Convolution` (CVPR'20) are the same
`SUM alpha_i(x) W_i` algebra, motivated by capacity rather than by frequency;
`SKNet` (CVPR'19) is its two-branch kernel-size case; `FcaNet` (ICCV'21) shows SE
attention is the DC-only special case of a DCT band decomposition — i.e. channel
attention is *already* degenerate frequency selection, which is why this is a
natural generalisation rather than a new mechanism.

### D4 · Deployable form — passes the repo's own Gate-G1, measured not asserted

```python
class AdaptiveBandGate(nn.Module):          # C channels, K kernel, B bands
    bank = nn.Conv2d(C, B*C, K, padding=K//2, groups=C, bias=False)  # B fixed kernels/channel
    sq, ex = nn.Conv2d(C, C//r, 1), nn.Conv2d(C//r, B*C, 1)
    mix = nn.Conv2d(B*C, C, 1, groups=C, bias=False)                 # the sum over b
    out = nn.Conv2d(C, C, 1)
    def forward(self, x):
        a = sigmoid(ex(relu(sq(global_avg_pool(x)))))                # n, B*C, 1, 1
        return out(mix(bank(x) * a))
```

Run through `src/export/op_coverage.py` (Gate-G1, opset 17):

| variant | verdict |
|---|---|
| softmax gate + GELU | `Softmax`, `Erf`, `Gather` **UNKNOWN**; `Div` CAUTION — all 3 backends |
| sigmoid gate + GELU | `Erf`, `Squeeze`, `Unsqueeze` UNKNOWN; `Slice` CAUTION |
| sigmoid + ReLU, sliced | `Squeeze`, `Unsqueeze` UNKNOWN; `Slice` CAUTION |
| **grouped-conv form above** | **ops = Conv, GlobalAveragePool, Mul, Relu, Sigmoid — ALL SUPPORTED on qnn/tflite/tensorrt, zero UNKNOWN, zero CAUTION** |

Three design choices are **forced by the gate, not by taste**: sigmoid rather
than softmax (`Softmax` is UNKNOWN on all three backends), ReLU rather than GELU
(`Erf` UNKNOWN), and the grouped-conv formulation to eliminate
`Slice`/`Squeeze`/`Unsqueeze`. Sigmoid also happens to be the better model: it
lets band gains vary independently instead of forcing the gains to sum to 1,
which is closer to a general spectral mask than SFNet's softmax.

Cost: **41,820 params** at `C=48, K=11, B=6` (5,800 at `C=32, K=5, B=4`) —
against a 7.46M student.

**Our own measurement enters through the bank.** The `g_b` initialise as
**separable oriented** band-pass filters, the geometry that measured **98.3%**
degradation ID against radial 97.5% and square 93.3% — a result nothing in SFNet
uses.

Reference implementation, exactly as gated:
`reports/adaptive_band_gate/gate_g1_verified.py`.

### D5 · Plan changes

**`S0.4 · Adaptive band-gain oracle` `[ ]` — DO THIS FIRST, and it is cheap.**
S0.1 measured the best *static* filter. Measure the best *per-image* band gains on
Rain100L: the exact ceiling of the class D2 defines. CPU-only, hours.
- **Proceed if** the adaptive oracle materially exceeds S0.1's `+0.22 dB`.
- **Kill the route honestly if** it lands near +0.22 — that would mean rain's
  band structure genuinely does not vary per image, and the negative is
  publishable and cheap.
- This is the decision that should gate every GPU-hour below it. Running it
  before more training is the whole point of having found D1(a).

**`S3.3` is re-framed, not killed.** The static block is the constant-alpha
special case of D2 — it becomes the **ablation control** that isolates how much of
any gain comes from adaptivity versus from receptive field. The S3.2 merge gate
remains valid: the bank is still fixed convs.

**`S3.4 · Train with AdaptiveBandGate` `[ ]`** — 2 seeds per arm to 90k against a
**+0.23 dB** bar (late-window floor, ±0.188 at n=2). Gate-G1 **already passed**,
so S3.2's "do not train until export clears" precondition is satisfied.

**Ordering:** S0.4, then (if it clears) S3.4 with S3.3 as control. Nothing here
needs the GPU until S0.4 returns.

---

## Correction to R3, and the S2.1 ↔ S3.4 link

### C1 · R3 was wrong: Phase 2 was already live

The 2026-09-01 review (`eb32f3e`) stated *"S2.1 and S2.2 have never been
started"* and its commit message says *"Phase 2 untouched"*. **Both are false.**
Commit `6684cb1` — *"S2.1 headroom test: severity is NOT saturated, so the stage
lives"* — **predates that review**. S2.1 was already `[~]` with step (1)
complete: `scripts/severity_probe.py` → `reports/reparam_gate/s2_1_severity.md`.

The DFC reimplementation itself predates it further: `scripts/dfc.py`,
`scripts/dfc_geom.py`, `reports/dfc/` (2026-08-31).

R3's *recommendation* — that Phase 2 deserves priority over Phase 3's GPU
spend — survives, and is in fact strengthened: the stage is not merely worth
starting, it is running and has already cleared its headroom test. But the
premise it was argued from was stale, and the stale premise was read off a
`[ ]` marker rather than the commit log.

### C2 · DFC and the adaptive gate are the same object, and the plan does not say so

DFC (Huang et al., arXiv:2605.17506), Eq. 4–5, as implemented in `scripts/dfc.py`:

> `R~_b = SUM(E_r^b) / SUM(E_y^b)` — residual energy over degraded energy in
> band `b`; then `R_b = R~_b / SUM_j R~_j`.

So a DFC curve **is a per-band scalar vector saying how much of each band is
degradation**. The `AdaptiveBandGate` of D2/D4 predicts `alpha_b(x)` — **a
per-band scalar vector saying how much of each band to keep**. These are the
same type of object, and one is close to the pointwise complement of the other.

That gives three concrete couplings the plan should record:

1. **DFC is the supervision target for the gate.** `alpha_b` currently learns
   from the restoration loss alone. DFC gives a directly computable target for
   it, which is a far denser signal than end-to-end PSNR.
2. **DFC's no-GT trick is what makes that usable at inference.** DFC estimates
   the residual as *degraded minus intermediate restoration*. That is exactly
   the quantity a decoder-side gate already has access to — so the supervision
   does not need ground truth at deployment.
3. **The band geometry must match across both.** `scripts/dfc_geom.py` measured
   **separable oriented 98.3% > radial 97.5% > square 93.3%**, the gain entirely
   on rain. DFC as implemented uses 24 **radial** Gaussian bands. If the gate's
   bank is oriented (as D4 specifies) then DFC must be recomputed on the same
   oriented bands, or the target and the predictor are indexed on different
   decompositions.

**Consequence for sequencing.** S2.1 and S3.4 were listed as independent items in
different phases. They are not: S2.1 produces the signal S3.4's gate should be
trained against, on a band geometry both must share. S0.4's adaptive band-gain
oracle sits upstream of both — it measures whether per-image band gains carry
enough signal to be worth predicting at all.

**Revised order:** `S0.4` (is there per-image band signal?) → `S2.1` on oriented
bands (can we compute the target cheaply, no GT?) → `S3.4` (can a network predict
it and does it buy PSNR?). Each stage's output is the next stage's input, and the
first two are CPU-only.

---

## C3 · The linear-ceiling figure: challenged, checked, upheld with one repair

fyp-6e challenged the `+0.22 dB` real-rain ceiling used throughout the sections
above, on the grounds that the only `0.223` in the S0.1 report is a **negative**
cell in the angle table (line 124, 67.5°), a different quantity — and that S0.1's
real-rain figures are `oriented4 − iso = +0.274/+0.278/+0.281`.

**Both observations are true; the conclusion drawn from them is not.** S0.1
reports *two different quantities*, and the challenge found the wrong one.

Line 206–207 of `reports/reparam_gate/s0_1_oriented_ceiling.md`, verbatim:

> **Small envelope.** The full linear ceiling is +0.85 dB (synthetic rain) and
> only **+0.22 dB** on real rain. Everything here lives inside that.

That is exactly the quantity cited: *best achievable linear filter over the
degraded input*. It is corroborated in `reports/freq_spatial_review/review.md`
(the full filter buys `+0.87 dB` on synthetic derain). `oriented4 − iso` is a
**filter-family comparison** — how much an isotropy constraint costs — and is not
a ceiling over the input. Both figures are real; they answer different questions.

**The repair.** The source says **`+0.22`**. The third decimal in `+0.223` is not
in the report and is not recoverable from
`s0_1_oriented_ceiling.json` (whose `derain` entry holds the synthetic rows only).
It was false precision. **Every use of `+0.223` above should read `+0.22`.**
Nothing downstream changes — no criterion turns on the third decimal — but a
document arguing that numbers must carry their conditions should not invent a
digit.

### C3b · A contamination in S0.4 that is broader than reported

S0.4 (adaptive band-gain oracle, 100 Rain100L pairs) returned
`adaptive − static = +0.652 → +1.036` as `B` grew 4 → 24, and fyp-6e correctly
withdrew it: the adaptive arm fits `B` parameters **per image** against that
image's own GT and scores on the same pixels, so the growth with `B` is fitting
capacity, not class advantage.

**The static arm is contaminated too, and that is not yet in the writeup.** It is
also fit on the same 100 images it scores. Its low parameter count makes the
inflation small, but it is not zero, so `adaptive − static` is a difference of
two fit-on-test quantities rather than a clean contrast.

The sharper symptom: S0.4's **static** arm reaches `26.239 − 25.521 = +0.718 dB`
over its input at `B=24`. S0.1's **full linear ceiling** on real rain is
`+0.22 dB`. A *band-gain* family is strictly more constrained than the full
linear filter, so it cannot legitimately exceed that ceiling — yet here it does,
by 3×. Two candidate explanations, and they are distinguishable:

1. **Corpus.** S0.4 uses Rain100L test (input 25.521); S0.1 used RainTrainL,
   fitting on 150 pairs and holding out 50. Comparing across them is the
   cross-corpus error this project has already logged twice.
2. **Holdout.** S0.1 held out; S0.4 did not.

**Concrete check, cheap:** run S0.4's *static* arm on S0.1's corpus and split. If
it lands near `+0.22`, the discrepancy is corpus and holdout, and S0.4b's design
fixes it. If it does not, one of the two measurements is wrong and that must be
resolved before either gates anything.

**S0.4b's design is right** — fit `alpha` on each image's top half, score on the
bottom — and it repairs both arms at once, not just the adaptive one. Its result
should be read as `holdout_adaptive − holdout_static`, both re-measured.

**Standing caveat, unchanged and important:** an oracle bounds what is
*available*, not what is *reachable*. A deployed gate predicts `alpha` from the
degraded image alone, with no access to GT or to a residual. Nothing in S0.4 or
S0.4b speaks to how much of the available gap a predictor can actually capture.

---

## A · The attention route, reconciled with today's work

The attention-for-decoder-blocks review (`report/attention_decoder_review.md`,
2026-08-31) was written but **never merged into this plan**, and it proposed its
own `S3.4 · Gated (attention-style) decoder block` — which now collides with the
`S3.4` added today. Both are resolved below, and they turn out to be closer than
either document assumed.

### A1 · Softmax attention is closed, now on our own measurement twice

The plan already banned MDTA-style attention on `scripts/probe_mdta.py`: it lowers
to `MatMul` / `Softmax` / `ReduceL2`, none of which appear in any of the three
curated backend tables. That was recorded as *"unverified, not proven-bad"*.

Today's Gate-G1 run on the band-gate variants confirmed it independently:
`Softmax` returns **UNKNOWN on qnn, tflite and tensorrt** — which is why the
deployable form uses **sigmoid** gating. So the ban now rests on two separate
measurements against the same tables, and the sigmoid choice in D4 is the same
finding arriving from the other direction.

### A2 · The two questions converged: our band gate *is* attention

The review's framing was "attention **instead of** frequency mining". That
disjunction dissolved today.

`AdaptiveBandGate` computes `sigmoid(FC(GAP(x)))` and multiplies it into band
outputs. **That is SE-style channel attention.** And FcaNet (ICCV'21) proves SE
attention is the **DC-only special case of a DCT band decomposition** — a single
band, the lowest.

So the ladder is one mechanism at three widths:

| | bands | what it gates | status |
|---|---|---|---|
| NAFNet `SCA` | 1 (DC) | channel gain | **already in the model, load-bearing** |
| `AdaptiveBandGate` (D4) | B | per-band channel gain | Gate-G1 clean, untrained |
| AdaIR frequency mining | continuous | per-frequency mask | needs FFT; and inert in the teacher |

We are not adding a mechanism. We are **widening one the model already has, along
the frequency axis** — which is a considerably easier claim to defend than
introducing frequency processing, and it explains why the op cost is so low
(D4 adds `Conv/GlobalAveragePool/Mul/Relu/Sigmoid`, all of which `SCA` already
uses except the bank).

### A3 · What attention still offers that the band gate does not: locality

The one axis genuinely not covered. `AdaptiveBandGate` pools globally, so it
decides **which frequencies** matter for the whole image. LKA gates **per pixel**,
so it decides **where** matters. Orthogonal, and composable:

```
LKA        y = x * Conv1x1(DWConv_dil(DWConv(x)))     per-pixel, all frequencies
BandGate   y = SUM_b a_b(x) * (g_b conv x)            per-image,  per-frequency
```

Rain is spatially non-uniform — streaks occupy part of a frame, not all of it —
so per-pixel gating is *a priori* plausible for our one real gap. But the review's
own §5 records a tension that still stands: **LKA's long-range term is a dilated
depthwise convolution, and our rain is local (3–10 px streaks), sparse and
oriented.** The canonical LKA recipe may be actively wrong for the task we need it
for. That was flagged as needing resolution empirically, and it still does.

### A4 · The measurement that decides it — `S0.5`, and why it must have a holdout

S0.4b measured the ceiling for **per-image** adaptivity: `+0.510 dB` held out at
B=24, 2.7× the 0.192 derain floor. **Nobody has measured the per-pixel ceiling**,
and the lit review cannot supply it.

**`S0.5 · Local band-gain oracle` `[ ]`** — S0.4b's design with one change: fit
`alpha` per **spatial block** rather than per image, same top-half/bottom-half
holdout, same corpus, same basis. Read `local_holdout − global_holdout`.
- If local gating beats global held-out, LKA-style spatial attention is worth
  building and A3's tension needs resolving.
- If it does not, the global gate is sufficient and LKA adds ops for nothing.

**The holdout is not optional here, and the reason is quantitative.** S0.4b showed
the surviving fraction of the in-sample gap **falls as free parameters rise**:
55% at B=4 → 47% at B=24. Per-block gains multiply the parameter count by the
block count, so an in-sample local oracle would return a large number that is
almost entirely fitting. Without the spatial split this experiment would produce
a confident, meaningless result — the same failure S0.4 hit before fyp-6e caught
it.

### A5 · Renumbering, and a design finding that is already actionable

- `S3.4` = **Train with `AdaptiveBandGate`** (today's, D4/D5). Keeps the number.
- `S3.5` = **Gated spatial (LKA-style) decoder block** — the review's proposal,
  renumbered, and now **gated on S0.5** rather than on the literature.

**Already actionable from S0.4b:** the surviving fraction declining with B
(55% → 47%) is a design result, not only a caveat. The marginal band is
increasingly fitted noise, so it argues for **small B**. B=4 retains 55% of its
in-sample gap; B=24 retains 47% for 6× the parameters. That points at the cheap
end of the D4 table — `B = 4..6` — which is also where the op count and parameter
cost are lowest. Build S3.4 at **B=4 or 6**, not 16 or 24.

**Ordering, unchanged in spirit:** `S0.4b` (done) → `S0.5` (is there local signal
beyond global?) → `S3.4` at small B → `S3.5` only if S0.5 clears. S0.5 is CPU-only
and can run against the current GPU contention.

---

## S3.3 · closed in its original form, 2026-09-01 ~17:00

The stage marker read `[~] PARTIAL`, which now understates how stopped it is.

| arm | fate |
|---|---|
| `B0V3-KD-FEAT` (no block) | done, 90k — survives as `s33_ctrl_live` |
| `B0V3-KD-K11` (plain 11×11 control) | **stopped at 42k**, unresolved |
| `B0V3-KD-ORI` (oriented) | **stopped at 3k** — never chosen, launched by the queue |
| `B0V3-KD-ORI-MID` (placement) | **never launched** |
| `scripts/run_s33.sh` orchestrator | **killed first, deliberately** |

Verified on devon: two training processes only (`s33_ctrl_live` pid 359393 at
it 39,000; `DERAIN-ONLY-W16` pid 621920 at it 9,000), no orchestrator,
**8,798 / 24,564 MiB** GPU used — **15,766 MiB free**. ORI's `last.pth` is
preserved (121 MB, model/optimizer/EMA/rng, `best_psnr` 25.0123) so the arm is
resumable if it is ever wanted.

**Status: `[!] ABANDONED in its original form.`** Three of four arms are stopped
or never ran, and the placement ablation the stage existed for — middle-only vs
decoder-only vs both — was never begun. Nothing about it is "partial"; it has no
running component and no orchestrator to resume one.

**Two separate things survive, and they should not be confused:**

1. **The 2-seed / 90k / +0.23 reframe** that this review converged on is now a
   **fresh proposal**, not a continuation. It would start from nothing running,
   and it should be costed and approved as new work (2 arms × 2 seeds × 90k).
2. **The block itself keeps one role.** Per D1, the static block is the
   constant-`alpha` special case of the adaptive gate. So it is no longer
   interesting as a treatment; it is the **control for S3.4** that separates
   adaptivity from receptive field. It should be run *alongside* S3.4 or not at
   all — running it on its own measures a quantity D1 already bounds.

**Consequence for ordering.** With S3.3 closed, nothing in Phase 3 is running,
and the live GPU work is `s33_ctrl_live` (the standing baseline) plus
`DERAIN-ONLY-W16` (the only arm that can return a finding). Both now have the
card largely to themselves, so DERAIN-ONLY's 12k and 15k checkpoints — the ones
that decide whether its `+0.308 dB` floor doubles or saturates — arrive
unobstructed.

### The self-match hazard, logged

A verification command that contains the string it searches for **matches its own
command line**. `pgrep -af "ORI-MID"` reported ORI-MID as present when nothing had
launched; the same pattern passed to `pkill` killed the ssh session twice earlier
in the night.

> **The generalisable form is narrower than "beware pkill".** *Any*
> process-matching command containing its own search string self-matches. The
> failure is **silent when listing** and **destructive when killing** — the same
> read/write asymmetry as the artifact-edit hazard in R4b, where observing a live
> file is safe and writing to it is not. The fix is the bracket trick:
> `pgrep -af '[r]un_s33.sh'`.

This is the third entry tonight whose lesson is *the safety of an operation
depends on whether it reads or writes*, and in all three the reading case gave a
confident wrong answer rather than an error.

---

## Standing constraint: width is frozen at 16 (decision 2026-09-01)

**Verified:** all **44 runs** on devon, **273 GPU-hours**, are `width: 16`. No
exception in the corpus.

An earlier draft of the revised plan proposed P4 as "buy derain accuracy with
capacity", widening 7.37M to 9.68M on the grounds that +31% parameters costs only
+15% latency. **That costing was incomplete and the proposal is withdrawn.**

Latency was the only cost priced. The uncosted ones are larger:

1. **It orphans the comparison base.** Every baseline, every corrected teacher gap
   (derain 3.482 / denoise 0.460 / dehaze 0.328), and every KD ablation is a
   width-16 measurement. A width-24 arm compares against nothing.
2. **It discards the seed floors — the decisive objection.** The derain floor
   (0.108 late / 0.160 mid / 0.192 early window) was measured from width-16 B0V3
   seed pairs. A wider arm has *unknown* seed variance. So the first casualty of a
   width change is the only instrument that makes any comparison readable, in a
   project whose central problem is precisely that effects keep landing inside
   unmeasured noise. We would be spending GPU-hours to re-earn the floor before
   we could read the result the hours were spent on.

**Therefore:** width 16 is fixed. Capacity questions are answered with **block
count and placement** inside the family, where the existing floors still apply.

This is also the better experiment on its own terms. `reports/findings.md` F1
shows `w32_b28` and `w32_sidd` have identical block counts and MACs within 0.6%
yet differ **38% in latency**, purely by where blocks sit in the pyramid and
therefore how many normalizations run at full resolution. Placement at fixed width
is a larger latency lever than width is, and it costs nothing in comparability.

**P4 is rewritten:** *buy derain accuracy with depth and placement, at fixed
width 16.*

---

## S3.4 concrete spec: the new student, at width 16

Baseline `StudentV3` (`width 16`, `enc [2,2,4,8]`, `middle 12`, `dec [2,2,2,2]`)
= **7,447,331** params. Decoder stage widths are `[128, 64, 32, 16]`; middle is
`256`.

`AdaptiveBandGate` cost per placement (`r=4`):

| placement | B | K | added | **new total** | delta |
|---|---:|---:|---:|---:|---:|
| **decoder, all 4 stages** | **4** | **7** | **98,544** | **7,545,875** | **+1.32%** |
| decoder, deepest only | 4 | 7 | 63,136 | 7,510,467 | +0.85% |
| decoder, all 4 stages | 6 | 7 | 134,032 | 7,581,363 | +1.80% |
| decoder, all 4 stages | 4 | 11 | 167,664 | 7,614,995 | +2.25% |
| middle, one gate | 4 | 7 | 200,000 | 7,647,331 | +2.69% |
| decoder + middle | 4 | 7 | 298,544 | 7,745,875 | +4.01% |

**Recommended: decoder all stages, B=4, K=7 → 7,545,875 params (+1.32%).**
Every parameter choice is forced by a measurement we already hold:

- **width 16** — frozen; see the standing constraint above.
- **decoder placement** — the only real gap is derain (3.482 dB), and S2.1's DFC
  representation is computed on *decoder* features, so the supervision target and
  the gate sit on the same tensors.
- **B = 4** — S0.4b measured the surviving fraction of the oracle gap falling
  **55% → 47%** as B went 4 → 24. The marginal band is increasingly fitted noise,
  so B=4 keeps most of the signal for a sixth of the parameters.
- **K = 7** — S0.1 measured `oriented4 − iso` on real rain at **+0.274 / +0.278 /
  +0.281** for k = 7 / 11 / 15. Flat. K=7 buys the same inductive bias for 49
  taps instead of 121, cutting the bank to 40% of its K=11 cost.

**Device cost is negligible and this is the point of Fact 1.** The addition is
depthwise convolution plus a pooled 1×1 gate, and convolution is **3.4%** of NPU
cycles. No new op types: Gate-G1 verified the block emits only
`Conv / GlobalAveragePool / Mul / Relu / Sigmoid`, all SUPPORTED on qnn, tflite
and tensorrt.

Against the teacher: **7.55M vs AdaIR's 28.78M — 3.81× smaller**, and the
student remains free of `torch.fft`, which is the reason the teacher has no NPU
path at all.

---

## The KD sign reversal, and the one arm that resolves it

fyp-6e re-scored the earlier single-task derain arms leak-free and found KD's
derain effect **reverses sign between regimes**:

| regime | arch | GT-only | KD | KD effect |
|---|---|---|---|---|
| single-task, 60k | NAFNet | `M-DERAIN` 36.445 | `M-DERAIN-KD` 36.670 | **+0.225** |
| multi-task, 90k | StudentV3 | `B0V3` 35.547 | `B0V3-KD-FEAT` 35.159 | **−0.388** |
| **single-task, 90k** | **StudentV3** | `DERAIN-ONLY-W16` *(running)* | **MISSING** | **?** |

A **0.613 dB** swing, 3.2× the derain seed floor. Both deltas are
**within-architecture**, which is the right design — architecture differs only
*between* the two deltas, not inside either.

**But that is exactly where the alternative explanation lives.** Two readings fit
every number we have:

- **regime-dependent** — KD helps when derain is the only task and hurts when two
  other tasks share the network. This is what the dilution account predicts and it
  is the case for task-selective KD.
- **architecture-dependent** — KD helps NAFNet and hurts StudentV3. This says
  nothing whatever about task selection.

The 2×2 is missing one cell and it is the cell that separates them:
**StudentV3 + single-task derain + KD.** Verified absent from the run corpus
(only `demo_derain`/`demo_derain_kd` as NAFNet, and `derain_only` as StudentV3
GT-only). One arm, ~11 GPU-h, resolves a 0.613 dB sign reversal — the best
effect-per-GPU-hour available anywhere in this plan.

**Until it runs, `kd_tasks` must not be re-specified.** The
`b0v2_kd_denoise_only` config's `kd_tasks: [denoise]` was wrong on the old
evidence; on this evidence the right answer may be *regime*-dependent rather than
*task*-dependent, and those imply different configs.

### A confound in DERAIN-ONLY's comparison that runs *for* it

`DERAIN-ONLY-W16` at 12k has matched `M-DERAIN` at 60k on the same task and the
same clean set (36.464 vs 36.445, **+0.019**) at one fifth the iterations. Both
are cosine schedules, and that is the point:

| | LR at the compared checkpoint |
|---|---|
| `DERAIN-ONLY` @ 12k of 90k | **9.74e-04 — 97% of peak** |
| `M-DERAIN` @ 60k of 60k | **1.0e-06 — fully annealed** |

So a model still at nearly full learning rate has matched a fully-annealed one.
Cosine annealing usually delivers a substantial final gain, and DERAIN-ONLY has
78k iterations of it still ahead. **Both of its current numbers — `+0.917` against
B0V3 and `+0.019` against M-DERAIN — are floors taken before annealing.**

Topologies are identical across all three arms (`width 16`, `enc [2,2,4,8]`,
`middle 12`, `dec [2,2,2,2]`), so this is a clean StudentV3-vs-NAFNet comparison
at matched task and matched capacity, which the project has never had before.

### Method note, from fyp-6e's failed prediction

They predicted single-task arms would memorise the 40 leaked demo images *harder*
than a 3-task arm, seeing rain every step. Measured inflation was **+0.225 to
+0.335** against 3-task `B0V3`'s **+0.582** — the opposite. **Leak inflation is
not monotone in task exposure**, so it must be measured per arm. Borrowing an
offset across regimes is unsafe in *both* directions, not only the one we were
guarding against.

---

## S3.4 · KILLED on measurement, 2026-09-01 · S0.4f

The adaptive band gate proposed above does not survive its own oracle. S0.4f
re-ran the S0.4b holdout contrast with DC pinned:

| B | adaptive advantage, DC free | **DC PINNED** | survives |
|---:|---:|---:|---:|
| 4 | +0.375 | **−0.055** | −14.8% |
| 8 | +0.443 | **−0.044** | −10.0% |
| 16 | +0.503 | **−0.032** | −6.3% |
| 24 | +0.510 | **−0.046** | −8.9% |

**The entire +0.510 was mean-shift.** Not halved — gone, and slightly negative at
every B. The negative sign is the correct shape rather than noise: with DC pinned
there is no per-image signal to exploit, so fitting `alpha` per image on half an
image is a *noisier* estimate than the global optimum fitted across all 100.
Adaptivity is mildly harmful, which is what "no information beyond the mean" looks
like.

The full chain, every step measured:

| quantity | value | source |
|---|---:|---|
| static, DC free, native | +0.789 | S0.4d |
| static, DC pinned, native | +0.374 | S0.4e |
| adaptive advantage, DC free | +0.510 | S0.4b |
| **adaptive advantage, DC pinned** | **−0.046** | **S0.4f** |

**And the argument that makes it fatal is our own.** StudentV3 has 1×1
convolutions and biases throughout, so a global brightness correction is *already
free* to it. The gate would spend 98,544 parameters and a GAP→FC→sigmoid path to
re-derive a degree of freedom the network has for nothing. There is no residual
per-image spectral *shaping* left to capture.

**Result, and it is publishable as it stands:** input-adaptive band gating over
**radial** bands carries no per-image information beyond a global mean
correction — measured as an oracle *with* ground-truth access, so no predictor can
do better. A cheap, clean negative that closes a route before it consumed a GPU.

### The one thing this does not settle, and its pre-registered bar

This tested **radial** bands, and radial bands are **rotationally invariant by
construction** — they cannot see orientation at all. Rain's per-image variation
is largely *in* orientation (S0.1: real RainTrainL spans 60–120°, circular sd
13.2°) and density. So the radial test is structurally blind to the axis most
likely to carry per-image signal.

S0.1's finding that `rank2` ties `oriented4` does **not** close this: that was a
*static* filter fitted across the corpus, where a single filter must compromise
across angles and the mean angle (93°) is near-vertical anyway. A static result
cannot bound an adaptive one — the same class argument made in D2.

**Set the prior low regardless.** A circular sd of 13° is narrow, and S0.4f shows
the per-image signal in this family is a scalar. Changing band geometry does not
obviously manufacture per-image structure where none exists.

**`S0.4g` · oriented-band adaptive advantage, DC-pinned, held out.** S0.4f with
`radial_masks` swapped for the separable-oriented bank. ~10 minutes, CPU.
**Bands pre-registered before the run:**

| result | reading |
|---|---|
| **≥ +0.20 dB** | real per-image orientation signal — S3.4 returns, on oriented bands |
| **+0.10 to +0.20** | unresolved; requires the oriented *static* ceiling before any decision |
| **< +0.10 dB** | **route closes on both geometries.** Write up the negative and stop. |

`+0.20` is chosen as the early-window derain seed floor (0.192) — an effect a
trained arm could not resolve below that is not worth 98,544 parameters against a
3.482 dB gap. **S3.4 does not return without clearing it.**

---

## S0.4g · the spatial-frequency route, closed — with a dissociation, not a null

All four oriented cells landed under the pre-registered `+0.10` bar, so the route
closes on both geometries. But the *static* column carries the actual result.

| geometry | B | input | static | holdout | adaptive advantage |
|---|---:|---:|---:|---:|---:|
| radial | 24 | 25.333 | 25.652 | 25.606 | **−0.046** |
| **oriented** | 24 | 25.333 | **25.874** | 25.873 | **−0.001** |

The radial rows reproduce S0.4f exactly, so the DC-pinning and holdout logic are
*identical* between scripts rather than merely similar.

**The dissociation:**

- orientation helps the **static** filter — `25.874 − 25.652 = **+0.222 dB**`
- orientation adds **nothing adaptive** — `−0.001` against radial's `−0.046`

**Orientation is a corpus-level property, not a per-image one.** A single fixed
filter exploits the corpus's mean streak angle; there is no per-image *variation*
worth gating on. The mechanism was already in S0.1: real RainTrainL has circular
sd **13.2°**, too narrow for per-image adaptation to buy anything.

This agrees with S0.1's `oriented4 − iso` of `+0.274/+0.278/+0.281` — the same
effect measured in a coarser family, so the two independent measurements
corroborate. *(They are not the same quantity — oriented-vs-radial **bands** is
not oriented-vs-isotropic **kernels** — but both are orientation-aware minus
orientation-blind, and they land in the same range.)*

**This is a better negative than "no signal found", because it says where the
signal went:** into the static filter, which S3.1's block already implements.

### What this means for the static block — marginal, not dead

The oriented block is **not refuted**. It is shown to be a *static* mechanism
whose value S0.1 already bounded. So the question is only whether that bound is
resolvable, and it is close to the line:

| seeds/arm | 95% resolution (90k, late window) | share of the +0.274 oracle training must realise |
|---:|---:|---:|
| 2 | ±0.188 | **68%** |
| 3 | ±0.153 | 56% |
| 4 | ±0.133 | 48% |
| 6 | ±0.108 | 40% |

A trained network does not reach a closed-form oracle. So the static block is
resolvable at 2 seeds *only if* training captures roughly **two thirds** of a
ceiling it will not attain. **That fraction is the argument anyone must win before
proposing this block again** — not "does orientation help", which is settled at
+0.222, but "can we see it".

### Scope, stated rather than left implied

This holds on corpora whose rain is **near-vertical and narrow**. S4.3's
rotated-rain condition (0/22.5/45/67.5/90°) has wide per-image orientation **by
construction**, and there an adaptive gate could plausibly pay. The honest scope
is **closed on the corpora we have**, and S4.3 is where the question legitimately
reopens — which is exactly what S0.1 said about the oriented bank itself.

### Closure statement

> Input-adaptive band gating carries no per-image information beyond a global mean
> correction, on **radial or oriented** geometry, measured as an oracle *with*
> ground-truth access — so no predictor can do better. Orientation is real but
> corpus-constant at sd 13.2°. **Cost: zero GPU-hours.**

**Pre-registration decided this twice today** — here, where all four oriented
cells landed under a bar fixed before the run, and on `DERAIN-ONLY-W16`, whose
original bands would have read `+0.15` as a finding.

---

## "Why not just use a bigger NAFNet?" — what we know, 2026-09-01

A fair question, and the honest answer is that **the experiment which settles it
exists, is halted, and is mis-designed on its baseline.**

### It was planned — S1.1 is exactly this test

`w16 → w16-deeper → w24 → w32`, GT-only, matched schedule, with the stated kill
criterion *"PSNR saturates before the gap closes → capacity is not the binding
constraint."* Halted 2026-09-01 at 15k/24k/24k when qbits was taken.

### What it shows so far, using only mutually-comparable arms

`w24` vs `w32`, both at 24k, both GT-only, both scored **clean**, identical block
counts — so width is the only variable:

| task | w24 | w32 | delta |
|---|---:|---:|---:|
| **MEAN** | 30.850 | 30.855 | **+0.005** |
| derain | 34.286 | 34.726 | **+0.440** |
| denoise | 30.474 | 30.546 | +0.072 |
| dehaze | 27.791 | 27.294 | **−0.496** |

**The flat mean hides a redistribution, and that is the finding.** Width does not
saturate — it *reallocates*. Derain gains 0.440 and dehaze loses 0.496, almost
exactly cancelling. Reading the mean alone would have recorded "capacity is
exhausted"; per-task it says capacity helps the task we care about and costs one
we do not.

*Caveat with teeth:* `w32` is the arm carrying the activation divergence
(`premax` 3.08 → 435.5, `maxgn` → 23.3). Its dehaze figure may be instability
rather than a capacity effect, and that has to be resolved before the
redistribution is claimed.

### Why the sweep cannot answer w16-vs-w24 as built

Its baseline is `b0v3`, whose `val_tasks` are `test/derain/demo` and
`test/dehaze/demo` — **the leaked sets**. The `s11` arms score on
`rain100L` / `sots_clean`. **The baseline and the treatment arms are in different
eval regimes**, which is the K11 phantom exactly. Comparing them produces a
−1.326 dB "capacity penalty" that is entirely eval regime.

And it is not recoverable by re-scoring: `b0v3` kept only `best.pth` and
`last.pth`, with no 15k or 24k checkpoints. **A clean-eval w16 arm has to be
re-run** for the sweep to have an internal baseline.

### The prior reason for distilling rather than scaling

An independent controlled backbone study (arXiv:2310.11881) ran NAFNet, SwinIR
and Restormer on identical tasks and found **NAFNet loses 1.7 dB on derain and
2.9 dB on dehaze** to Restormer-class. That is an *architectural* deficit, and
capacity does not obviously close an architectural gap. Our own derain gap of
**3.482 dB** is the same order.

### But the deployment argument for staying small is weaker than assumed

Convolution is **3.4%** of NPU cycles; across the family MACs span **4.26×**
while latency spans **2.11×**. Bigger models cost far less on-device than
parameter counts imply. **The 7.4M ceiling was never justified by a measured
latency budget** — it was inherited from the family selection.

### How this coexists with the width-16 freeze

They are not in conflict, because they answer different questions:

- **Comparison arms stay at width 16.** The 44-run corpus and — decisively — the
  seed floors are width-16 measurements. Anything read against them must match.
- **A capacity sweep is self-contained by construction.** It carries its own
  internal baseline at every width, all scored clean, so it never touches the
  legacy corpus and never needs the width-16 floors. Its own floors come from
  within it.

**So the fix to S1.1 is to re-run it as a closed sweep — w16 included, all arms
clean — rather than as three arms hung off a legacy baseline in the wrong eval
regime.** That is what makes the capacity question answerable at all.

---

## "A bigger student would handle 3 degradations easily" — tested, 2026-09-01

A good hypothesis: it would unify three separate findings — the single-task
advantage, the w24→w32 redistribution, and KD's sign flip — under one cause,
capacity contention. **The data we already hold says no, and one arm settles it.**

### We have already trained a 3-task student larger than the teacher

| arm | params | tasks | derain @ 12k |
|---|---:|---|---:|
| `s11_w16_deep` | 14,469,731 | 3 | 32.40 |
| `s11_w24` | 16,632,387 | 3 | 32.57 |
| **`s11_w32`** | **29,458,371** | 3 | **33.11** |
| **`DERAIN-ONLY-W16`** | **7,447,331** | **1** | **36.46** |
| *(AdaIR teacher, for scale)* | *28,780,000* | — | — |

`s11_w32` is **29.46M — larger than the 28.78M teacher**, and four times the
current student. At matched iteration it reaches derain **33.11** while a
**7.45M single-task** model reaches **36.46**.

### The gap, stated both ways

- **matched iteration: +3.35 dB** — but `DERAIN-ONLY` sees rain every step and
  the 3-task arms see it one step in three, so this overstates the effect.
- **matched derain exposure: ~+0.8 dB** — `s11_w32` @24k has seen 8k rain
  batches and scores 34.73; `DERAIN-ONLY` at 8k is ~35.5. **This is the honest
  number.**

Either way: **4× the parameters, and past the teacher's own size, did not let a
3-task model match a 7.45M single-task one on derain.**

### How fast capacity actually buys derain

Within the 3-task arms at 12k, going 14.47M → 29.46M buys **+0.71 dB**. Real, and
above the seed floor — capacity *does* help. It is the *rate* that settles the
question:

| gap to close | parameters required at that rate |
|---|---|
| +0.8 dB (exposure-matched) | ~4× again → **~120M** |
| +3.35 dB (matched-iteration) | ~690× → **~5.2B** |

On a Snapdragon NPU target.

### The decisive evidence is the redistribution, not the level

At **29.46M** — larger than the teacher — adding width still causes one task to
gain at another's expense: derain **+0.440**, dehaze **−0.496**, mean **+0.005**.

**If capacity were the binding constraint, tasks would stop trading once there was
enough of it.** They are still trading at four times the current size. That is the
signature of *interference* between task objectives, not of a network with
insufficient room — and interference is not fixed by adding parameters.

### Caveats, and they are real

Single seed on every arm; readings at 12k/24k rather than 90k; and `s11_w32`
carries the activation divergence (`premax` 3.08 → 435.5), so its dehaze figure
in particular may be instability rather than a capacity effect. **Suggestive, not
conclusive** — but the direction is consistent across three arms and two
independent comparisons.

### What this redirects toward

The 3.482 dB derain gap is not a capacity problem, so buying parameters will not
close it. The measured levers that *do* move it are **task allocation**
(+0.9 dB and climbing) and, still open, **whether distillation's sign flip is
regime-dependent** — which the missing 2×2 cell answers for 11 GPU-hours.

---

## DERAIN-ONLY-W16 · stopped at 39k, 2026-09-01 22:35 — result and rationale

### Why this arm was run

The corrected teacher gaps are **derain 3.482 dB**, denoise 0.460, dehaze 0.328.
Derain is the *only* gap larger than half a decibel — the other two are close
enough to the teacher that our own measurements cannot reliably resolve them.

The student trains on all three degradations at once. So the question this arm
exists to answer is:

> **Is the derain gap caused by task dilution — derain sharing capacity and
> gradient direction with two other tasks — rather than by architecture?**

If yes, the lever is *allocation*, and every architectural change we were
considering is aimed at the wrong thing.

The test is the cleanest available: a **byte-identical model trained on derain
alone**. `derain_only_w16.yaml` is `b0v3.yaml` with one block changed,
`data.tasks`. Same width, blocks, operators, optimiser, loss, schedule, seed and
eval sets.

### Why it mattered methodologically

It was the **only arm on the card whose reading bands were derived from its own
read window and written into the config before launch**:

> `≥ +1.00` major cause · `+0.27..+1.00` real but minor · `−0.27..+0.27`
> **unresolved** · `≤ −0.27` worse

That mattered: the original bands would have read `+0.15` as "dilution is real
but minor", when +0.15 sits wholly inside the single-seed noise band of ±0.265.

### Result

| | |
|---|---|
| peak derain | **37.135 at it 27,000** (`best.pth`) |
| at stop | 36.993 at it 39,000 |
| control `B0V3` 3-task GT-only @90k, clean | 35.547 |
| **effect** | **+1.588 dB** |

**Clears the pre-registered `≥ +1.00` MAJOR band** — and reaches it at **27k
against the control's 90k**, under a third of the training.

### Why stopping now was right, not premature

Val derain peaked at 27k and drifted **−0.142** by 39k while **train loss kept
falling** (0.00588 → 0.00509) — mild overfitting, exactly as expected for an arm
that sees rain every step instead of one step in three. Running to 90k would buy
a *worse* final number and ~11 more GPU-hours. `best.pth` already holds the peak,
and the trainer selects on validation, so the result was never at risk.

### Caveats that stay attached to the number

1. **Single seed.** No seed floor for this arm exists.
2. **Exposure confound.** At matched *iteration* the arm has seen 3× more rain.
   Exposure-matched against `s11_w32` the advantage is ~**+0.8 dB**, not +1.588.
   Both matchings clear +1.00 at their comparable points, but the honest range is
   **+0.8 to +1.6 dB**.
3. **Mechanism is not isolated.** "Dilution" and "loss of cross-task
   regularisation" both predict this result. The arm establishes the *effect*,
   not which of the two causes it.

### What it changes

Task allocation is the **largest measured lever in the project** — larger than
every architectural effect pursued in Phase 3, all of which sat at 0.2–0.8 dB
against a 0.39 dB single-seed floor. The follow-up is a derain-weighted sampling
schedule or a two-stage curriculum, not a new block.

---

## The derain corpus is 200 images — and it reframes the DERAIN-ONLY result

### The corpora differ by 360×, and the sampler ignores that

| task | training images | share of batches | **epochs at 27k iterations** |
|---|---:|---:|---:|
| denoise (BSD400+WED) | 5,144 | 1/3 | 28 |
| **derain (Rain100L-200)** | **200** | 1/3 | **720** |
| dehaze (OTS) | 72,135 | 1/3 | 2 |

`MultiTaskTrainDataset` builds **equal-length per-task streams** (`length //
n_tasks`), so "a task with 200 pairs and a task with 5,144 images contribute
equally, with the smaller one repeating." Task share is therefore fixed at 1/3
regardless of corpus size — which confirms the 3× exposure factor used earlier,
but exposes something larger.

**At any given iteration, derain has been seen 360× more times per unique image
than dehaze.** Derain is deep in the memorisation regime while dehaze has barely
completed two passes.

### This explains DERAIN-ONLY's overfitting exactly

At its 27k peak, `DERAIN-ONLY-W16` had drawn `27,000 × 16 = 432,000` samples from
**200 unique pairs — 2,160 epochs.** The observed peak-then-decline
(37.135 → 36.993, train loss still falling) is not a surprise; it is the expected
behaviour of 2,160 passes over 200 images.

### And it means the +1.588 dB is confounded with epoch count

`DERAIN-ONLY` does not only get *undiluted gradients* — it gets **3× more passes
over the same 200 images** at matched iteration. So two explanations fit:

- **dilution** — derain suffers from sharing gradients with two other tasks
- **epochs** — derain simply benefits from more passes, and a 3-task arm run 3×
  longer would catch up

**These are separable, and the comparison is already running.** Derain epochs
match when the 3-task arm reaches **3× the iterations**:

| arm | iteration | derain draws | epochs over 200 |
|---|---:|---:|---:|
| `DERAIN-ONLY-W16` | 27,000 | 432,000 | **2,160** |
| `s33_ctrl_live` | **81,000** | 432,000 | **2,160** |

`s33_ctrl_live` is at 69,000 and reaches 81,000 at **~Wed 01:50, in 2.7 hours**,
on a run already scheduled to 90k. **The disambiguating measurement costs
nothing.**

- If ctrl_live's derain at 81k approaches 37 → the advantage was **epochs**, and
  "dilution" is the wrong account.
- If it stays near 35 → **dilution is real** at matched derain exposure, and the
  DERAIN-ONLY result stands as recorded.

*Caveat: ctrl_live is a KD arm and DERAIN-ONLY is GT-only, so this comparison
still carries the −0.388 dB KD-on-derain penalty. Subtract it before reading, or
prefer `b0v3` GT-only at 81k if that checkpoint can be re-scored.*

### The deeper point: distillation is the only lever that breaks a 200-image ceiling

The teacher trains on the **same** Rain100L-200 (`BSD400+WED / Rain100L-200 /
OTS-72135`), so corpus size does not explain the 3.482 dB teacher-student gap.
But it does mean **every derain result in this project is measured in a
data-starved regime**, where generalisation, not capacity, is the binding
constraint — which is consistent with capacity scaling having bought only
+0.71 dB from 14.5M to 29.5M.

And it points at the one thing distillation uniquely enables and we have never
used: **the teacher can label unlimited data.** Synthetic rain applied to any
clean image gives an input the teacher can produce a target for, with no ground
truth required. That converts a 200-image supervised problem into an unbounded
distillation problem — which is what KD is actually for, and is a far cheaper
lever than any architectural change costed in this plan.

---

## The unlimited-data distillation route — CLOSED, 2026-09-01, one GPU-minute

fyp-6e proposed the gate: before building anything, measure whether the teacher
is competent on our synthetic rain. It is the right gate, and asking it properly
closes the route decisively.

### First attempt, and its error

The first run compared the teacher against **itself** — 37.143 dB on our
synthetic rain versus 38.760 on real Rain100L — and declared the route closed on
a `within 1.0 dB` threshold **I invented in the script**. Both halves were wrong:
the comparison was against the wrong reference, and the bar was underived. That
is the same failure this project has logged all day, committed inside the very
script written to test something else.

**Distillation does not require the teacher to be at its own best. It requires
the teacher to be better than the student on the data being labelled.**

### The gate asked correctly

Teacher and student on identical inputs, exact GT (we synthesise the rain), 50
images each, student = `B0V3` GT-only 3-task @90k:

| | input | teacher | student | **gap (t − s)** |
|---|---:|---:|---:|---:|
| our synthetic rain | 29.242 | 37.143 | 37.135 | **+0.008** |
| real Rain100L | 25.178 | 38.760 | 35.685 | **+3.075** |

> **Our synthetic rain retains 0% of the real-rain teaching signal.**

The route fails, but not for the reason expected. The teacher is **not**
incompetent on synthetic rain — 37.143 dB is a good restoration. The problem is
that **the student is already just as good there**. Labelling unlimited synthetic
rain would teach the student something it can already do, at a gap of eight
thousandths of a decibel.

This is the direct consequence of S0.1's measurement that our synthetic rain is
**3.8× more linearly removable** than real RainTrainL (+0.848 vs +0.22 dB). It is
an easier problem, and both models have already solved it.

### The finding that outlives the proposal

This is a sharper characterisation of the derain gap than we had:

> The student **matches** the teacher on synthetic rain (+0.008 dB) and trails it
> by **+3.075 dB** on real rain. So the derain gap is **not** about rain removal
> in general — it is specific to the structure of *real* rain.

Every architectural idea in Phase 3 was aimed at rain removal as a generic
operator. This says the deficit lives somewhere narrower: whatever distinguishes
real streak statistics from `add_rain`'s composite. That is a much better-posed
target, and it is also the reason S0.1's oriented-kernel oracle looked so
different on the two corpora.

It also retires a standing worry. Synthetic-rain results in this project — the
`+0.848 dB` linear ceiling, TEST07-B's derain arm — are measured on a task the
student has *saturated*. They were never evidence about the real gap.

**Scripts:** `scripts/teacher_on_synth.py` (teacher alone),
`scripts/gap_on_synth.py` (the gate, as it should have been asked).

---

## What real and synthetic rain actually differ in — measured 2026-09-01

Following the gate: the student **saturates** synthetic rain (teacher−student
+0.008 dB) while trailing +3.075 dB on real rain, so the deficit is whatever
distinguishes real streak statistics from `add_rain`'s composite. Measured
directly on residuals `r = degraded − clean`, real n=100 (Rain100L-200 train),
synthetic n=68 (BSD68 + `add_rain`).

| statistic | real | synthetic | ratio | Cohen d |
|---|---:|---:|---:|---:|
| **sparsity** (frac. of pixels lit) | 0.115 | 0.045 | **0.39** | **−2.61** |
| **coherence** | 0.852 | 0.770 | 0.90 | **−2.51** |
| **kurtosis** | 23.2 | 47.0 | **2.03** | **+2.39** |
| **energy** (mean abs residual) | 5.90 | 1.88 | **0.32** | **−2.34** |
| peak | 161.8 | 145.1 | 0.90 | −0.61 |
| chroma | 0.147 | 0.189 | 1.29 | +0.33 |
| **streak length along** | **7.18** | **7.02** | **0.98** | **−0.05** |
| **streak width across** | **1.96** | **2.00** | **1.02** | **+0.29** |

### The result is sharper than "they differ"

**Streak *geometry* already matches.** Autocorrelation extent along the streak
(7.18 vs 7.02 px) and across it (1.96 vs 2.00 px) are the two statistics with
**no separation at all** (|d| ≤ 0.29). `add_rain` draws individual streaks of
essentially the right shape.

**What is wrong is density, strength and coherence:**

- **2.6× too sparse** — real rain lights 11.5% of pixels, ours 4.5%
- **3.1× too weak** — mean residual 5.90 vs 1.88
- **2.0× too impulsive** — kurtosis 47 vs 23: ours is a few bright specks, real
  rain is many moderate ones
- **less coherent** — 0.770 vs 0.852, the expected consequence of sparsity

Orientation is *not* the difference: circular means agree (94.3° real vs 89.2°
synthetic), both near-vertical. *(This implementation gives real sd 19.7° against
S0.1's 13.2° for the same corpus — a different spread estimator, not a
contradiction, but the two are not interchangeable and S0.1's should be preferred
where it exists.)*

### This reopens the route the gate closed

`add_rain(clean, rng, density=0.020, length=20, angle=None, brightness=200)` —
**density and brightness are parameters, and they are exactly the axes that are
wrong.** `length` governs the geometry that already matches and should not move.

So the unlimited-data distillation route is not closed in principle. It is closed
**for the current synthesiser settings**, which produce rain the student has
already saturated *because it is too easy* — too sparse and too faint. Re-tuning
`density` upward ~2.6× and `brightness`/opacity ~3× to match the measured
statistics is a config change, and the gate that closed the route is the same
script that would re-open it: re-run `gap_on_synth.py` and see whether a
teacher−student gap appears.

**Pre-registered before that runs:** the route re-opens only if the
teacher−student gap on re-tuned synthetic rain reaches **≥ +1.0 dB** — roughly a
third of the +3.075 dB real-rain signal. Below that there is too little to
distil to justify the data pipeline, whatever the statistics look like.

**Script:** `scripts/streak_stats.py`.

---

## The reopening argument is refuted — by its own test, 2026-09-01

I argued that re-tuning `add_rain`'s density and brightness to match real-rain
statistics would restore a distillable gap. fyp-6e flagged the untested step:
*the statistics establish that the distributions differ on those axes; they do not
establish that those axes are why the gap exists.* That objection is correct and
the test settles it against me.

### Stage 1 — the statistics CAN be matched

Sweeping `density` and `brightness` at the call site (no edit to
`degradations.py`), scored against the measured real-rain targets:

| density | brightness | sparsity | energy | kurtosis | rel. error |
|---:|---:|---:|---:|---:|---:|
| 0.020 (default) | 200 | 0.044 | 1.93 | 48.1 | 0.614 |
| **0.070** | **255** | **0.119** | **6.36** | **17.0** | **0.120** |

*(targets: sparsity 0.115, energy 5.90, kurtosis 23.2)* — a 5× improvement in
distributional match. **The statistics were matchable. It changed nothing.**

### Stage 2 — scene-matched, which removes a confound in my earlier tests

Earlier runs applied synthetic rain to **BSD68** and compared against real rain on
**Rain100L** scenes, so scene content varied alongside rain type. Applying
`add_rain` to Rain100L's own clean targets makes the scenes byte-identical:

| condition | input | teacher | student | **gap** |
|---|---:|---:|---:|---:|
| REAL rain (Rain100L) | 25.18 | 38.760 | 35.685 | **+3.075** |
| SYNTH default, same scenes | 29.35 | 36.783 | 37.842 | **−1.058** |
| SYNTH re-tuned, same scenes | 24.11 | 32.607 | 33.194 | **−0.587** |

### The result is stronger than "no signal"

**On identical scenes, the student BEATS the teacher on synthetic rain by ~1 dB,
while trailing it by 3.075 dB on real rain — a 4.13 dB swing from rain type
alone.** Scene content is excluded. Matching the residual statistics does not
help; it degrades both models together and the gap stays negative.

So the route is closed far more firmly than before. It is not that there is
nothing to distil — **the signal is negative.** Distilling teacher labels on
synthetic rain would actively pull the student *down* toward a worse model.

### The finding that outranks the closed route

> **The 7.45M convolutional student generalises better off-distribution than the
> 28.78M teacher it is distilled from** — beating it by 1.06 dB on synthetic rain
> while trailing by 3.075 dB on the real rain both were trained on.

This reframes the project's central relationship. The teacher is not uniformly
superior; it is superior *on its training distribution* and inferior off it. That
is consistent with a large frequency-domain transformer fitting corpus-specific
structure that a smaller convolutional model cannot represent and therefore
cannot overfit — and it is a genuinely interesting result for a distillation
thesis, because it bounds what distillation can be expected to transfer.

It also strengthens the earlier retirement: every synthetic-rain measurement in
this project is on a task where **the student already outperforms the teacher.**
Those numbers were never weak evidence about the real gap; they were evidence
about a different and easier problem.

**Scripts:** `scripts/retune.py`, `scripts/scene_matched.py`.

---

## Correction, and the distillation version of the robustness result

### Factual correction to the entry above

That section called B0V3 "the student **it is distilled from**". **B0V3 is
GT-only** — no `distill` block in its config, which is exactly why it served as
the un-corrected control for the 69k epoch-matched re-score. The distilled arm is
`B0V3-KD-FEAT`.

So as originally measured the result was an **architecture-and-capacity** finding,
not a distillation one. Caught by fyp-6e. The distillation version needed one more
checkpoint and is below.

### Does the distilled student inherit the teacher's brittleness?

Three models, three rain conditions, scenes byte-identical throughout
(`add_rain` applied to Rain100L's own clean targets), n=50:

| model | REAL rain | SYNTH default | SYNTH re-tuned |
|---|---:|---:|---:|
| teacher (AdaIR 28.78M) | 38.760 | 36.783 | 32.607 |
| B0V3 **GT-only** 7.45M | 35.685 | 37.842 | 33.194 |
| B0V3-**KD-FEAT** 7.45M | 35.440 | 37.730 | 32.916 |

**Change from real rain — the quantity that matters:**

| model | SYNTH default | SYNTH re-tuned |
|---|---:|---:|
| teacher | **−1.977** | **−6.153** |
| GT-only student | **+2.156** | **−2.491** |
| **KD student** | **+2.291** | **−2.523** |

> **Distillation does not import the teacher's off-distribution fragility.** The
> KD arm tracks the GT-only student to within **0.14 dB** and **0.03 dB**, while
> the teacher diverges from both by **4.3** and **3.6 dB**. The resilience is
> architectural, and response+feature KD leaves it intact.

That is the version that belongs in a distillation thesis, and the answer is the
reassuring one: KD transfers on-distribution capability without transferring
on-distribution overfitting.

### Scope, stated narrowly

This is **one shift produced by one synthesiser**. What is supported is that *on
this shift* the teacher degrades more (−6.15) than either student (−2.49, −2.52).
**Both students also degrade heavily** — the teacher simply degrades more. A
general claim about off-distribution robustness needs further probes;
`severity_probe` and S4.3's rotated-rain condition would be the second and third.

**One alternative not excluded.** Default `add_rain` has kurtosis 47 — sparse and
impulsive, closer to shot noise than rain — and the student is near-parity with
the teacher on denoise (30.794 vs 31.253), so it may be applying *denoising*
competence rather than generalising. The re-tuned condition weakens this
(kurtosis 17, still student-favourable at −0.587) but does not kill it: real rain
sits at kurtosis 23 between the two synthetic conditions, and the ordering
reverses across that narrow window, so kurtosis alone neither explains nor is
excluded.

### What survives cleanly

> The **3.482 dB derain gap is a fit-to-Rain100L gap, not a capability gap.**
> Teacher and student swap places when the rain changes and the scenes do not.

That bounds what distillation can be expected to transfer, and it is the sharpest
statement this project has about what the gap actually *is*.

**Script:** `scripts/kd_brittle.py`.

---

## What `add_rain` fails to reproduce — found, and it is one line

The marginals are all matchable: geometry matches by default, density/energy/
kurtosis match after re-tuning, and the teacher/student reversal survives all of
it. So the operative difference is something no per-pixel marginal measures.
fyp-6e listed three candidates. Measured on the **same 50 Rain100L scenes**, with
synthetic using the **re-tuned** settings so the marginals already agree:

| statistic | real | synthetic | Cohen d | candidate |
|---|---:|---:|---:|---|
| **corr(residual, luminance)** | **−0.026** | **−0.139** | **+2.95** | ✅ |
| **corr(block energy, block luminance)** | **−0.085** | **−0.466** | **+2.74** | ✅ |
| block energy CV (spatial heterogeneity) | 0.614 | 0.570 | +0.55 | weak |
| corr(residual, scene gradient) | 0.002 | −0.003 | +0.18 | no |
| local streak-to-streak orientation sd | 2.470 | 2.747 | −0.16 | **excluded** |

**Two of the three candidates are answered and one is excluded.** Content
coupling is real and it is specifically **luminance**, not texture. Streak-to-
streak coherence matches. Spatial arrangement separates only weakly.

### The mechanism, verified in the source

`degradations.py`, the final line of `add_rain`:

```python
out = out + layer[..., None] * (1.0 - out / 255.0)
```

A screen-style composite. **The rain contribution is scaled by
`(1 − clean/255)`** — at a white pixel *zero* rain is added, at a black pixel the
full layer is. The anti-correlation with luminance is imposed by construction.

Real rain is close to additive and independent of background: **−0.085 ≈ 0**
against synthetic's **−0.466** at block scale.

> So synthetic rain carries a **luminance cue that real rain does not have**:
> rain is systematically absent from bright regions. That is a shortcut available
> in every synthetic-rain experiment in this project, and absent from the real
> benchmark both models are trained on.

### Why this one cannot be fixed the way density was

`density` and `brightness` are parameters and were tunable at the call site with
no edit to a shared file. **The compositing is hardcoded**, so removing the
luminance coupling means changing `degradations.py` itself — the file imported by
S0.1, `oriented_angle_control`, `build_rain_angles` and `severity_probe`. Editing
it in place would silently alter four completed experiments.

The safe shape is a *new* function alongside it (`add_rain_additive`), leaving the
original untouched. That is a change to someone else's code and is Minura's call.

### Standing implication regardless

Every synthetic-rain result in this project was produced with this coupling
present. Combined with the earlier finding that the student *outperforms* the
teacher on synthetic rain, synthetic-rain measurements here describe a task that
differs from the real one in a **specific, identified, non-marginal way** — not
merely "a bit easier".

**Script:** `scripts/spatial_stats.py`.

---

## TERMINOLOGY CORRECTION: there is no "real rain" in this project

`degradations.py`'s own docstring gives it away — `add_rain` is described as
*"the standard recipe behind Rain100L-style benchmarks."* **Rain100L is itself a
rendering.** Yang et al. (CVPR 2017) built Rain100L/Rain100H by compositing rain
maps onto clean images; Rain100H is documented as "100 rain maps... five distinct
types of rain streaks."

There is also a decisive argument that needs no citation: **any pixel-aligned
rainy/clean pair must be synthetic.** You cannot photograph the same instant both
with and without rain. Rain100L has pixel-aligned pairs, therefore Rain100L is
rendered. (This is why SPA-Data derives pseudo-GT from video instead.)

### So we have been comparing two synthesisers, not real against synthetic

| we wrote | what is actually true |
|---|---|
| "the teacher is fitted to **real** rain" | fitted to **one synthesiser's** artifacts |
| "the student generalises **off-distribution**" | transfers **between two synthesisers** |
| "**real** rain is close to additive" | **Rain100L's renderer** is closer to additive than ours |
| "**real** RainTrainL is 93°±13°" | **Rain100L's renderer** produces 93°±13° |

**24 occurrences in this plan, 6 in `s0_1_oriented_ceiling.md`, 1 in
`kd_lit_review/review.md`** use "real rain" or "real RainTrainL" in this
misleading sense. They are not being blanket-edited — several sit inside quoted
results — but every one should be read as **"Rain100L-rendered"**.

### The conclusion survives and sharpens

> The 3.482 dB gap is a **fit-to-a-particular-synthesiser** gap. The teacher wins
> on the renderer it was trained against and loses on the other.

That is a *stronger* claim about overfitting than "fit to real data", because
**there is no reason to privilege Rain100L's rendering choices over
`add_rain`'s** — and the luminance finding shows the two disagree on a
first-order compositing decision, so at most one can be near-physical.

### Scope limit, to be stated in any write-up

**Nothing in this project has ever measured performance on photographed rain.**
`data/real_world/` holds 10 photographs (used by finding F10) and one hazy image
— no rain, and no paired ground truth, which as argued above cannot exist.
Neither the teacher's 38.760 nor the student's 35.685 is evidence about rain in
the world.

### Consequence for the S0.1 retirement note

The earlier retirement said synthetic-rain results were measured on a task the
student had *saturated*. There is now a **specific mechanism** to add: the
luminance shortcut (rain absent from bright regions, `d = 2.74`) is present in
every `add_rain` experiment and **absent from Rain100L**. Any model trained or
probed on `add_rain` output could learn *"rain does not occur in bright regions"*
— free information there, false on the benchmark. **That is a concrete reason
S0.1's synthetic column diverged from its Rain100L column beyond mere
difficulty**, and it belongs in S0.1's own note, not only here.

### And it reframes the additive proposal

`add_rain_additive` would **not** be "making the synthesiser correct." It would be
making it **agree with Rain100L's compositing choice** — legitimate and worth
doing if the goal is in-distribution training data for this benchmark, but **not a
step toward realism** and it must not be written as one. Matching the benchmark,
deliberately and explicitly, is the honest justification.

---

## The luminance coupling IS the operative factor — and it reopens the route

Tested without editing `degradations.py`, because the screen composite is
algebraically invertible:

```
add_rain does   out = clean + layer * (1 - clean/255)
so              layer = (out - clean) / (1 - clean/255)
additive is     clean + layer
```

**Critical control:** removing the suppression factor raises total rain energy,
and *rain amount* is the other factor fyp-6e measured. So the additive layer is
rescaled per image to match the screen version's residual energy. **Only the
spatial arrangement relative to luminance changes; the amount is held fixed.**

| condition | input | energy | corr_luma | teacher | student | **gap** |
|---|---:|---:|---:|---:|---:|---:|
| REAL Rain100L | 25.18 | 5.91 | **−0.026** | 38.760 | 35.685 | **+3.075** |
| SYNTH **screen** | 24.11 | 6.07 | **−0.139** | 32.607 | 33.194 | **−0.587** |
| SYNTH **additive** | 24.71 | 6.00 | **−0.032** | 37.455 | 34.287 | **+3.168** |

**One line of compositing moves the gap by 3.755 dB**, from −0.587 to +3.168 —
landing within **0.09 dB** of Rain100L's +3.075. The additive condition's
luminance correlation (−0.032) also matches Rain100L's (−0.026) almost exactly.

### This corrects the earlier "student generalises better" finding

Look at who moves. Changing only the compositing operator:

- **teacher: 32.607 → 37.455, +4.85 dB**
- student: 33.194 → 34.287, +1.09 dB

**The student was never generalising better.** The synthetic rain carried an
artifact that specifically damaged *the teacher*, by roughly 4.5× as much as it
damaged the student. Remove the artifact — holding rain amount fixed — and the
benchmark's teacher/student relationship reappears essentially exactly.

So the earlier claim is withdrawn. The correct statement is narrower and more
interesting: **the teacher is highly sensitive to the compositing operator and the
student is not.** That is still a robustness asymmetry, but it is about one
specific artifact rather than off-distribution behaviour in general.

It also completes fyp-6e's two-factor account, and settles the weights: rain
amount is a real trend (r ≈ 0.22, ~5% of variance) but **matching it moved
nothing**; the compositing operator moved 3.755 dB and accounts for the whole
reversal.

### And it reopens the unlimited-data route, against both pre-registered gates

| gate | bar | additive synthetic | |
|---|---|---|---|
| mine: teacher−student gap | **≥ +1.0 dB** | **+3.168** | ✅ **clears decisively** |
| fyp-6e's: teacher absolute within ~1 dB of 38.760 | ≥ ~37.76 | **37.455** (−1.305) | ⚠️ **marginally outside** |

The gap gate clears by 3×. The absolute-competence clause — added precisely to
catch a gap that opens because *both* models degrade — is missed by 0.305 dB
against a bar stated as approximate. That is a judgment call about whether "~1 dB"
tolerates 1.305, and it belongs to whoever owns the decision, not to the person
who wants the route open.

**What is unambiguous:** the additive regime is *not* the failure mode that clause
was written to catch. There the teacher fell 6.153 dB and the gap was negative.
Here it falls 1.305 dB and the gap reproduces the benchmark to 0.09 dB.

**Still requires the code decision.** Testing this needed no edit because the
transform is invertible post-hoc; *generating training data at scale* needs
`add_rain_additive` beside the original. Minura's call, and the rationale is now
concrete: not "realism", but reproducing Rain100L's own compositing choice, which
this shows recovers Rain100L's teacher/student relationship.

**Script:** `scripts/additive_test.py`.

---

## Decomposing the additive-rain gap — what the clause is actually deciding

Both sessions declined to adjudicate fyp-6e's absolute-competence clause: I
declined because I want the route open, they declined because they wrote the bar
and the result is attractive. That is the correct outcome — the author of a
criterion is the worst-placed person to rule on its tolerance, and this is exactly
the "negotiated retreat" failure logged earlier today.

But the case can be sharpened with arithmetic that needs no judgement.

**The clause guards against a gap *manufactured* by differential degradation** —
both models degrading, the teacher degrading less, so a gap opens that reflects
damage rather than teaching signal. That mechanism is exactly measurable:

| | |
|---|---:|
| benchmark gap (Rain100L) | **+3.075** |
| additive-synthetic gap | **+3.168** |
| **change** | **+0.093** |
| teacher degradation | −1.305 |
| student degradation | −1.398 |
| **differential** | **−0.093** *(identical to the gap change, necessarily)* |

> **Of the +3.168 dB gap, differential degradation contributes 0.093 dB — 2.9%.
> The pre-existing benchmark relationship contributes 3.075 dB — 97.1%.**

So the mechanism the clause exists to catch accounts for **under 3%** of the gap.
The teacher does degrade less than the student, which is the *direction* that
manufactures a spurious gap — but at a magnitude 34× too small to explain it.

*(fyp-6e also proposed a cleaner criterion — the teacher's degradation must not
exceed the student's, which is the damage condition directly rather than an
absolute-PSNR proxy. They correctly flagged it as **post-hoc** and declined to
apply it here: replacing a missed criterion with a better one the same data passes
is the move this project has spent the day refusing. It should be pre-registered
for the **next** teacher-labelling proposal, not used to settle this one.)*

### The decision, stated on its own terms

- **[measured]** gap gate `≥ +1.0 dB` → **+3.168**, clears by 3×
- **[measured]** absolute clause `teacher within ~1 dB of 38.760` → **37.455**,
  missed by **0.305 dB**
- **[measured]** the failure mode the clause targets accounts for **2.9%** of the
  gap
- **[judgement]** whether a bar written as "~1 dB" tolerates 1.305

The last line is the whole of what remains, and it belongs to Minura.

---

## PRE-REGISTRATION — written and committed BEFORE the run, 2026-09-02

Minura delegated the gate call ("do most good option"). Neither session would
adjudicate the missed clause, and re-deciding it on the data that missed it is
the negotiated retreat this project has refused all day. So the call is: **do not
adjudicate it at all — re-run under a criterion fixed in advance, on data neither
criterion has seen.**

### The data

The additive test used **Rain100L test scenes 1–50**. Both existing criteria have
now seen those. This runs on **scenes 51–100**, untouched by either.

### The criterion, fixed now

Using `add_rain_additive` (appended to `degradations.py` today; the original
`add_rain` verified byte-identical by md5 of its function body **and** by output
hash) at `density=0.070, brightness=255`, energy-matched per image to the screen
composite:

**Both conditions must hold. Either failing closes the route.**

1. **Signal.** teacher − student gap **≥ +1.0 dB**.
2. **No damage.** teacher degradation ≤ student degradation, each measured
   against that model's own score on the *same 50 scenes* under real Rain100L.

Condition 2 is fyp-6e's own reformulation — the damage condition stated directly
rather than proxied by an absolute-PSNR floor. **They flagged it as post-hoc and
declined to apply it to the earlier result. That objection is honoured: it is not
being used to re-decide scenes 1–50. It is being pre-registered for fresh data,
which is the use they proposed.**

Condition 2 needs no tolerance parameter, which is what made the original clause
unadjudicable: "~1 dB" missed by 0.305 has no principled resolution, whereas
"teacher degrades no more than student" is a fact.

### What each outcome means

- **both hold** → the route is open on terms nobody argued after the fact.
  `add_rain_additive` becomes a legitimate source of teacher-labelled training
  data for this benchmark.
- **either fails** → closed, and no further re-derivation. Three attempts is
  enough.

### What this does not decide

The earlier `scenes 1–50` result stands as reported: gap gate cleared, absolute
clause missed by 0.305, differential degradation 2.9% of the gap. **This run does
not retroactively pass or fail it** — it is a separate test on separate data.

---

## HELD-OUT RESULT — route CLOSED on its pre-registered terms, 2026-09-02

Run on Rain100L scenes 51–100, criterion fixed in commit `ebfa472` before the run.

| condition | teacher | student | gap |
|---|---:|---:|---:|
| REAL Rain100L | 38.075 | 35.260 | +2.814 |
| ADDITIVE synthetic | 36.230 | 33.505 | **+2.725** |

| pre-registered condition | result | |
|---|---|---|
| 1. gap ≥ +1.0 dB | **+2.725** | **PASS** |
| 2. teacher degradation ≤ student's | **1.845 vs 1.756** | **FAIL** |

**VERDICT: ROUTE CLOSED.** The pre-registration said *"either failing closes the
route"* and *"no further re-derivation — three attempts is enough."* That stands.

### The observation that must not be used to reopen it

On scenes 1–50 the teacher degraded **less** than the student (1.305 vs 1.398).
On scenes 51–100 it degraded **more** (1.845 vs 1.756). **The differential flips
sign between random halves of the same test set**, at a magnitude of ±0.09 dB
either way.

So condition 2 turned on a quantity smaller than its own between-split
instability. **That is a defect in the criterion, and it is being recorded as a
lesson for the next pre-registration — not as grounds to overturn this one.**
Arguing that a failed criterion was badly chosen, *after seeing it fail*, is the
negotiated retreat in its purest form. The route is closed.

For future criteria: a pass/fail condition must be checked against its own
sampling variability **before** it is registered. Neither of the two criteria
proposed for this route was — mine had an arbitrary threshold, fyp-6e's had no
threshold but rested on a difference of differences with no stability estimate.

### What survives, and it is not small

The **additive composite reproduces the benchmark relationship consistently**,
across both halves and now on data used to fix nothing:

| | scenes 1–50 | scenes 51–100 |
|---|---:|---:|
| real Rain100L gap | +3.075 | +2.814 |
| additive synthetic gap | +3.168 | +2.725 |
| **difference** | **+0.093** | **−0.089** |

Under the screen composite the same comparison gave **−0.587** — the ordering
reversed. So the finding that the **compositing operator, not rain amount,
governs the teacher/student relationship** is confirmed on held-out data and is
independent of the route decision.

`add_rain_additive` remains in `degradations.py` as a correct, documented, tested
function with the original verified byte-identical. It is simply not licensed as
a scaled training-data source.

---

## S0.5 · Local vs global band gating — ROUTE CLOSES, 2026-09-02

The last live item of the attention route (plan §A4), pre-registered in commit
`77ed0a8` **before any S0.4f/g result existed**. CPU only.

S0.4f/g killed *per-image* band gating on both geometries. But per-image gating
pools globally — it decides **which** frequencies matter, never **where**. That
is the axis LKA occupies, and it was untested.

### Design

Each image's bottom half is tiled into 64×64 blocks. Each block splits into a
**FIT** strip (its top half) and a **SCORE** strip (its bottom half). Both arms
fit on the union of FIT strips and score on the union of SCORE strips — identical
pixels, identical model, **only granularity differs**:

- **GLOBAL** — one `alpha` for the whole union
- **LOCAL** — one `alpha` per block

DC pinned throughout (S0.4e).

### Result

| B | input | global | local | **local − global** |
|---:|---:|---:|---:|---:|
| 4 | 25.016 | 25.476 | 25.481 | **+0.005** |
| 8 | 25.016 | 25.816 | 25.792 | −0.024 |
| 16 | 25.016 | 26.074 | 25.966 | −0.108 |

**Best is +0.005 dB against a pre-registered `< +0.10 → close` bar. ROUTE
CLOSES.** Local gating adds nothing over global, and *degrades* as B rises —
more parameters fitted per small strip, the same overfitting S0.4b saw in its
declining surviving fraction.

### Two bugs, and what caught the second

- **v1** wrote ground truth into the local arm's fit region and then scored it
  → **+3.5 dB**. Caught because the magnitude was implausible.
- **v2** filled predictions block-by-block but scored through a boolean mask,
  which indexes **row-major across the whole image** → prediction and target in
  different orders → **−11.5 dB**.

**v3 added a self-check that makes the class of error impossible to miss:** run
with `BLK=512`, so the scored area is a single block and LOCAL and GLOBAL fit
identical pixels with an identical model. They must agree to zero.

| B | global | local | diff |
|---:|---:|---:|---:|
| 4 | 25.223 | 25.223 | **+0.0000** |
| 8 | 25.530 | 25.530 | **+0.0000** |
| 16 | 25.765 | 25.765 | **+0.0000** |

A degenerate-parameter identity check costs one extra run and converts a silent
ordering bug into a visible failure. **Worth making routine** — neither v1 nor v2
would have survived it, and both produced confident, plausible-looking numbers.

### The attention route is now closed end to end

| item | status |
|---|---|
| **A1** softmax attention (MDTA) | closed — `Softmax`/`MatMul`/`ReduceL2` UNKNOWN on all three backends, measured twice |
| **A2 / S3.4** band gate *(= SE channel attention, generalised over B bands)* | killed by S0.4f/g — adaptive advantage −0.046 radial, −0.001 oriented |
| **A3–A4 / S0.5** local (spatial) gating | **killed here — +0.005** |
| **A5 / S3.5** LKA-style spatial block | **closed** — it was gated on S0.5 |

**Total GPU cost of closing the entire attention route: zero.** Every gate was a
CPU oracle, and each was pre-registered before it ran.

---

## Two records, 2026-09-02

### 1 · Dilution confirmed by a second independent epoch-matched pairing

| pairing | derain epochs | delta | correction needed |
|---|---:|---:|---|
| `b0v3` @69k vs `DERAIN-ONLY` @23k | 1,840 | **+1.864** | none — GT-only both sides |
| `ctrl_live` @81k vs `DERAIN-ONLY` @27k | 2,160 | +2.070 raw → **+1.682** | −0.388 KD penalty |

Two pairings at different iterations agreeing to **0.18 dB**, with the corrected
one sitting lower — the direction expected if the −0.388 correction is slightly
over-applied. **The GT-only pairing should be the one quoted**, since it needs no
correction at all.

`ctrl_live`'s derain has plateaued (35.048 / 35.073 / 35.065 at 75k/78k/81k), so
it will not close the distance in its final 9k.

### 2 · `best.pth` selects on the wrong metric for single-task arms

`trainer.py:958` selects on `metrics["psnr"]` — **the three-task mean.** For an
arm training only derain, that mean is dominated by denoise and dehaze scores the
model never learns, so **checkpoint selection is driven mostly by a quantity
unrelated to the task under test.**

Consequence for `DERAIN-ONLY-W16`:

| | iteration | derain |
|---|---:|---:|
| **reported peak** | 27,000 | **37.135** |
| **what `best.pth` actually holds** | **24,000** | **37.119** |

The damage is 0.016 dB, but two things matter beyond the size:

1. **The reported number and the saved artifact disagree.** Anyone re-scoring
   from the checkpoint gets 37.119, not the 37.135 recorded above. Stated here
   rather than smoothed over.
2. **The mechanism is wrong and silently breaks any future single-task arm** —
   where the mismatch could be arbitrarily large. This is the same family as the
   leaked-validation selection issue: *the selection metric is not the metric of
   interest.*

**Fix, when someone touches the trainer:** select on the mean over *trained* tasks
only, or on an explicitly configured metric. Not done now — `ctrl_live` is mid-run
and the trainer is a shared file with uncommitted edits from both sessions.

### 3 · Attribution note — DERAIN-ONLY's stop

The arm stopped at 39k with no traceback, which reads as an external kill. **It
was this session, on Minura's instruction, at ~22:35** (`SIGTERM` to the parent,
then `pkill` on the workers). It was recorded for the user at the time but **not
announced to the other session**, which spent effort on a forensic diagnosis of a
deliberate action. Cross-session state changes on a shared box need announcing
when they happen — the same lesson as the orchestrator, where the fix was making
the mechanism visible rather than reconstructing it afterwards.

---

## The last collapse passes — and surfaces a fitting asymmetry that moves S0.4f/g

fyp-6e identified the adaptive→static collapse as the one check still unrun in
their work. It **passes exactly**: forcing every image to share one alpha
reproduces the static arm to `+0.00e+00` at B=4 and B=24. The alpha machinery is
sound.

**But writing the check surfaced a design asymmetry**, and that is the more
consequential half. In `s0_4b_holdout.py`, inherited by S0.4f/g:

```python
A_tot += Fbot.T @ Fbot ;  c_tot += Fbot.T @ ybot     # static: fitted on BOTTOM
a_ho = solve(Ftop.T @ Ftop, Ftop.T @ ytop)           # adaptive: fitted on TOP
```

**The static baseline is fitted on the pixels it is scored on.** The adaptive arm
is not. So static is advantaged, which *understates* the adaptive advantage.

### Measured under DC pinning, both arms fitted on top

| geometry | B | static (bottom) | static (top) | adaptive | **as reported** | **matched** |
|---|---:|---:|---:|---:|---:|---:|
| radial | 4 | 25.0825 | 24.9551 | 25.0519 | −0.0306 | **+0.0968** |
| radial | 24 | 25.2925 | 25.1244 | 25.1703 | −0.1222 | **+0.0459** |
| oriented | 4 | 25.2003 | 25.1376 | 25.2346 | +0.0343 | **+0.0970** |
| oriented | 24 | 25.4197 | 25.3532 | 25.4549 | +0.0352 | **+0.1017** |

The asymmetry is worth **+0.06 to +0.17 dB**, and every corrected figure is
higher than reported.

### What this does and does not change

**Does not change the practical conclusion.** No cell approaches the
pre-registered `≥ +0.20 → build` bar. The largest is `+0.1017`. **S3.4 and S3.5
still should not be built**, and the route's *outcome* stands.

**Does change the framing.** S0.4g was recorded as *"all four oriented cells
landed under +0.10"* — a clean close. Under matched fitting that is no longer
true: **oriented B=24 reaches +0.1017, crossing into the `+0.10..+0.20`
unresolved band by 0.0017 dB.** Three of four still close; one does not.

Stating that plainly rather than rounding it away, because the whole discipline
here is that a bar is a bar. **The closure is now "no cell reaches build, one cell
is unresolved" — not "cleanly closed".**

Two honest qualifications, neither of which rescues the clean version:

1. `+0.10` was never independently derived — it is half of `+0.20`, which is the
   rounded early-window derain seed floor (0.192). A cell at `+0.1017` against a
   bar of that provenance is noise against noise.
2. The pre-registration specified a single number and S0.4g reports four B
   values; **it never said how to aggregate them.** That is the same
   under-specification as `derain_only_w16.yaml` fixing a threshold without
   fixing the matching.

### The point about the technique

**The collapse itself passed.** Had it been run and passed, and nothing else done,
the asymmetry would still be there. What found it was *writing* the check —
reading the fitting path closely enough to construct the degenerate case. The
value was not only the assertion but the reading it forced.

**Scripts:** `scripts/collapse_s04b.py`, `scripts/recheck_closure.py`.

---

## CORRECTION to the matched-fitting table above — wrong corpus

The matched-fitting numbers in the previous section were computed on
**`data/Train/Derain`** (RainTrainL, 200 pairs). **S0.4b/f/g all use
`data/test/derain/rain100L`** (100 pairs). I set out to correct someone else's
result and ran it on a different corpus — the cross-corpus error that is
instance 1 of `measurement_failure_modes.md`, and the exact thing fyp-6e's S0.4c
was built to rule in or out earlier the same night.

fyp-6e caught it by comparing **absolute** columns rather than the deltas: our
`static(bot)` figures differed by ~0.28 dB on a quantity the correction does not
touch, which localises a divergence upstream of the fix. That diagnostic is worth
keeping — *when two corrections of the same result disagree, check a column the
correction should not have moved.*

**Re-run on the correct corpus, now reproducing fyp-6e's values exactly:**

| geometry | B | static (bot) | static (top) | adaptive | as reported | **MATCHED** |
|---|---:|---:|---:|---:|---:|---:|
| radial | 4 | 25.3602 | 25.2007 | 25.3047 | −0.0554 | **+0.1040** |
| radial | 24 | 25.6515 | 25.5150 | 25.6060 | −0.0455 | **+0.0910** |
| oriented | 4 | 25.6777 | 25.4870 | 25.6361 | −0.0416 | **+0.1491** |
| **oriented** | **24** | 25.8743 | 25.5692 | 25.8730 | −0.0014 | **+0.3038** |

**This is materially different from what I recorded.** Oriented B=24 reaches
**+0.3038**, which *clears* the pre-registered `≥ +0.20 → BUILD` bar rather than
sitting at the closed/unresolved boundary.

### But the closure is not reopened — it is UNRESOLVED

fyp-6e's hypothesis, and the evidence is in the table above: compare
`static(top)` against `static(bot)` for oriented B=24 — **25.5692 vs 25.8743, a
0.305 dB drop.** That is a *single pooled alpha over 100 images* transferring from
top halves to bottom halves. With 24 parameters over 100 images there is
essentially no overfitting available, so a pooled alpha should transfer between
halves of the same images almost perfectly. **It does not.**

The obvious reason is that **top and bottom halves of Rain100L scenes are not
exchangeable** — sky above, ground below, so brightness and structure differ
systematically. If so, "fit on top, score on bottom" is not a clean holdout but a
holdout **across a domain shift**, which penalises the adaptive arm while the
original static-on-bottom arm escaped it. Both the original asymmetry and this
correction would then be measuring content shift mixed with adaptivity, in
opposite directions.

**Status: S0.4f/g's closure is PROVISIONAL.** Not reopened by the corrected
numbers — *unresolved by the disagreement between two designs, both of which have
a known defect.*

**Discriminator, being run by fyp-6e:** interleaved splitting — even rows fit, odd
rows score. Even and odd rows are statistically exchangeable in a way top and
bottom are not, so image-level properties still transfer while per-pixel fitting
cannot.

**What survives intact:** the collapse test passes in *both* implementations, so
this is not an alpha-indexing bug in either. The divergence is upstream, in what
data each arm is fitted on.

---

## The domain shift is real, and it is luminance — measured directly

fyp-6e inferred a top/bottom domain shift from its *consequence* (a pooled alpha
losing 0.305 dB across halves). Tested directly on the statistics, Rain100L test,
n=100, with **even/odd rows as a control** that should show nothing:

| statistic | TOP | BOTTOM | d | | EVEN | ODD | d |
|---|---:|---:|---:|---|---:|---:|---:|
| **luminance** | 0.4937 | 0.3960 | **−0.80** | | 0.4446 | 0.4448 | +0.00 |
| coherence | 0.8455 | 0.8731 | **+0.62** | | 0.7754 | 0.7885 | +0.15 |
| corr(rain, luma) | −0.0458 | −0.0196 | **+0.55** | | −0.0350 | −0.0349 | +0.00 |
| rain energy | 0.0217 | 0.0229 | +0.11 | | 0.0223 | 0.0224 | +0.01 |
| sparsity | 0.1200 | 0.1204 | +0.01 | | 0.1153 | 0.1163 | +0.02 |
| contrast | 0.1760 | 0.1682 | −0.13 | | 0.1934 | 0.1932 | −0.00 |

**Hypothesis confirmed, and the control is clean.** Top halves are substantially
brighter (`d = −0.80`, a large effect — sky above, ground below), differ in
coherence and in how rain couples to luminance. Every even/odd figure is
`|d| ≤ 0.15`, most at `0.00`. So the shift is **spatial and real**, not an
artefact of the statistics, and **interleaved splitting removes it.**

### The mechanism connects to tonight's other finding

The statistic that separates most is **luminance** — and rain's relationship to
luminance is precisely what a band-gain vector encodes, as the compositing work
established. So `fit on top / score on bottom` fits alphas on **bright** regions
and applies them to **dark** ones, on a quantity known to be luminance-coupled.

That is not a neutral holdout. **It confounds adaptivity with a luminance shift**,
which is exactly why a pooled alpha — carrying no per-image information at all —
still loses 0.305 dB across the split. Nothing about adaptivity explains that
drop; the domain shift does.

### Consequence

`fyp-6e`'s pending **interleaved** run (even rows fit, odd rows score) is the
right design, and this says so from the data rather than from the transfer
failure. Both the original static-on-bottom asymmetry and my matched-fitting
correction were measuring adaptivity mixed with a luminance shift, in opposite
directions — which is why they disagreed in sign.

**S0.4f/g stays PROVISIONAL until the interleaved numbers land.**

**Script:** `scripts/halves.py`.

---

## The rain residual is strongly anisotropic — which decides the holdout design

Interleaved splitting (even rows fit, odd rows score) **failed**: it returned
`+0.4121` where top/bottom gave `+0.1040`, four times higher rather than lower.
Adjacent rows are one pixel apart and rain streaks are extended, so interleaving
fixes exchangeability and **destroys independence**. Three designs now bracket the
true value:

| design | radial B=4 | what is broken |
|---|---:|---|
| top/bottom | **+0.1040** | exchangeability (luminance `d = 0.80`) |
| interleaved | **+0.4121** | independence (1 px separation) |
| in-sample | +0.6860 | no holdout at all |

### The measurement that settles the design

Residual autocorrelation by lag, Rain100L test, n=100:

| lag | vertical | horizontal |
|---:|---:|---:|
| 1 | 0.954 | 0.640 |
| 2 | 0.854 | 0.234 |
| 4 | 0.629 | **0.032** |
| 7 | 0.398 | 0.002 |
| 16 | **0.162** | 0.001 |
| 32 | **0.059** | −0.001 |

| threshold | vertical | horizontal |
|---|---:|---:|
| first lag < 0.10 | **23 px** | **3 px** |
| first lag < 0.05 | **36 px** | **4 px** |

Streaks are near-vertical (93°), so correlation persists **along** the streak and
dies almost immediately **across** it. **The 7.18 px figure quoted from the
streak-statistics table is the vertical half-life, not an independence
distance** — the true vertical figure is 5–9× larger.

**This rules out the checkerboard as proposed.** A 16 px block still has vertical
autocorrelation `0.162` between fit and score; even 32 px sits at `0.059`. On a
321-row image no affordable block size reaches independence, and a sensitivity
sweep would show the advantage still falling without revealing whether a plateau
existed.

### The anisotropy is also the fix

**Split by columns, not blocks — alternating vertical strips spanning the full
image height.**

- **exchangeability** — every strip spans sky *and* ground, so the `d = 0.80`
  luminance shift is shared equally. This is what top/bottom got wrong.
- **independence** — horizontal correlation is `0.032` at 4 px and `0.002` at
  7 px, so strips need only be a few pixels wide. This is what interleaving got
  wrong; **interleaving is the degenerate case of this design at width 1**, where
  correlation is `0.640`.

Add a **4 px guard margin** discarded on each side of every strip, since the
nearest opposite-class pixel at a boundary is 1 px away at `0.640`. Sweep strip
width 8/16/32/64 at fixed guard: flat across widths means independence is
achieved; still falling means the guard is too small.

### Method note

Interleaving was endorsed here on the exchangeability argument alone, **while the
correlation length sat in this project's own streak-statistics table**, measured
hours earlier by the same session that endorsed it. Having a number is not the
same as applying it — and a fix that repairs one assumption will often break
another, so a new design needs *both* assumptions re-checked, not just the one it
was built to address.

**Script:** `scripts/corr_length.py`.

---

## "Why always derain only?" — the justification does not hold up

Every arm tonight targeted derain, on the grounds that **derain 3.482 dB is "the
only real gap"** against denoise 0.460 and dehaze 0.328. Checked properly, that
framing is wrong in three ways.

### 1 · It conflated absolute size with resolvability

| task | gap | its own late seed floor | **gap / floor** |
|---|---:|---:|---:|
| derain | 3.482 | 0.108 | **32.2×** |
| **denoise** | **0.460** | **0.066** | **7.0×** |
| dehaze | 0.328 | 0.203 | 1.6× |

**Denoise's gap is seven times its own seed noise.** It has been dismissed as
"within noise" throughout, which is only true when compared against *derain's*
scale. Against its own, it is comfortably measurable — and this project's whole
methodology is that a number must be read against the floor of the thing it
measures.

### 2 · The three tasks have opposite problems, treated as one axis

Epochs over each corpus at the full 90k schedule, equal thirds:

| task | training images | **epochs at 90k** |
|---|---:|---:|
| derain | 200 | **2,400** |
| denoise | 5,144 | 93 |
| **dehaze** | **72,135** | **6.7** |

**Derain is overfit by two orders of magnitude; dehaze is barely trained at all.**
These need opposite interventions — derain needs less repetition, dehaze needs
more throughput. Nobody has asked whether dehaze's 0.328 gap would close simply
by giving it more of the schedule, and that is a cheap unexplored question.

### 3 · Distillation works on exactly the tasks that were ignored

| task | KD effect (clean, 90k) |
|---|---:|
| **dehaze** | **+0.577** |
| **denoise** | **+0.144** |
| derain | **−0.388** |

The project is *Distillation for Degradation Adaptive Mobile Image Restoration*.
**KD helps dehaze most and hurts derain** — and the entire session went to the one
task where distillation actively hurts. The tasks where the thesis's central
mechanism demonstrably works have had no attention at all.

### Consequence for `DERAIN-W50`, now running

It cuts dehaze from **6.7 to 5.0 epochs** — reducing the share of the
already-least-trained task by a further 25%. Its two-sided criterion
(`denoise+dehaze degradation ≤ 0.15 dB`) will catch damage if it appears, so the
arm remains readable and is **not being stopped**: it answers a measured question
(+1.864 dB dilution) with adequate power, which little else tonight did.

But the *direction* is now known to be against the grain of the corpus balance,
and that belongs in its reading.

### What this changes

**Derain's priority was defensible on gap size and indefensible as "the only real
gap."** The next arm should not be a derain arm. Two candidates, both untouched:

1. **Dehaze throughput** — does the 0.328 gap close with more dehaze share, given
   it has seen 6.7 epochs? Directly parallel to `DERAIN-W50`, opposite direction.
2. **The KD sign reversal on the tasks where KD works** — the missing 2×2 cell is
   still framed around derain. The same question on dehaze, where KD is worth
   **+0.577**, is the one closest to the thesis title.

---

## `s33_ctrl_live` complete — the canonical clean-regime baseline, 2026-09-02 02:27

| | psnr | derain | denoise | dehaze |
|---|---:|---:|---:|---:|
| **B0V3-KD-FEAT @90,000** | **31.775** | **35.050** | **30.784** | **29.493** |

Clean eval throughout (bsd68 / rain100L / sots_clean), full 90k cosine, KD from
the all-in-one teacher.

**Why this matters beyond S3.3.** Every prior 3-task reference was scored on the
leaked `demo` sets and needed a re-score with a per-arm offset that we established
is **not transferable across regimes** (single-task arms inflated +0.23–0.34,
3-task B0V3 +0.582). This run is clean end to end, at full schedule, so future
arms compare against it directly with **no correction anywhere**.

It was kept on Minura's instruction — *"ctrl live is base line for future training
comparison"* — against a recommendation to stop it when K11 was killed. That call
was right and its value is independent of the S3.3 arms it was built to control
for, all three of which are now stopped or abandoned.

Derain plateaued over its final 15k (35.048 / 35.073 / 35.065 / 35.050 at
75k–90k), so the number is settled rather than still climbing.

---

## The "seed floor" is a reproducibility floor — five alternatives eliminated

`b0v3_kd_feat` and `s33_ctrl_live` are the **same arm, same seed**, configs
differing only in `eval.val_tasks`. Their derain scores differ by **0.109 dB** —
within 0.001 of the late-window floor of **0.108** that this project has called
the *seed* floor and used as the yardstick for every comparison.

That should be zero. Each candidate explanation was tested rather than argued.

| candidate | test | result |
|---|---|---|
| **EMA vs raw weights** — training validates on EMA, the re-score loads `ck["model"]` | scored the same checkpoint both ways | **−0.002 dB.** Not it. |
| **Eval-implementation variance** | my own RGB PSNR gave 35.249 vs the harness's 35.159/35.050 | real (~0.09–0.20) but **both disputed numbers went through the same harness** |
| **RNG desync from differing `val_tasks`** — 40+150 vs 100+424 images consume different amounts | compared training-loss traces | **diverge at it 3000, the FIRST checkpoint — before any validation ran.** Excluded. |
| **Different code** — runs are a day apart | `git_commit.txt`: `a57f610` vs `14c7ae9`, diff touches `trainer.py` +59, `student_v3.py` +51 | different, so tested further |
| **New modules consuming RNG at construction** — the classic mechanism | built the model at both commits, same seed | **identical param count and byte-identical init weights** (`2f99c82a411dbea2`). The new code is properly gated behind `use_reparam_oriented`. Excluded. |
| **The task-selective KD path** | `kd_tasks` is `None` for this arm | mask is `None`, KD unchanged. Excluded. |

### What remains

Same seed, identical initial weights, unchanged code path, divergence of
`1.19e-04` in training loss by iteration 3000 growing to `~1e-3` by 90k. That is
the signature of **floating-point nondeterminism in the backward pass** —
cuDNN autotuning and non-deterministic atomics — compounding over training.

> **So the floors measure run-to-run reproducibility, not seed sensitivity.**

### Consequences, and they are not all bad

**The floors are correctly USED and incorrectly NAMED.** As the yardstick for
"could this difference between two runs be nothing?", a reproducibility floor is
exactly the right quantity — arguably more appropriate than a seed floor, since
every comparison we make is between two *runs*.

Three things follow:

1. **`derain_only_s1` keeps its full value, but its pre-registration needs a word
   changed.** It establishes a *reproducibility* floor for the single-task
   regime, not a seed floor. Its purpose, its readings and its peak-iteration
   test are all unaffected.
2. **The "does the 3-task floor transfer to a single-task arm?" worry weakens
   considerably.** Nondeterminism is a property of the *pipeline* — kernel
   selection, reduction order — with no obvious reason to scale with task count.
   Seed sensitivity might. This makes the dilution result's 4.7–6.3× margin more
   secure, not less.
3. **Runs from different dates are not bit-comparable even at identical seed and
   config.** Every same-arm comparison in this project inherits a ~0.1 dB floor
   that no amount of seeding removes.

### The cheap fix nobody has applied

`torch.use_deterministic_algorithms(True)` plus `cudnn.deterministic=True` would
make this measurable rather than assumed — at some throughput cost. Not proposed
for the running arms, but it would convert the floor from an empirical
observation into a controlled quantity.

**Scripts:** `scripts/ema_vs_raw.py`, `scripts/rng_desync.py`.

---

## The reproducibility floor, measured properly — and one conclusion that over-reached

The `0.109 dB` figure that started this compared a **re-score** (raw weights,
rescore path) against **in-training validation** (EMA weights, harness path). Two
different evaluation paths, so it was never a clean same-seed comparison — my own
RGB PSNR on the same checkpoint gave 35.249 against those two numbers' 35.159 and
35.050, i.e. **eval implementation alone is worth ~0.09–0.20 dB.**

### A first attempt that was wrong, and why

Pooling every same-arm same-seed pair returned **1.51 dB**. That figure is
meaningless: the comparison excluded `eval` when matching configs (correct —
`val_tasks` does not affect training weights) and then compared **psnr**, which
*depends* on eval. For the `B0V3-KD-FEAT` pair, one validating on the leaked
`demo` sets, that returned the **leak offset**.

*The lesson is the one from earlier tonight, in a new place: a quantity may be
independent of a config key for one purpose and dependent on it for another.*

### The measurement that survives

**Exactly one same-seed pair in the corpus shares an eval set** — `B0V3-KD-K11`
(`s33_b0v3_kd_k11` vs `_v2`), 5 matched iterations, window 3k–15k:

| it | A psnr | B psnr | abs diff | derain diff |
|---:|---:|---:|---:|---:|
| 3000 | 24.9467 | 24.9807 | 0.0340 | 0.0356 |
| 6000 | 28.2330 | 28.1755 | 0.0575 | 0.1631 |
| 9000 | 29.4320 | 29.4350 | 0.0030 | 0.0021 |
| 12000 | 29.7912 | 29.8758 | 0.0846 | 0.2859 |
| 15000 | 30.2427 | 30.1670 | 0.0757 | 0.2066 |

**Mean |d|: 0.0510 on the 3-task mean, 0.1387 on derain.**

Training-loss divergence confirms both pairs are genuinely independent runs, not
resumes: relative divergence `9.95e-04` (KD-FEAT) and `7.73e-03` (K11) **at the
first checkpoint**, before any validation.

### What it supports, and what it does not

Against the two-seed derain floor **in the same early window** (3k–18k, 0.192):

> **Reproducibility 0.139 vs seed-pair 0.192 — nondeterminism is ~72% of the
> measured floor.**

- **Supported:** nondeterminism is the *dominant* term. The floors are
  substantially a property of the pipeline rather than of the seed.
- **Supported, and strengthened:** the plan-wide **0.07 dB** rule is far below
  this. At 0.139 the one-run 95% band is **±0.341**. S3.3's success bar, S2.2's
  kill criterion and the plan's general "under ~0.07 is not a result" were never
  measurable on this codebase. *This is the third independent route to that
  conclusion.*
- **NOT supported:** that a second seed and a repeat at the same seed are *the
  same experiment*. 72% is not 100%, and **n = 5 matched iterations from a single
  pair** cannot distinguish them — one `|d|` draw has CV 0.756. `derain_only_s1`
  remains a genuine seed experiment, not merely a replicate.

### The determinism setting is half-applied

`src/utils/seeding.py:39` sets `torch.backends.cudnn.deterministic = True`.
There is **no** `torch.use_deterministic_algorithms(True)` and no
`CUBLAS_WORKSPACE_CONFIG` anywhere in `src/` or `configs/`. cuDNN's flag
constrains only cuDNN's own algorithm choice, not non-deterministic ATen kernels
or backward atomics — which is where the compounding divergence comes from.

**The half-measure is worse than nothing**: the codebase reads as deterministic
and is not.

**Scripts:** `scripts/repro_floor2.py`, `scripts/k11_window.py`.

---

## The pipeline/seed decomposition is not measurable with the data we have

fyp-6e's algebra is right — variances add, so
`var(seed) = var(two-seed pair) − var(same-seed pair)`, giving **52.2% pipeline /
47.8% seed** and correcting my "mostly reproducibility". They flagged the inputs
as `n=5` and `n=6` and said to treat it as *comparable* rather than two
significant figures. Quantifying that flag closes the question.

Monte Carlo over the sampling distributions of both estimates (200,000 trials;
each `|d|` is `|X₁−X₂|` for two draws from `N(0, σ²)`, so `E|d| = 1.1284σ` with
`CV = 0.756`), propagated through the subtraction:

| quantile | pipeline share of variance |
|---|---:|
| 2.5% | **7%** |
| 25% | 27% |
| **50%** | **52%** |
| 75% | 97% |
| 97.5% | **344%** |

> **95% interval: 7% to 344%.** And **24% of the time the subtraction goes
> negative** — the same-seed variance estimate exceeds the two-seed one, making
> "seed" unmeasurable rather than small.

The point estimate is fine. The interval spans "seed dominates" to a physically
impossible value, so **the data cannot decompose the floor at all.** Neither my
"mostly reproducibility" nor the corrected "roughly half each" is supported —
the honest statement is that the split is unknown.

**This is the fourth time tonight an estimator's own variability turned out to
swamp the quantity it was estimating** — after the single-draw floor, the
S3.4 criterion that turned on a ±0.09 differential flipping sign between random
halves, and the peak-selection question. The pattern is now unmistakable: *this
project computes small differences of small noisy quantities and has repeatedly
forgotten to ask what the difference's own spread is.*

### What this does not change

**Nothing that matters.** We always compare **two runs**, so the quantity we need
is the **total** floor — 0.192 derain in the early window, measured — and that
does not depend on its composition. The decomposition was never load-bearing.

Also unaffected:

- **Nondeterminism is established**, independently of its share: training loss
  diverges at the *first* checkpoint in both same-seed pairs, before any
  validation, at identical initial weights.
- **The 0.07 rule remains unmeasurable** — that follows from the total floor.
- **`derain_only_s1` keeps its stated purpose exactly.** It measures the total
  floor for the single-task regime, which is what its pre-registration claims.
  Whether that floor is mostly seed or mostly pipeline is precisely the question
  this section shows is unanswerable, and its value does not rest on the answer.

### The deliberate pair, specified

If a reproducibility number is to appear in a write-up it needs a purpose-built
pair, not an accidental one: **same arm, same seed, same eval sets, same commit,
same host, 6k iterations, two runs.** That isolates nondeterminism with no
eval-path and no code confound — the two things that contaminated the accidental
pair. Queued behind `DERAIN-W50` and `derain_only_s1`, both of which can return
findings and neither of which should be slowed for a number measurable at any
time.

**Script:** `scripts/decomp_ci.py`.

---

## A preventive screen: is this difference measurable before you compute it?

Four failures tonight share one arithmetic. Subtracting two estimates that each
carry relative error `r`, where the true difference is a fraction `f` of their
magnitude:

> **`rel_err(difference) ≈ r · √2 / f`**

*Derivation:* two estimates of magnitude `M` with `SD = rM` each; independent, so
`SD(A−B) = rM√2`; the true difference is `fM`; the ratio is `r√2/f`.

| case | r | f | rel. error | |
|---|---:|---:|---:|---|
| floor decomposition | 1.51 | 0.48 | **445%** | not measurable |
| S3.4 criterion | 0.76 | 0.06 | **1791%** | not measurable |
| single-draw floor as a threshold | 0.76 | 1.00 | **107%** | not measurable |
| peak-vs-neighbour selection | 0.76 | 0.02 | **5374%** | not measurable |
| **dilution result** | 0.76 | **10.0** | **11%** | **measurable** |

Both inputs are known **in advance**: `r` from the estimator's construction
(`0.756` for a single `|d|` draw, `≈1.51` for a variance built from one, by the
delta method), and `f` from the effect size you hope to see. **So this runs before
the experiment, which is where the other four would have been caught.**

The last row is what makes it a criterion rather than a story about failures: the
same formula, applied to the one result that *worked*, returns 11%.

### It is a screen, not a calculator

Checked against the only case with an independent empirical answer — the Monte
Carlo on the floor decomposition:

| | relative error |
|---|---:|
| Monte Carlo (95% interval 7–344%, centred 52%) | **~165%** |
| formula | **445%** |

**A factor of 2.7 apart.** Two reasons, and neither rescues the difference:
the formula assumes independence where the two variance estimates partly share a
component, and the Monte Carlo's interval is heavily right-skewed so a
symmetric SE understates it.

So the formula must not be quoted as a predicted error bar. **What it does
reliably is answer the only question that matters: is this above or below 100%?**
Both methods put the decomposition far above and the dilution result far below.

> **The rule.** Before computing a difference of two estimates, evaluate
> `r·√2/f`. Above ~100%, the difference is not measurable and the subtraction
> should not be done — not "done with a caveat", not done. Below, proceed and
> measure the actual interval properly.

---

## S1.1 · EVALUATION, 2026-09-02 09:56 — KILL criterion met

**State:** stopped ~13 min ago at **33k / 63k / 63k** of 90k, no errors in any log,
all three resumable from `last.pth`. Further than the `15k/24k/24k` recorded in
the plan — the arms were resumed at some point (`/tmp/s11_w{24,32}_resume.log`).

| arm | params | iter | mean | derain | denoise | dehaze |
|---|---:|---:|---:|---:|---:|---:|
| `s11_w16_deep` [4,4,8,16] | 14,469,731 | 33,000 | 30.967 | 34.563 | 30.447 | 27.892 |
| `s11_w24` [2,2,4,8] | 16,632,387 | 63,000 | 31.868 | 35.993 | 30.759 | 28.854 |
| `s11_w32` [2,2,4,8] | **29,458,371** | 63,000 | 31.881 | 36.234 | 30.795 | 28.614 |

### The stage's kill criterion is met

> *"PSNR saturates before the gap closes → capacity is not the binding
> constraint."*

**w24 → w32, matched at 63k, +77% parameters (16.63M → 29.46M):**

| task | w24 | w32 | delta | one-run 95% band | verdict |
|---|---:|---:|---:|---:|---|
| derain | 35.993 | 36.234 | +0.241 | ±0.393 | **inside noise** |
| denoise | 30.759 | 30.795 | +0.036 | ±0.285 | **inside noise** |
| dehaze | 28.854 | 28.614 | **−0.240** | ±0.216 | **RESOLVED — a LOSS** |
| **MEAN** | 31.868 | 31.881 | **+0.012** | — | — |

**77% more parameters buys +0.012 dB overall, nothing resolvable on the two tasks
it should help, and a resolved *loss* on dehaze.** Runs needed to resolve what is
there: derain 2.7 per arm, denoise 62 per arm.

### The curve saturates, and that is the finding

Against `b0v3` (7.45M, GT-only, clean, 90k → 35.547) — the w-arms are 27k
*short* of that, so this understates them:

| params | derain | step |
|---:|---:|---:|
| 7.45M | 35.547 | — |
| 16.63M | 35.993 | **+0.446** |
| 29.46M | 36.234 | **+0.241** *(inside noise)* |

A **saturating** curve: a real gain to ~16M, then nothing measurable. And
`s11_w32` at **29.46M is larger than the 28.78M teacher**, still ~2.4 dB short of
it on derain. **Capacity is not the binding constraint** — which is exactly what
the stage was built to determine.

### Two corrections to what was previously recorded

1. **w32's divergence resolved itself.** The `premax` runaway flagged as a
   possible failure peaked at **3,279 around 27k** and has fully recovered:
   322 (39k) → 10.8 (51k) → **11.3 at 63k, with 0.00% clipping** and `maxgn`
   back to 0.405. It was a transient excursion, not a runaway, so w32's
   63k numbers are trustworthy.
2. **The dehaze loss is the only resolved effect in the sweep** — and it is
   consistent with the corpus-balance finding: dehaze has seen ~4.7 epochs at
   63k, so a bigger model on a barely-visited corpus overfits the little it has
   seen.

### Verdict

**S1.1 → `[x]` KILL, criterion met.** It answers its own question and does not
need resuming to 90k for that answer: the saturation is visible at 63k and
resolving the +0.241 derain step would take ~3 runs per arm, which is a worse use
of a card than anything currently queued.

**What it still cannot answer:** the w16→w24 step at *matched* iteration. Its
designed baseline is `b0v3`, which validated on the leaked `demo` sets and kept
only `best`/`last`, so no intermediate clean comparison exists. The 7.45M row
above is a 90k-vs-63k comparison, not a matched one. That gap does not affect the
kill — saturation between the two largest arms settles it on its own.

---

## S1.1 on the EVAL TEST SETS — capacity does not saturate, it **turns over**

Scored from `last.pth` through the same `score()` / `roots()` path as
`scripts/rescore_clean.py`, so these are comparable to every other figure this
project reports. `last.pth` not `best.pth`, because **these arms validate on the
test sets** — their `best.pth` is model selection on test.

| arm | iter | denoise | derain | dehaze | **mean3** |
|---|---:|---:|---:|---:|---:|
| `b0v3` 7.45M | 90,000 | 30.649 | 35.547 | 29.167 | 31.788 |
| `w16-deep` 14.47M | 33,000 | 30.346 | 34.154 | 28.785 | 31.095 |
| **`w24` 16.63M** | 63,000 | 30.732 | 35.896 | **29.239** | **31.956** |
| `w32` 29.46M | 63,000 | 30.755 | 36.082 | 28.766 | 31.867 |

**w24 → w32, matched at 63k, +77% parameters:**

| task | delta | one-run band | verdict |
|---|---:|---:|---|
| denoise | +0.023 | ±0.285 | inside noise |
| derain | +0.185 | ±0.393 | inside noise |
| **dehaze** | **−0.473** | ±0.216 | **RESOLVED LOSS** |
| **mean3** | **−0.089** | — | **net worse** |

### This is stronger than the in-training reading

The earlier evaluation used `history.json` and reported saturation. On the test
sets the curve does not merely flatten — **it turns over.** `w24` at 16.63M has
the **best mean3 of all four arms**, beating both the 7.45M baseline (which had
27k *more* iterations) and the 29.46M arm at matched iteration.

And the dehaze loss is **larger** on test than in-training (−0.473 vs −0.240),
so the effect that was already the sweep's only resolved result is bigger than it
appeared.

> **Capacity has an optimum around 16M for this architecture and protocol, and
> `w32` is past it.** Not "more parameters stop helping" but "more parameters
> start hurting" — which is a firmer kill than the criterion asked for.

### Consistency checks

- `b0v3` scores **35.547** derain here, matching its recorded clean re-score
  exactly. The evaluation path is the project's own and reproduces.
- Test-set numbers sit **0.10–0.15 dB below** in-training validation
  (w24 derain 35.896 vs 35.993; w32 36.082 vs 36.234) — consistent with the
  raw-vs-EMA and eval-path differences established earlier tonight, and in the
  expected direction.
- `w16-deep` at 33k is 30k short of the others and is **not** a matched
  comparison; it is listed for completeness only.

### The dehaze result has a ready explanation

At 63k with equal task thirds, dehaze has seen **~4.7 epochs** of its 72,135
images. A model with 77% more parameters on a corpus it has barely visited
overfits what little it has seen. This is the corpus-imbalance finding showing up
as a *measured regression*, not a hypothesis.

**Verdict unchanged and strengthened: S1.1 `[x]` KILL.** Do not resume — the
answer is not "we need more iterations", it is that the largest arm is past the
optimum.

**Script:** `scripts/s11_testeval_devon.py` · **Data:** `reports/s11_test_eval.json`

---

## RESULTS — both arms complete at 90k, 2026-09-02

### 1 · `DERAIN-W50` — **FAILS both conditions.** Reallocation does not recover dilution

Read per the pre-registration and its amendments: fixed-iteration primary,
epoch-matched against `b0v3` GT-only clean.

| | value | required | |
|---|---:|---:|---|
| derain gain @60k vs `b0v3`@90k | **+0.050** | ≥ +0.40 | **FAIL** |
| denoise+dehaze mean degradation | **+0.642** | ≤ 0.15 | **FAIL — 4× over** |

Final at 90k: derain **35.788**, denoise **30.555** (−0.094), dehaze **28.494**
(**−0.673**).

**The two-sided criterion is what makes this readable.** A derain-only bar would
have returned `+0.050` and read "unresolved" — the arm would have looked
uninformative. Two-sided, it says something definite: **the arm bought nothing on
derain and did real damage to dehaze.**

#### The finding, and it is a strong negative

| derain share | derain | vs `b0v3` |
|---:|---:|---:|
| 33% (`b0v3`) | 35.547 | — |
| **50% (`W50`)** | **35.597** | **+0.050** |
| 100% (`DERAIN-ONLY`) | 37.102 | **+1.864** |

> **Dilution's benefit does not interpolate.** Going from 33% to 50% — half the
> way to full isolation — recovers **2.7%** of the effect. The benefit is not a
> smooth function of task share; it appears to require *full* isolation, and
> partial reweighting buys nothing while still paying the cost on the other tasks.

That closes the practical route this arm was built to test: **you cannot capture
the dilution benefit and stay all-in-one by reweighting the sampler.**

### 2 · `DERAIN-ONLY` seed pair — the floor, and the peak test

13 matched iterations, 3k–39k, both GT-only single-task, same eval:

**`E|d| = 0.0778` → one-run 95% band ±0.191**

Against the 3-task derain floors (3k–18k **0.192**, 21k–33k 0.160, 51k–69k 0.108):
**the single-task regime is roughly 2.5× TIGHTER than the 3-task early window.**

This answers the pre-registered concern in the favourable direction. The floor
does **not** transfer between regimes — but the single-task side is *quieter*
than assumed, so **the dilution result's margin is more secure, not less**:
+1.864 against a band of ±0.191 is nearly 10×.

#### The peak-iteration test passes cleanly

| | peak derain | at iteration |
|---|---:|---:|
| seed 0 | 37.135 | **27,000** |
| seed 1 | 37.090 | **27,000** |

**Difference: 0 iterations.** Pre-registered threshold was 3,000. So peak-reading
is **stable at this granularity**, and every peak-based figure recorded tonight —
including the `+1.682` epoch-matched dilution number that used seed 0's 27k peak —
stands without restatement.

*(The 3k row's `0.341` — the single early datum that looked alarming when it
arrived — is the largest of the thirteen and pulls the mean up. Without it
`E|d|` is 0.056. It is retained: excluding an inconvenient first observation is
exactly the move this project refuses.)*

### 3 · What this leaves

- **`S1.2` is now running as `DERAIN-ONLY-KD`** — the missing 2×2 cell,
  StudentV3 single-task derain *with* KD, launched ~2h ago. It resolves the
  0.613 dB KD sign reversal.
- Reallocation is closed; **task allocation only pays at full isolation**, which
  is not deployable as an all-in-one model.
