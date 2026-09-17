# PAFB port — independent verification

**VERIFIER agent, 2026-09-17.** Everything below is re-measured at source. No
number is quoted from the collaborator's `results/*.json` or from the builder's
own check script. Raw outputs and every script: `scripts/pafb_diag/`.

---

## VERDICT

1. **The port is faithful.** Vendored `spatial_lowpass/` is byte-identical to the read-only original (max abs output diff **0.0** on pyramid and all three pooling variants); md5s match.
2. **The two modes are cleanly separated — this is the strongest result here.** Flipping the single `pafb_spatial` flag on a spatial instance reproduces scalar **bitwise (0.0)**; a spatially-constant cutoff map makes the modes agree **bitwise (0.0)**; state_dicts are bitwise equal and param counts identical (9,074). The comparison is one-variable.
3. **It is NOT export-legal, in any of its four configurations.** All four `mode × weight_norm` combinations return gate **FAIL**: `softmax` adds 1 FORBIDDEN + 4 UNKNOWN op types, `expdiv` adds 6 UNKNOWN. The builder's docstring names Softmax and ReduceMax but **misses `Equal`/`Expand`/`Where`**, which this repo has already recorded as an unsupported lowering.
4. **Do not launch yet.** Not because the science is wrong — because three of the five illegal op types are removable with small, local edits, and the gate's contract is binding: "a candidate block may be trained only if the gate returns PASS". Fix first; it is cheap.
5. Two cautions for whoever writes the pre-registration: at init the modes differ by only **0.026% relative RMS**, and the scalar arm's cutoff head gets a **~150× weaker** gradient than the spatial arm's.

---

## PHASE 1 — independent characterisation of the original

Estimator re-derived, not imported: `H(f) = E[Y(f)X*(f)] / E[|X(f)|²]` over 64
white-noise realisations at 256², 64 radial bins, seed 1234. Effective sigma is
a continuous golden-section fit of `|H|` to `exp(−2π²σ²f²)` over the full 2-D
frequency plane — not snapped to a 0.25 grid.

### 1. It is a low-pass filter, and the aliasing claim survives

Pyramid levels, circular padding (which isolates genuine strided-pooling
aliasing from boundary mismatch):

| level | fitted σ | Gauss fit RMS resid | f₆dB (cyc/px) | **unexplained power** | anisotropy |
|---|---:|---:|---:|---:|---:|
| 0 | 0.777 | 0.0312 | 0.2533 | **0.000%** | 0.0221 |
| 1 | 1.945 | 0.0058 | 0.0988 | **0.314%** | 0.0278 |
| 2 | 3.947 | 0.0027 | 0.0491 | **0.474%** | 0.0495 |
| 3 | 7.918 | 0.0013 | 0.0249 | **0.662%** | 0.0920 |
| 4 | 15.835 | 0.0007 | 0.0137 | **1.006%** | 0.1675 |

Control — an exact separable Gaussian, same measurement:

| σ | fitted σ | unexplained | anisotropy |
|---|---:|---:|---:|
| 2 | 1.998 | 0.0000% | 0.0229 |
| 4 | 3.993 | 0.0000% | 0.0456 |
| 8 | 7.981 | 0.0000% | 0.0885 |
| 16 | 15.959 | 0.0000% | 0.1655 |

Three conclusions:

* **The residual is not understated.** Genuine aliasing is ≤ **1.006%** at the
  coarsest level. Their README's "≤0.87%" is marginally optimistic; the gap is
  immaterial.
* **Isotropy is a non-finding in both directions.** The pyramid's anisotropy
  (0.0221→0.1675) tracks the *exact Gaussian's* (0.0229→0.1655) to within a few
  percent. This metric is measuring the square sampling grid and the radial
  binning, not any property of the filter. Neither design is meaningfully
  anisotropic, and the collaborator's isotropy claim, while true, is not
  evidence of good engineering.
* **Under the deployment's replicate padding the picture is different and their
  framing is right.** Pyramid levels score 0.51 / 1.86 / 3.54 / 6.66 / **12.32%**
  — but an exact Gaussian under the same padding scores 3.19 / 10.86 / 32.93 /
  **69.96%**. I reproduce their "67%" claim at 70.0%. Replicate padding is not
  shift-invariant, so a transfer measurement books boundary mismatch as
  aliasing. The pyramid is **5.7× more shift-invariant than an exact Gaussian**
  at σ=16 under matched conditions. That claim holds.

### 2. Level-to-sigma correspondence — CONFIRMED

Claimed level 1≈2, 2≈4, 3≈8, 4≈16. Measured **1.945 / 3.947 / 7.918 / 15.835**
— within 1.1% at every level, and monotonic doubling. Their own JSON reports
7.75 for level 3 (a 0.25-grid artefact); the continuous fit gives 7.918, i.e.
their claim is if anything slightly *under*-stated. **Confirmed.**

Deployed 8-branch pooling bank (`variant="blur2"`, `fine_blurs=2`, 4 pooled):

| branch | 0 id | 1 fine | 2 fine | 3 pool2 | 4 pool4 | 5 pool8 | 6 pool16 | 7 global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fitted σ | 0.050 | 0.777 | 1.050 | 1.945 | 4.181 | 8.497 | 17.047 | (39.95)* |
| unexplained | 0.000% | 0.000% | 0.000% | 0.314% | 0.343% | 0.490% | 0.776% | 0.000% |

\* the global branch is a frequency-domain delta, not a Gaussian; its fitted σ
and its anisotropy of 2.83 are meaningless. Continuous cutoff sweep spans
σ ≈ 0.105 → 39.95, with a well-fitted Gaussian region of σ ≈ 0.74 → 17.

**The DC-gain claim is exactly true.** `|H(0,0) − 1| ≤ 1.1e-7` at every cutoff
under both paddings. My first pass appeared to show DC gain falling to 0.154 at
cutoff 7; that was a radial-binning artefact of my own (bin 0 spans several
frequencies and the near-global branch is a delta). Measuring `H[0,0]` directly
clears it. Flagging this because it is exactly the kind of false alarm the
project has been burned by.

### 3. Cost

`torch.utils.flop_counter.FlopCounterMode`, MACs = FLOPs/2. Whole block
(mining + both gates + proj + fuse), not just the branch bank:

| mining | dim | 128² | 256² | MACs/px/ch |
|---|---:|---:|---:|---:|
| pooling | 24 | 53.49 M | 213.95 M | 136.0 |
| pooling | 48 | 161.99 M | 647.97 M | 206.0 |
| pyramid | 24 | 45.25 M | 180.99 M | 115.1 |
| pyramid | 48 | 145.51 M | 582.05 M | 185.0 |

Params are trivial: 2,690 at dim 24; 9,074 at dim 48. Their quoted "63.3
MACs/px/ch" is the **branch bank only** — not a contradiction, a different
scope. Judge on the whole-block figure.

At the real w24 decoder insertion points (192@32², 96@64², 48@128²), three
blocks AdaIR-style: **+167,958 params (+1.010%)** and **+424 M MACs (+4.550%)**
against the 16,632,387 / 9.3275 G baseline. Inside the +2% / +8% budget.

### 4. ONNX legality of the primitive — the blocker

Fresh export of the s11_w24_kd baseline (**cache at `/tmp/base_w24_hist.json`
re-verified against it: exact match**, 28 op types, 16,632,387 params). Standalone
PAFB export, opset 17:

| op | in baseline? | gate class |
|---|---|---|
| `Softmax` | **no (0)** | **FORBIDDEN** |
| `ReduceMax` | no | **UNKNOWN** |
| `Equal`, `Expand`, `Where` | no | **UNKNOWN** (pooling mining only) |
| `AveragePool`, `Resize` | no | SUPPORTED → CONDITIONAL |
| `Div` | **yes, 136** | not new — already in the baseline from LayerNorm2d |

**On the two ops I was asked to flag specifically:** `Softmax` is the real
problem — it is in the gate's `FORBIDDEN` map by name and the w24 baseline emits
none. `Div` is a **non-issue on op-type grounds**: the baseline already emits
136 of them, so a normalise-by-sum replacement adds no new type (though `Div` is
INT8-CAUTION, so growth still escalates the verdict to CONDITIONAL).

### 5. PRE-REGISTERED ACCEPTANCE CRITERIA

Frozen before reading the port: `scripts/pafb_diag/pafbverify_criteria_frozen.md`,
md5 `78105821cbceee275df88fc893faf209`, **2026-09-17T13:48:30Z**. Summarised in
the Phase 2 table below.

---

## PHASE 2 — the port against those criteria

| # | criterion | tolerance | measured | verdict |
|---|---|---|---|---|
| AC1 | vendored == original | max abs diff 0.0 | **0.0** (pyramid; pure/blur/blur2) | **PASS** |
| AC2 | level→σ preserved | 2% | byte-identical ⇒ exact | **PASS** |
| AC3 | DC gain 1.0, all modes/norms | <1e-5 | **1.19e-7** (all 4) | **PASS** |
| AC4 | exact identity at init | 0.0 | **0.0** both modes | **PASS** |
| AC5a | only para1-gated params dead at init | exact set | exactly the 9 upstream params; `para1`,`para2` live | **PASS** |
| AC5b | para1 live ⇒ no dead params | zero exceptions | **0 dead**, min grad 4.5e-11 | **PASS** |
| AC5c | blur kernel = fixed binomial buffer | 0.0, no grad | **0.0**, buffer, `requires_grad=False` | **PASS** |
| AC5d | para1 ≠ 0 after 1 step | >0 | 9.99e-4; **0 dead** thereafter | **PASS** |
| **AC6** | **spatial w/ constant map == scalar** | **<1e-5** | **0.0 (bitwise)** | **PASS** |
| AC6b | identical param count | exact | 9,074 == 9,074; state_dict diff **0.0** | **PASS** |
| AC6c | identical op-type sets | exact | equal, both norms | **PASS** |
| AC6d | MAC delta between modes | ≤4% | **+3.66%** | **PASS** |
| AC6e | only GAP differs | inspection | confirmed; flag-flip is bitwise | **PASS** |
| **AC7a** | **Softmax count 0** | 0 | **1** | **FAIL** |
| **AC7b** | no new UNKNOWN ops | 0 | **4** (softmax) / **6** (expdiv) | **FAIL** |
| AC7c | new ALLOWED ops → CONDITIONAL | reported | `AveragePool`, `Resize` | noted |
| AC8 | +2% params / +8% MACs | budget | **+1.010% / +4.550%** (scalar), **+4.716%** (spatial) | **PASS** |
| AC10 | determinism | 0.0 | **0.0** | **PASS** |

### AC6 in detail — the check the whole experiment rests on

| test | result |
|---|---|
| random input, `para1=1.0`, modes differ | max abs **5.63e-3**, rel RMS **2.59e-4** |
| flip `pafb_spatial` on the spatial instance → scalar | **0.0 bitwise** |
| spatially-constant cutoff map → modes agree | **0.0 bitwise** (weight-map spatial std 0.0) |
| zero input → modes agree | **0.0 bitwise** |
| weight shapes | scalar `(2,8,1,1)`, spatial `(2,8,64,64)` |
| weights sum to 1 | dev ≤ 2.4e-7 both modes |
| `low + high == feat` | 2.4e-7 both modes |

**A trap I fell into, and so may the builder.** My first run of this check
reported the modes agreeing to 0.0 *on a random input* — which looks like the
mode switch being dead. It was not: with the default `para1_init=0.0` the block
is an **exact identity**, so both modes return `y` and every comparison passes
vacuously. **Any mode-separation test run at default init is worthless.** The
table above is re-run at `para1=1.0`. If the builder's own check script used
default init, its AC6 result means nothing.

`weight_norm` equivalence: softmax vs expdiv agree to **5.96e-8**, stable at 20×
logit scale. The two lowerings are interchangeable numerically.

### AC7 in detail — all four configurations FAIL

| config | new op types | FORBIDDEN | UNKNOWN | verdict |
|---|---|---:|---:|---|
| scalar/spatial + `softmax` | AveragePool, **Equal**, **Expand**, **ReduceMax**, Resize, **Softmax**, **Where** | 1 | 4 | **FAIL** |
| scalar/spatial + `expdiv` | AveragePool, **Equal**, **Exp**, **Expand**, **ReduceMax**, **ReduceSum**, Resize, **Where** | 0 | 6 | **FAIL** |

The gate's contract: *"Any new op type that is FORBIDDEN or UNKNOWN … returns
FAIL, and a FAIL is terminal for that design — redesign the block, do not waive
the gate."*

**The builder's own op table is incomplete.** It lists `AveragePool`, `Resize`,
`ReduceMax`, `Softmax`. It omits **`Equal`, `Expand`, `Where`**, which come from
`F.adaptive_avg_pool2d(x,1).expand(-1,-1,h,w)` in the global branch traced with
`h,w` read off the tensor. This is not a new discovery for this project —
`src/models/student_v3.py:82-93` already records *"dynamic-shape Expand"* among
the lowerings that were unsupported. `expdiv` does not help: it removes the one
FORBIDDEN op and adds two more UNKNOWN ones.

**But none of this requires a redesign.** Three of the five are cheap:

* `Equal`/`Expand`/`Where` — **delete the `.expand()`**. `low` is built as
  `sum(w[:,k:k+1] * branch_k)`, and a `(B,C,1,1)` global branch broadcasts
  against `(B,C,H,W)` for free. The expand is not needed at all.
* `ReduceMax` — from `SpatialGate`'s channel max and `ChannelGate`'s `amax`.
  **This repo has already solved this once**: `src/models/separable_band_gate.py:49`
  drops max in favour of mean-only, for exactly this reason.
* `Softmax` — the only genuinely open one, and `expdiv` shows the obvious
  substitutes are also unlisted. Note the constraint it must preserve: AC3, the
  exact DC gain of 1.0, which I verified holds to 1.2e-7 and which is the
  INT8-overflow guarantee.

Fixing the first two leaves a single op to argue about instead of five.

### Other findings

**`feat_size` is a crash, not a degradation — confirmed.** Without it,
`17×9` raises *"Given input size: (48x2x1). Calculated output size: (48x1x0)"*
and `8×8` likewise; `16×16` is fine. The builder documented this accurately.
Training at `patch_size: 128` gives a shallowest decoder feature of 16×16, so
it survives *by one level*. **`feat_size` must be wired at every insertion
point** — treat it as a launch precondition, not a nicety.

**Gradient asymmetry between the arms.** At `para1=1e-3`, max|grad| on the rate
head — the cutoff predictor, the entire point of the block:

| param | scalar | spatial | ratio |
|---|---:|---:|---:|
| `mining.rate.2.weight` | 4.52e-11 | 6.69e-09 | **148×** |
| `mining.rate.0.weight` | 5.46e-11 | 9.49e-09 | **174×** |

Expected — the spatial head accumulates over H·W positions where the scalar head
sees one pooled value — and Adam's second-moment normalisation absorbs much of a
uniform scale difference. But it is not nothing: the two arms do not learn their
cutoff at the same rate, and that is a difference between them *other than* the
one the experiment intends to isolate. It does not break AC6 (which is about the
forward function) but it belongs in the pre-registration.

**The modes start nearly identical.** At init the spatial weight map has spatial
std 0.0116 on weights spanning [0.061, 0.250], and the two modes' outputs differ
by 2.59e-4 relative RMS. Any arm difference must be *learned*. Against a primary
bar of derain ≥ 36.44 (+0.30 dB over the S11-W24-KD control) and a single-draw
SE of 0.284 dB, two arms that begin this close are a real risk of returning a
sub-floor difference — which would join the five frequency blocks that have
already returned null here.

**The stationarity framing is weaker than the oracle it invokes.** The builder's
own caveat is correct and I confirm it: `SpatialGate` multiplies the low band by
a per-pixel sigmoid map in *both* modes, so only **stage 1** is stationary in
scalar mode. Scalar mode is **not** an instance of the +0.87 dB
stationary-filter oracle, and must not be reported as one.

**The block is not a stationary filter at the scales it actually runs.** At the
real decoder feature sizes, under deployment padding, the fraction of output
power no shift-invariant `H` explains:

| cutoff | 256² | 64² | 32² | 16² |
|---|---:|---:|---:|---:|
| 3 | 0.26% | 5.9% | 11.1% | **22.5%** |
| 4 | 0.29% | 11.7% | 19.4% | **37.2%** |
| 5 | 0.42% | 19.7% | 26.2% | 13.6% |

This is boundary-driven, not aliasing — a true Gaussian is worse — and the DC
gain stays exactly 1.0 throughout. But every frequency-domain claim made about
this block was measured at 256² on whole images, where the number is under 1%.
At 16×16 it is 37%. **Do not carry the 256² characterisation into a claim about
what the block does inside the network.**

---

## WHAT I COULD NOT VERIFY

1. **The full-model gate diff.** I exported the block **standalone** at 64².
   The authoritative test is `scripts/block_export_gate.py` on the integrated
   student, which needs `student_v3.py` wiring the coordinating session owns and
   which did not exist while I ran. Constant folding may remove some
   `Shape`/`Gather`/`Cast` traffic in context. It will **not** remove `Softmax`,
   `ReduceMax` or the `Expand` triple — those are data-path ops — so the FAIL
   stands, but the exact histogram will differ. **Re-run the real gate after
   integration.**
2. **Anything on device.** No INT8 leg, no Qualcomm AI Hub job, no latency. Per
   `block_budget.md`, FP32 export success is not deployability, and two audited
   methods passed FP32 and failed INT8. The `AveragePool`/`Resize` CONDITIONAL
   cannot be resolved without a real job.
3. **Whether the arms will separate.** I verified the *instrument*, not the
   effect. Nothing here says per-pixel cutoffs help derain.
4. **`mining="pyramid"` beyond export and cost.** All Phase 2 behavioural checks
   ran on `mining="pooling"` (the default, and what the arms will use).
5. **Non-square and eval-resolution behaviour end-to-end.** I verified the
   `feat_size` crash boundary on synthetic shapes only; I did not run a full
   eval pass at `rain100L`/`bsd68` resolutions.
6. **The builder's own check script.** I did not read or run
   `/tmp/pafbbuild_identity.py`; everything above is independently re-derived.
   I therefore cannot say whether its results agree with mine — only that mine
   are what they are. Note in particular that if it tested AC6 at default
   `para1_init=0.0`, its mode-separation result is vacuous.
7. **Seed sensitivity of the gradient asymmetry.** The 148×/174× ratio is one
   seed at one size. The direction is structural; the magnitude is not pinned.
