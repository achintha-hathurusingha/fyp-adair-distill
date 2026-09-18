# Two-Paper Research Plan — Frequency Mining for a Deployable Restoration Student
### v1, 2026-09-03. From the PI's two-paper vision, broken down by a 3-agent analysis + the project record.

## 0. The core insight, verified

- **AdaIR's frequency mining is a per-image scalar → an axis-aligned BOX in the spectrum** (`net/model.py:345`: one `sigmoid(conv(GAP(x)))` threshold sets a rectangular window). In space that box is a full-support **2D sinc with ringing — isotropic, directionally blind by construction.**
- **A plain CNN is already a frequency analyzer** — Plancherel, verified 1.97e-16: `conv → square → global-pool = per-band spectral power`, no FFT. This is the bridge from AdaIR's FFT mask to a deployable spatial block.
- **THE GAP (both mechanism agents ranked it #1):** AdaIR mines an *isotropic, global, boxy* mask, but its hardest task — **derain — is oriented and spatially local.** A successor that computes *oriented, local* band power without any FFT attacks the one place AdaIR's geometry cannot reach.

## 1. The attention question — ANSWERED (the PI's question)

**The student needs zero softmax attention anywhere the teacher has it.** The teacher's attention is two different things:

| teacher attention | what it does | student needs it? |
|---|---|---|
| **MDTA** (every transformer block) | channel mixing, inherited from Restormer "without independent justification" — *not* frequency | **No** — already replaced by NAFNet SCA (softmax-free), load-bearing in our decoder |
| **FreModule cross-attention** | the frequency-refinement step; AdaIR's ablation: **+1.58 of +3.03 dB is linear gating**, only the final **+0.72 dB** is nonlinear | **Mostly no** — DFMG rebuilds the linear +1.58 FFT-free; the +0.72 residual, *if real*, is served by **softmax-free LKA**, never MDTA |

So: **no MDTA, no softmax. A softmax-free multiplicative gate (LKA-style) only where a linear block is provably capped** (S0.1's +0.22 dB linear ceiling vs the 3.48 dB derain gap) — and that cap is an experiment, not an assumption.

---

## PAPER 1 — "An FFT-free oriented frequency-mining block for deployable all-in-one restoration"
*Teacher-free. The module + the derivation + the deployment.*

**Contribution.** DFMG-G: oriented **Plancherel** band-power mining (`conv→square→pool`, no FFT) + a softmax-free **LKA refine** stage, NPU-exportable (Gate-G1 clean, 6 ops, +0.30% params, reparameterizes to one conv). Novelty vs AdaIR: the selection signal is measured from the network's own convolutions, oriented and local, not a global image FFT box. Vs SFNet/FSNet: B scalar gains + one small gate over a *static* bank, not per-pixel dynamic-unfold kernels (6 ops vs 19).

| stage | what | cost | gate |
|---|---|---|---|
| **P1.0** | **Oriented-band oracle pre-check** — rerun the strip-holdout probe at W=96/128 on ORIENTED geometry (S0.4 left it non-converged, still falling at W=64) | **0 GPU, CPU mins** | **GO only if oriented adaptive advantage plateaus ≥ +0.20 dB. If it keeps falling, the mining half inherits S0.4's null and only LKA refine can carry the paper.** |
| P1.1 | Train `B0V3-DFMG` (DFMG-G) vs two controls: S3.3 linear-only block, and plain LKA. Primary task **derain** | ~1 GPU-day ×3 arms | beat linear control by **> derain floor** (0.108 late / 0.192 early), pre-registered |
| P1.2 | Ablate mining vs refine (DFC-aux λ=0 vs λ>0; refine on/off) — attribute any gain | ~1 GPU-day | isolate what carries the effect |
| P1.3 | NPU export + real AI Hub latency (FP32/INT8) of the merged graph | 0 GPU | must not blow the operator budget |
| P1.4 | Multi-seed + no-regression check on denoise/dehaze (≤ 0.07 dB) | ~2 GPU-days | reportable at n≥2 |

**Claim, scoped narrowly:** surpass the linear-block control on **Rain100L derain** at a deployable INT8 budget. Stretch headline (not the pass bar): match/beat the AdaIR teacher's absolute derain at ~4× fewer params.

**Risk:** the oriented geometry may not converge (P1.0 is the cheap gate for exactly this). Mitigation: if mining is null, the paper narrows to "a softmax-free LKA refine recovers AdaIR's nonlinear frequency residual, deployably."

---

## PAPER 2 — "Distilling frequency-selection decisions across representations: an FFT teacher into a spatial band-power student"
*The distillation method + the empirical when-it-helps. Built as increments on Paper 1's best arm — never redefines the module.*

**Contribution.** The **ρ-alignment**: AdaIR's FreModule already emits spatial `low`/`high` tensors; apply the *same Plancherel identity* to get a teacher ratio **ρ_T = P_low/(P_low+P_high)** per block at zero added FFT cost; the student's `band_power()` coarsened to low-vs-oriented-high gives **ρ_S** in identical currency. The FFT mask and the spatial band-power become one object — that is what makes cross-representation distillation well-posed. Loss: `SmoothL1(ρ_S, ρ_T.detach())`, augmenting feature-KD on disjoint sites.

| stage | what | cost | gate |
|---|---|---|---|
| **P2.0** | **Feasibility + blocker check** — extract ρ_T via a forward hook on `fre_i.fft`; confirm the *released* teacher's mask is degenerate (`active≈0` at our resolution) and secure the fine-tuned **"soft" freqfix checkpoint** as Paper 2's teacher | **0 GPU** | **STOP if ρ_T is constant on every available teacher — no informative target, no paper.** |
| P2.1 | Freq-KD arms on `B0V3-DFMG`, primary task **dehaze** (freq mining strongest; feat-KD already +0.577): (A) block alone, (B) +feature-KD, (C) +freq-KD, (D) both, + **shuffled-ρ_T negative control** | ~3–4 GPU-days | `(C−A)` isolates frequency-specific transfer; `(B−A)` rules out "any teacher helps"; shuffle rules out KD-as-regularizer |
| P2.2 | Stress test on **derain** — only after the running `DERAIN-ONLY-KD` resolves the KD sign-reversal | ~1 GPU-day | derain is where KD currently *hurts*; design accordingly |

**The blocker, stated up front:** the only teacher with a non-degenerate mask is the freqfix "soft" checkpoint, *not* the main teacher behind every other KD number — so Paper 2's headline must control a **"different teacher" confound**, or it reads as "a better teacher helped," not "frequency transfer helped." P2.0 is where this is settled.

---

## Ordering & resources

**Zero-GPU gates first — both are go/no-go and cost nothing:**
1. **P1.0** — oriented-band oracle at W=96/128. Decides whether Paper 1's mining half is alive.
2. **P2.0** — ρ_T extraction + freqfix-checkpoint availability. Decides whether Paper 2 has a target at all.

**Then GPU** (placement pending the capacity check now running; devon reserved for the PI's other process): P1.1 is the first training, once P1.0 clears.

**Currently running (unchanged):** `DERAIN-ONLY-KD` (devon, KD sign-reversal, feeds P2.2), `b0v3_s2` (qbits, S4.2 3rd seed, the Paper-1 control's multi-seed).

## The two headlines, if both land
- **Paper 1:** *A convolutional network is a frequency analyzer by Plancherel; an oriented, local, FFT-free realization beats AdaIR's isotropic frequency box on derain at a deployable INT8 budget.*
- **Paper 2:** *Frequency-selection decisions transfer across representations — an FFT-domain teacher supervises a spatial band-power student through a shared Plancherel energy ratio — and we chart when that transfer helps vs hurts per degradation.*

---

## P1.0 RESULT — oriented mining oracle: GO (2026-09-03)

Gate for Paper 1's mining half. Oriented per-IMAGE band-gain vs GLOBAL, DC-pinned,
vertical-strip holdout, extended to wide strips (S0.4 left it "falling at W=64"):

| strip W | oriented adaptive − global (dB) | self-check (=0) |
|---:|---:|---:|
| 32 | +0.948 | 0.0e+00 |
| 64 | +0.910 | 0.0e+00 |
| 96 | +0.817 | 0.0e+00 |
| 128 | +0.870 | 0.0e+00 |

**GO — plateaus at ~+0.85 dB, well above the +0.20 bar, not decaying to zero.**
The S0.4 "oriented never converged" concern was an artifact of narrow strips; at
W=96/128 the oriented per-image oracle is a stable +0.82–0.95 dB.

**A self-caught error, logged.** The first P1.0 averaged per-strip gains
(`a=mean(alphas)`) and applied the mean — which collapses "adaptive" to "static"
by construction, returning a trivial ≈0 that would have been a **false NO-GO**.
Caught by the degenerate-collapse reasoning; the corrected per-image-vs-global
oracle carries the **degenerate-parameter identity self-check** (replace each
image's alpha with the global one → must equal the global score exactly → 0.0e+00
at every width), confirming the fixed harness does not inflate.

**Standing caveat:** oracle = GT-access, bounds what is AVAILABLE, not REACHABLE.
`B0V3-DFMG` (training) is the test of how much of the +0.85 a trained,
DFC-supervised predictor captures. Scope: Rain100L (synthetic rain).

**Scripts:** `scripts/p1_0_fixed.py` (valid), `scripts/p1_0_oriented_strip.py`
(the degenerate first attempt, kept as the failure record).

---

## Overnight results — 2026-09-03 (recorded 11:55)

### 1. KD SIGN REVERSAL SETTLED — KD is NEUTRAL on single-task derain

| arm | peak derain | @iter |
|---|---:|---:|
| DERAIN-ONLY (GT-only) | 37.135 | 27k |
| DERAIN-ONLY-KD (+KD)  | 37.182 | 60k |
| **KD effect** | **+0.047 dB** | within the 0.108–0.192 derain floor |

**Interpretation.** The −0.388 dB KD derain penalty measured in the 3-task setting is
**NOT an intrinsic property of KD on rain.** In isolation KD is neutral (+0.047, below
floor). The penalty is a *multi-task interaction* — it appears only when the model must
also serve denoise and dehaze. This materially changes Paper 2's premise: freq-KD is not
disqualified on derain; it is disqualified on derain *under task competition*.

### 2. DFMG early read — gains on BOTH derain and dehaze (iteration-matched, same eval)

Valid control = `b0v3_s2` (identical config except the DFMG flag, identical eval sets,
launched 36 min apart on the same card). DFMG seed0 vs control seed2:

| iter | Δ derain | Δ dehaze | Δ denoise |
|---:|---:|---:|---:|
| 27k | +0.309 | +0.233 | ~0 |
| 30k | +0.408 | +0.451 | −0.011 |
| 33k | **+0.414** | **+0.492** | −0.012 |

Both exceed their reproducibility floors (derain 0.108–0.192; dehaze 0.088–0.203), are
**consistent and growing across three consecutive checkpoints**, and denoise is flat —
exactly the designed behaviour (nothing was added for denoise).

**The dehaze gain is as large as the derain gain.** This vindicates the PI's repeated
challenge to derain-centering, and matches AdaIR's own ablation (frequency mining is
worth most on dehaze, the smooth/global/low-frequency task).

**Caveats, stated up front:** (a) SEED-CONFOUNDED — DFMG is seed0, control is seed2; a
single |d| draw has CV 0.756, so this is one pair, not an estimate; (b) EARLY — 33k of
90k, gaps can close; (c) the proper control is a same-seed pair, still to be run.

### 3. A near-miss logged (measurement-failure catalogue)

The same-seed comparison against `b0v3` seed0 showed DFMG "worse" by −0.75 derain and
−4.23 dehaze. That is **the eval-leak signature, not a result**: seed0 (Aug 30) validated
on `test/{derain,dehaze}/demo` (leaked) while both Sep-3 runs validate on
`rain100L`/`sots_clean` (clean). The deltas reproduce the known leak offsets (0.58 derain,
4.58–4.92 dehaze) almost exactly. Verified from each run's `config.yaml`, not assumed.
**Rule reaffirmed: never compare PSNR across runs without first checking the eval roots.**

### 4. Infrastructure loss and recovery

hirusha's vLLM (Qwen2.5-VL-7B, `--gpu-memory-utilization 0.85` ≈ 13.9 GB) started on
qbits ~07:20 and OOM-killed BOTH our jobs within 3 minutes (b0v3_dfmg at 33k, b0v3_s2 at
39k) — no error in either train.log, an abrupt eviction. The overnight monitor did not
fire between 06:07 and 11:52, so this went unhandled for ~4.5 h. Both runs were migrated
to devon (now fully free) and **resumed from their checkpoints** — no iterations lost.
**Lesson: qbits is not safe for unattended multi-hour runs while the vLLM server is in use.**

---

## Teacher reference SETTLED — 2026-09-03 12:20 (`scripts/eval_teacher_all_tasks.py`, fresh run)

**All-in-one AdaIR teacher (`adair3d.ckpt`) on the student's own clean eval sets**
(bsd68 / rain100L / sots_clean, identical harness):

| task | teacher | B0V3-KD-FEAT @90k (clean) | gap |
|---|---:|---:|---:|
| denoise | 31.2534 | 30.794 | 0.459 |
| derain  | 38.6412 | 35.159 | 3.482 |
| dehaze  | **30.0719** | 29.744 | **0.328** |
| mean    | 33.3222 | | |

**Two things resolved.**

1. **The dehaze contradiction is explained: two different teachers.** `sots_clean_gap.json`
   reports 31.330 on sots_clean — that is the **single-task dehaze SPECIALIST**
   (`adair-single-dehaze.ckpt`). The **all-in-one** teacher scores **30.072** on the same
   set, giving exactly the recorded 0.328 gap. Both numbers were always correct; the
   checkpoint difference had not been noted. For an all-in-one student the correct
   reference is **30.072**, not 31.330.
2. **The results-audit "UNVERIFIABLE" flag on the teacher table is cleared.** denoise
   31.2534 and derain 38.6412 are re-derived from scratch here, matching the values the
   plan had only asserted in prose. All three corrected gaps (3.482 / 0.459 / 0.328)
   reproduce exactly.

**Consequence for DFMG.** The dehaze teacher gap is only **0.328 dB** while DFMG's
measured dehaze gain over a matched control is **+0.492 dB** at 33k. If that gain survived
to convergence the student's dehaze would reach ~30.24, i.e. **past the all-in-one
teacher**. On derain the same gain closes only ~12% of the 3.482 dB gap. This is the
quantitative reason dehaze — not derain — is the task where this block can plausibly
reach teacher parity, and it corroborates the PI's repeated push against derain-centering.
**Not yet a claim:** 33k of 90k, and the control is a different seed (`b0v3_s0_clean`,
the paired same-seed control, is now training to remove that confound).

---

## SIDE TASK (logged 2026-09-03, not scheduled) — is the norm swap safe on derain?

**Question.** StudentV3 replaces stock NAFNet's `LayerNorm2d` with `affine_clamp` at full
resolution (`full_res_norm_type: affine_clamp`, `clamp_bound: 8.0`, `enc_clamp_stages: [3]`,
`deep_clamp_bound: 32.0`). Could that cost quality?

**What is measured** (`reports/norm_quality.md`, Task 1.5b):

| arm | normalization | BSD68 | Δ | INT8 ms |
|---|---|---:|---:|---:|
| Q-A | LayerNorm2d everywhere | 31.019 | +0.000 | 2.513 |
| Q-F (**ours**) | affine @ full-res, LayerNorm deeper | 31.014 | **-0.005** | 1.580 (1.59x) |
| Q-E / E1 / E2 / E3 | affine everywhere (+4 rescue attempts) | 25.1-26.7 | -4.3 to -5.9 | **all DIVERGED (nan)** |

So the partial swap is effectively free and buys 1.59x INT8; the full swap is untrainable
(4 variants, all nan) — which is why only full-resolution was changed.

**The untested part.** That ablation is **denoise-only, w16_b8, 30k iters, single seed**.
The report's own caveats say derain/dehaze "may respond differently to the loss of
normalization" and that a 30k ranking "is not guaranteed to hold at full training length."

**Why this matters now.** Derain is the ONLY remaining real gap (-3.482 dB to teacher),
and it is exactly the task the norm swap was never validated on. Every current arm
(b0v3, b0v3_dfmg, b0v3_s2, b0v3_s0_clean) carries `affine_clamp` at full-res, so if it
does cost derain quality, that cost is inside every number we have — invisible, because
there is no LayerNorm-everywhere 3-task control at 90k.

**Cheapest resolution when a GPU frees:** one arm, `B0V3` with
`full_res_norm_type: layernorm2d` (everything else identical), 90k, compared to the
existing `b0v3` seed-matched control on derain. ~1 GPU-day. Until then the correct
statement is "validated on denoise, assumed on derain."

**Do not** attempt affine-everywhere again without a new stability idea — F6 already
recorded four failures.

---

## ARM COMPLETE — B0V3 seed2 (`b0v3_s2`), 90k, 2026-09-03 18:02

Re-scored from `last.pth` through the identical harness as `clean_eval_rescore.json`
(raw `ck["model"]`, `Trainer.validate()`, clean sets) — `scripts/rescore_arm.py`,
recorded in `reports/arm_rescores.json`.

| | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| **B0V3 seed2** (this run) | 30.591 | 35.038 | 28.327 | 31.318 |
| B0V3 seed1 (existing reference) | 30.649 | 35.547 | 29.167 | 31.788 |
| **difference** | −0.058 | **−0.509** | **−0.840** | −0.470 |
| gap to teacher | −0.662 | −3.603 | −1.745 | −2.004 |

### The finding, and its confound

Two runs of the **same architecture and training config** (verified by diffing the runs'
own saved `config.yaml` — every difference is in the eval section, which is read-only and
cannot affect training) land **0.509 dB apart on derain and 0.840 dB apart on dehaze**.
That is **4–9× the recorded reproducibility floors** (derain 0.108–0.192,
dehaze 0.088–0.203).

**But this is NOT clean seed variance.** `b0v3_s2` was OOM-killed by a collaborator's vLLM
at 39k and resumed on a different GPU (qbits 4080S → devon 4090). So the spread conflates
three things: seed, a mid-run interruption, and a hardware change. The floors were measured
on uninterrupted same-host pairs, so they do not cover this case.

### What this changes about how we read deltas

- **Do not compare any interrupted arm against an uninterrupted reference.** The
  `B0V3-KD-FEAT` / `B0V3` seed1 numbers came from uninterrupted runs; `b0v3_s2` and
  `b0v3_dfmg` were both interrupted and resumed.
- **`b0v3_dfmg` vs `b0v3_s2` remains the fairest available comparison** — both were
  interrupted and resumed under the same circumstances, so that confound largely cancels
  in their delta. It stays the primary DFMG read.
- **The cleanest pair going forward is `b0v3_dfmg_v2` vs `b0v3_s0_clean`** — both started
  fresh on devon today and have not been interrupted. That is now the comparison to trust.
- An uninterrupted seed pair is still needed to put a real number on 90k seed variance.
  Until then, treat any single-pair delta below ~0.5 dB as unproven.

---

## ARM COMPLETE — B0V3-DFMG v1, 90k, 2026-09-03 18:21

First full-length result for the frequency-mining block. Both arms re-scored from
`last.pth` through the identical harness (`scripts/rescore_arm.py`, raw weights, clean
sets), so this is a like-for-like comparison.

| arm (90k, clean) | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| **B0V3-DFMG v1** | 30.589 | **35.268** | **28.707** | **31.522** |
| B0V3 seed2 (matched control) | 30.591 | 35.038 | 28.327 | 31.318 |
| **delta** | −0.001 | **+0.230** | **+0.381** | **+0.203** |

### Against the seed-noise floors (late window)

| task | delta | floor | ratio | verdict |
|---|---:|---:|---:|---|
| derain | +0.230 | 0.108 | **2.1×** | above floor |
| dehaze | +0.381 | 0.203 | **1.9×** | above floor |
| denoise | −0.001 | 0.066 | 0.0× | flat — as designed (nothing added for denoise) |

### Gap to the AdaIR teacher

| | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| DFMG v1 | −0.664 | −3.373 | −1.364 | **−1.801** |
| control | −0.663 | −3.604 | −1.745 | −2.004 |

The block closes **0.203 dB of the mean teacher gap** relative to its own control, with the
gain split across derain (+0.230) and dehaze (+0.381) and denoise untouched — exactly the
designed behaviour.

### Verdict: promising, NOT established

Both task deltas clear their floors by ~2×, and the denoise null is a good sign the effect
is not a global shift. **But this is a single pair (n=1)**, and today's `b0v3_s2` completion
showed that two same-config runs can differ by **0.51 derain / 0.84 dehaze** at 90k — larger
than these deltas — once an interruption is involved.

Mitigating that: **DFMG v1 and its control were both OOM-killed and resumed under the same
circumstances**, so that confound largely cancels in their delta. This is the fairest
comparison currently available.

**Confirmation comes from `b0v3_dfmg_v2` vs `b0v3_s0_clean`** — both started fresh on devon,
neither interrupted. If that pair reproduces a positive delta of similar size, the effect is
real; if it collapses, this was run-to-run variation. Do not quote +0.230/+0.381 as a
finding until that pair lands.

Note also the absolute numbers sit **below** the earlier uninterrupted runs
(B0V3 seed1 derain 35.547 vs DFMG's 35.268) — consistent with an interruption penalty
affecting both arms equally, which is why only the *delta* is interpretable here.

---

## ARM STOPPED — B0V3-DFMG-V2 at 24k, 2026-09-03 22:18

Stopped early on a consistent derain regression against its fresh, uninterrupted control.

`dfmg_v2 − s0_clean`, iteration-matched (both started fresh on devon, neither interrupted —
the cleanest pair we have):

| iter | derain | dehaze | denoise | mean |
|---:|---:|---:|---:|---:|
| 9k | −0.259 | +0.334 | −0.001 | +0.025 |
| 12k | −0.204 | +0.828 | +0.005 | +0.210 |
| 15k | −0.183 | +0.756 | +0.025 | +0.199 |
| 18k | −0.235 | +0.269 | +0.035 | +0.023 |
| 21k | −0.236 | +0.101 | +0.032 | −0.034 |
| 24k | −0.201 | +0.411 | +0.038 | +0.083 |

Six consecutive checkpoints, derain −0.18 to −0.26, at/above the early-window floor
(0.192). **The opposite sign to v1**, which was **+0.386 on derain at the same 24k point**.
Dehaze positive but swinging as expected for that task.

### My methodology error

**V2 changed two things at once** — the basis-parameterised bank *and* the DFC supervision
loss — so the regression cannot be attributed. That was my mistake; this project's own
discipline is one variable at a time, and I broke it.

### The interpretation I under-weighted

I diagnosed v1's bank drifting off the oriented basis (cos 0.05–0.39) as *losing valuable
geometry*, and built v2 to prevent it. The equally consistent reading is the opposite:
**training drifted away from oriented because oriented was not optimal**, and v2 forces the
filters back into a subspace they had deliberately left. The P1.0 oracle showed oriented
band-gains carry +0.85 dB of *available* headroom with GT access — it never showed that a
*trained* network's best solution lies in that subspace.

### The ablation now running

| arm | basis bank | dfc_weight | isolates |
|---|---|---|---|
| **B0V3-DFMG-BANK** (launched 22:20) | **on** | 0.0 | change 1 — the bank |
| B0V3-DFMG-DFC (queued) | off | 0.05 | change 2 — the supervision |

Both otherwise identical to `b0v3_dfmg` (v1), seed 0, so v1 is the shared reference.
If BANK reproduces the derain regression, the constraint is the cause and the free-weight
bank should stay. If BANK is clean, the DFC target is pulling the gains off the PSNR optimum.

**v1 remains the standing DFMG result** (+0.230 derain, +0.381 dehaze vs its matched
control, both above floor) — unaffected by this.

---

## BUG — the DFC loss was inert for the whole of B0V3-DFMG-V2 (found 2026-09-03 23:45)

### How it was caught

`B0V3-DFMG-BANK` (basis bank ON, `dfc_weight` 0) produced values **bit-identical** to
`B0V3-DFMG-V2` (basis bank ON, `dfc_weight` 0.05) at both 3k and 6k — dn 28.904 /
dr 28.131 / dh 26.962 — and identical deltas vs `s0_clean` to three decimals. Two configs
differing in a loss weight cannot produce identical numbers unless the weight does nothing.

### Root cause

`build_config()` carries only a fixed set of top-level YAML sections and **silently drops
unknown ones**. Measured on the run's own saved config:

```
yaml keys  : arch, data, dfmg, eval, experiment, loss, model, optim, schedule, train
saved keys : arm, config_source, data, description, eval, loss, model, optim, ...
DROPPED    : arch, dfmg, experiment
```

My top-level `dfmg: {dfc_weight: 0.05}` block never reached the trainer, so
`cfg.get("dfmg", {}).get("dfc_weight", 0.0)` returned 0. Confirmed independently: neither
run's history contains the `dfc_last` field, which is logged whenever `dfc_weight > 0`.

**Same failure class as the pre-registration comment stripped by the trainer earlier** —
putting configuration somewhere the pipeline does not carry, and getting no error.

### What this changes scientifically

**B0V3-DFMG-V2 was NOT two changes — it was one.** The DFC term was inert, so V2 ≡ BANK.
Therefore the derain regression (−0.18 to −0.26 over six consecutive checkpoints vs the
fresh control) is attributable to **the basis-parameterised bank alone**, with the data
already in hand. No further BANK arm is needed.

**Conclusion: constraining the bank to the oriented basis HURTS derain.** This supports the
reading I under-weighted: v1's bank drifted away from the oriented basis because oriented is
not where the optimum lies, and forcing it back costs accuracy. **The free-weight bank (v1)
stays.**

Correction to the previous note: my self-criticism there ("V2 changed two things at once")
was wrong in an interesting way — it changed one, because the second never took effect.

### Fix applied

- `trainer.py` now reads `cfg["loss"]["dfc_weight"]` (the `loss` section survives
  `build_config`), with a comment recording why.
- `configs/train/b0v3_dfmg_dfc.yaml` moves the weight under `loss:`.
- `B0V3-DFMG-BANK` stopped at 6k as a bit-identical duplicate of V2.
- `B0V3-DFMG-DFC` launched 23:50 — **verified `dfc_weight: 0.05` is present in its saved
  config**, so the term is live. Next verification: `dfc_last` must appear in its history at
  the 3k checkpoint. If it does not, the term is still inert and the arm must be stopped.

This is now the only untested DFMG change: free-weight bank (as v1) + DFC supervision.


---

# TWO-AGENT REVIEW — 2026-09-04

A plan-review agent and a targeted literature-review agent, run in parallel against the
current state. Both produced corrections to claims this project was making.

## A. The oracle-vs-regression tension is RESOLVED — they measure different axes

P1.0 fixes an oriented band **geometry** and asks only whether per-image combination
weights (alpha) beat one global alpha. That is the +0.82-0.95 dB adaptivity headroom.
It says **nothing** about whether the filter *shapes* must stay oriented.

`OrientedBasisBank` tested the different question -- constraining the depthwise filter
shapes to a 3-atom dictionary -- and regressed derain. So the finding is
**"an unsupervised oriented-SHAPE constraint hurts"**, NOT "adaptive band gating fails".

This is consistent with the project's own S0.1 result, which already showed that at
deployment an oriented bank and a free k x k conv have **identical capacity**
("orientation is an inductive bias, not capacity"), and -- decisively -- that a **random
support of the same size loses 0.86-2.05 dB**. A 3-atom basis is far more restrictive than
oriented4's 49 taps, and v1's free bank had drifted to cosine 0.05-0.39 from its oriented
init: gradient descent wanted something outside that span. Forcing it back in is
structurally the wrong-subspace experiment S0.1 already showed is costly.

**The literature independently confirms the regime boundary.** No paper was found where a
fixed oriented dictionary beats free filters in restoration; every positive DCFNet/steerable
result is *classification*. FILTRA reports steerable filters are disadvantaged on
high-frequency-texture data; Wang et al. (ICML'22) show strict structured constraints hurt
when the true symmetry is **imperfect** -- and rain is imperfectly oriented (curved,
motion-blurred, continuously angled). Our -0.18 to -0.26 dB sits exactly where theory
predicts. **This converts a failed experiment into a defensible negative result with a
mechanism.**

## B. CORRECTION -- "capacity turns over" is NOT supported, and is retracted

| comparison | delta | vs run-to-run noise (0.51-0.84 dB) |
|---|---:|---|
| total spread 7.45M -> 29.46M (4x params) | 0.168 dB | 3-5x smaller |
| w24 - w32 ("turnover") | **0.089 dB** | **6-9x smaller** |
| w24 - B0V3-KD-FEAT | 0.057 dB | 9-15x smaller |

Every capacity difference is far inside the noise this project measured on its own
architecture. **We cannot rank these models.** The claim "w24 beats w32 / capacity turns
over" is withdrawn from the comparison PDF and this plan.

**What survives, and it is the claim that matters for deployment:** quadrupling capacity
buys **no measurable quality**, so 7.45M is the right choice. That is a clean negative
result; the ranking was never supportable.

## C. Paper 1's contribution statement names an UNBUILT component

The stated contribution includes "a softmax-free LKA refine stage". **No LKA class exists
anywhere in `src/`** -- `decoder_freq_mining.py` implements bank -> power -> squeeze-excite
-> merge -> residual only. Stage P1.2 ("ablate mining vs refine") is therefore
**unexecutable as written**.

Also: "oriented" now describes only the **initialisation**, not the trained artifact
(cosine-to-init as low as 0.05).

**Revised one-sentence claim:** *A plain depthwise gate computes its own per-band spectral
power via a verified Plancherel identity (conv -> square -> pool), with no FFT; seeding it
at an oriented, rain-geometry-matched init helps optimisation, but the filters must stay
free -- constraining them to remain oriented measurably hurts derain.*

## D. NOVELTY -- partly pre-empted, must be narrowed

- **Pre-empted:** "a CNN can emit frequency information without an FFT" -- FcaNet (ICCV'21)
  already proved GAP is the lowest DCT coefficient and built multi-spectral channel
  attention from fixed-basis spatial projections with no FFT; *Learning in the Frequency
  Domain* (CVPR'20) did FFT-free frequency-domain learning the same year. Also pre-empted:
  "mine and modulate frequency subbands in a restoration decoder" (AdaIR / SFNet / FSNet /
  CSNet).
- **NOT pre-empted:** the Plancherel `conv -> square -> pool` identity as an *exact,
  numerically verified* band-**power** estimator (not merely DCT-analogous), used for
  decoder-stage gating in all-in-one restoration, with systematic NPU op-level export
  verification. No source combines that triad.

## E. Documentation hazard -- "+0.85 dB" names two different quantities

The figure is used for BOTH S0.1's synthetic-rain linear ceiling (whose **real-rain** value
is only +0.22-0.28 dB, and which `attention_decoder.md` explicitly says does not apply to
the benchmark) AND P1.0's Rain100L adaptivity headroom. **Any thesis text must disambiguate
which one it cites.**

## F. Stale claims corrected

`student_v3/design.md` sections 6 and 7 are falsified and now carry a dated correction:
"Feature-KD has never helped" (B0V3-KD-FEAT is the best all-in-one model) and "Not yet
trained". **Live consequence: both DFMG configs are GT-only on that superseded rationale,
so DFMG has never been combined with the best model.**

## G. Revised priority order

1. Finish `b0v3_s0_clean` -> first uninterrupted seed-variance number (needed to interpret
   every delta so far). *In flight.*
2. **Confirm v1 fresh-vs-fresh** before trusting +0.230/+0.381. *In flight on qbits as
   `b0v3_dfmg_s1` + `b0v3_ctrl_s1`, a matched same-seed pair -- this closes the gap the
   review flagged, where the original confirmation slot had been diverted to the
   constrained-bank variant.*
3. Resolve the DFC arm (`dfc_last` now confirmed logging, so the term is live).
4. **DFMG + KD-FEAT** -- untested, and the second lever on the ~2 dB of the derain gap that
   is task competition.
5. **Export + real INT8 latency/accuracy** -- still the single largest unmet requirement;
   no trained student has ever been measured on device.
6. Norm-swap-on-derain (*in flight*), then stop repeating capacity claims.

## H. The biggest threat, restated

Every DFMG delta reported so far is **n=1**, in a project that proved tonight, on this exact
architecture, that identically-configured 90k runs differ by **0.51-0.84 dB -- larger than
every DFMG delta**. The qbits pair now running is the direct remedy. Independently, the
committee's harder question stands: **no real on-device latency or INT8 accuracy exists for
any trained student**, which gates thesis completeness regardless of whether DFMG wins.


---

## ARM COMPLETE — B0V3 seed0 (fresh, uninterrupted), 90k, 2026-09-04

The first uninterrupted 90k control. Re-scored through the identical harness.
**It overturns the DFMG derain headline.**

### 90k clean re-scores, identical harness

| arm | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| B0V3 seed0 (fresh, uninterrupted) | 30.586 | 35.328 | 28.304 | 31.406 |
| B0V3 seed2 (OOM-killed at 39k, resumed) | 30.591 | 35.038 | 28.327 | 31.318 |
| B0V3-DFMG v1 (OOM-killed at 33k, resumed) | 30.589 | 35.268 | 28.707 | 31.522 |

### 1. Real seed variance is much SMALLER than feared — and seed1 is the outlier

seed0 vs seed2 (same config, different seed):

| task | diff | vs floor |
|---|---:|---|
| denoise | −0.005 | inside |
| **derain** | **+0.290** | above (floor 0.108) |
| dehaze | **−0.023** | inside (floor 0.203) |
| mean | +0.088 | — |

Earlier I reported "0.51 derain / 0.84 dehaze" same-config spread from **seed1 vs seed2**.
Against seed0 the dehaze spread is only **0.023**. So **seed1 (dehaze 29.167) is the
outlier**, sitting +0.86 above BOTH seed0 (28.304) and seed2 (28.327).

seed1 was trained 2026-08-30; seed0/seed2 on 2026-09-03. Their saved configs differ only in
eval roots (read-only), so the likely cause is **code drift between those dates**, not seed.
**Consequence: seed1 should not be used as a comparator for current arms**, and the
"0.84 dB dehaze run-to-run swing" figure is withdrawn — the honest same-config dehaze
spread is ~0.02 dB, and derain ~0.29 dB.

### 2. DFMG's derain advantage does NOT survive a fresh control

| task | DFMG − seed2 (interrupted ctrl) | DFMG − seed0 (FRESH ctrl) | floor |
|---|---:|---:|---:|
| denoise | −0.001 | +0.004 | 0.066 |
| **derain** | **+0.230** | **−0.060** | 0.108 |
| **dehaze** | **+0.381** | **+0.404** | 0.203 |
| mean | +0.203 | +0.116 | — |

**Derain: the +0.230 was control-dependent and is retracted.** Against the fresh,
uninterrupted control DFMG's derain is **−0.060 — inside the floor, i.e. no effect.** The
apparent gain came from comparing against a control that had itself been degraded by an
interruption (seed2's derain is 0.290 below seed0's).

**Dehaze: +0.404 SURVIVES.** It reproduces across two independent controls (+0.381 and
+0.404), and is ~2x the dehaze floor. This is the block's real effect.

### 3. Revised conclusion for DFMG v1

**DFMG improves dehaze (~+0.39 dB, consistent across two controls) and does nothing for
derain or denoise.** The earlier framing — an oriented, rain-targeted frequency block whose
headline was derain — is not supported by the data. The block's benefit is on the smooth,
global, low-frequency task, which is exactly where AdaIR's own ablation says frequency
mining pays most, and exactly what the PI repeatedly argued when questioning the
derain-centred framing.

**Caveat retained:** both DFMG v1 and seed2 were interrupted and resumed; seed0 was not. So
the DFMG-vs-seed0 comparison carries an interruption confound in the opposite direction —
it may *understate* DFMG. A fresh, uninterrupted DFMG run remains the clean test, and it is
now the single most valuable remaining experiment for Paper 1.


---

## ARM COMPLETE — B0V3-KD-FEAT-LN (LayerNorm control), 90k, 2026-09-04

**The full-resolution norm swap is now settled at 3 tasks**, and a pre-registered
prediction was confirmed.

### Single variable, both w16+KD, both seed 0, both 90k clean re-score

| arm | denoise | derain | dehaze | mean | gap to teacher |
|---|---:|---:|---:|---:|---:|
| B0V3-KD-FEAT (`affine_clamp`) | 30.794 | 35.159 | **29.744** | **31.899** | **−1.423** |
| B0V3-KD-FEAT-LN (`layernorm2d`) | 30.756 | 35.179 | 29.278 | 31.738 | −1.584 |
| **delta (LayerNorm − affine)** | −0.037 | +0.020 | **−0.466** | −0.161 | |

| task | delta | floor | verdict |
|---|---:|---:|---|
| denoise | −0.037 | 0.066 | inside floor |
| derain | +0.020 | 0.108 | inside floor |
| **dehaze** | **−0.466** | 0.203 | **OUTSIDE floor — 2.3x, real** |

### The prediction, and why it held

On 2026-09-03 the framework Minura supplied stated: *"InstanceNorm/BatchNorm remove exactly
the per-image contrast statistics that encode haze density."* Our `affine_clamp` performs
**no normalisation at all** (learned affine + clamp), so it preserves those statistics;
`LayerNorm2d` normalises across channels per pixel and destroys them. **The prediction
recorded before this run finished was that reverting full-res to LayerNorm should hurt
DEHAZE specifically.**

It did, and only dehaze: **−0.466 dB**, 2.3x its floor, while denoise and derain both sit
inside their floors. This is one of the few places in the project where a mechanism was
stated in advance and the measurement matched.

Independently visible in `reports/figures/visual_comparison.png`: on the SOTS sample the
LayerNorm arm scores 29.29 dB against affine's 31.78 and is **visibly hazier**, with washed
out colour — the same failure the number reports.

### Consequences

1. **The norm swap is vindicated, and for a reason, not by luck.** It was originally adopted
   for INT8 latency (1.59x) on the assumption quality was neutral (measured −0.005 dB on
   denoise only). It is in fact **quality-positive on dehaze by +0.466 dB**, and the earlier
   caveat that "derain was never tested" is now closed: derain is unaffected (+0.020,
   inside floor).
2. **The side task logged on 2026-09-03 is CLOSED.** `affine_clamp` at full resolution is
   the right choice on all three tasks. Do not revisit; and do NOT attempt
   affine-everywhere, which F6 recorded diverging in four separate variants.
3. **This is now the only clean-eval converged w16+KD model**, i.e. the valid baseline for
   the S11-W24-KD width comparison at 90k -- which is why this arm was allowed to finish
   its last 12k rather than being stopped.

**Caveat:** n=1 per side. The dehaze difference is 2.3x its floor and is corroborated
visually and mechanistically, but a second seed would make it airtight.


---

# RESEARCH PLAN UPDATE — 2026-09-04 (evening)

Three-agent review (FSD readiness on the repaired teacher · literature on failed
frequency mining · plan audit vs. current results) plus two new measurements run
tonight. **This supersedes the framing of both papers.**

## 1. The finding that reframes the project

Frequency machinery in restoration is **task-localised, and we aimed it at the wrong
task.** Three sources, arrived at separately, say the same thing:

| source | where the frequency path measurably matters |
|---|---|
| AdaIR's own FMiM ablation (+1.58 dB), from the paper | measured on **dehaze** |
| Repaired-mask on/off ablation (teacher side, Himeth §10) | **dehaze +0.244** (p=3.3e-03, 64.7% win); derain +0.037; denoise null |
| Our DFMG block, train-time A/B vs fresh control | **dehaze +0.404** (2 controls); derain −0.060 (null); denoise flat |

We spent the DFMG effort trying to beat AdaIR on **derain** with an oriented local
frequency block, on the argument that AdaIR's isotropic mask could not reach oriented
rain streaks. That premise is now falsified from three directions at once. The DFMG
result was never a failure — it landed exactly where the literature and the teacher's
own ablation say frequency methods land.

**Caveat on "independent".** Our track and the teacher-side track never exchanged
results, so the agreement is not contaminated. But both evaluate haze on SOTS with the
same protocol, so this is *corroboration on shared data*, not replication on independent
data. Do not oversell it as independent replication.

## 2. New measurement: the block's benefit and its reliance are on DIFFERENT tasks

Two inference-time ablations on the converged `B0V3-DFMG` (90k, seed 0). Weights are
identical in every condition; only the mechanism changes.

**(a) Deleting the block outright — DISCARDED as degenerate.** Bypassing the residual
costs 4.08–6.73 dB on *every* task at a 100% win rate. That is what removing any trained
residual block from mid-network does; it isolates nothing. Recorded so nobody re-runs it
and mistakes it for evidence (`reports/dfmg_reliance.json`).

**(b) Freezing the mined gains to a constant — the sharp test.** The bank, merge,
residual and all capacity stay; only the *input-dependence* of the gate is removed.
`reports/dfmg_adaptivity.json`:

| set | adaptive | global static gate | cost | per-task static gate | cost |
|---|---:|---:|---:|---:|---:|
| denoise σ15 | 33.4518 | 30.9290 | +2.523 | 33.4349 | **+0.017** |
| denoise σ25 | 30.8002 | 27.4548 | +3.345 | 30.7894 | **+0.011** |
| denoise σ50 | 27.5164 | 22.4221 | +5.094 | 27.5067 | **+0.010** |
| **derain** | 35.2679 | 30.6234 | +4.644 | 33.7283 | **+1.540** |
| dehaze | 28.7074 | 28.6706 | **+0.037** | 28.3232 | +0.384 |

Read the last column — it is the cost of adapting *within* a degradation, with
degradation identity held fixed:

1. **Denoise: the block is a pure noise-level router.** Knowing σ is worth 2.5–5.1 dB;
   per-image adaptivity beyond that is worth 0.010–0.017 dB, i.e. nothing.
2. **Derain: adaptivity is worth +1.540 dB** — by an order of magnitude the block's
   largest internal effect. Mechanistically sensible: rain streak orientation and density
   vary image to image, which is exactly what a per-image oriented gate can exploit.
3. **Dehaze: adaptivity is nearly worthless** — one global constant gate, shared across
   all three degradations, recovers all but **0.037 dB**. Also mechanistically sensible:
   haze is a smooth global veil, so one fixed spectral reshaping suffices.

**The contradiction, stated plainly.** The train-time A/B says DFMG *helps* dehaze
(+0.404) and does nothing for derain (−0.060). The runtime ablation says the network
*relies* on the adaptive mechanism for derain (+1.540) and barely at all for dehaze
(+0.037). Benefit and reliance are on opposite tasks.

The consistent reading: on derain the mechanism is real and heavily used, but **not
additive** — a plain network without the block reaches the same derain PSNR by other
means, so the block substitutes for capability the baseline already had rather than
adding new capability. On dehaze the block's contribution is a fixed spectral
reshaping that the baseline lacks, which is why it shows up in the A/B despite needing
no adaptivity at all.

**Limits.** One checkpoint, one seed. This measures what *this trained network* does; a
network trained from scratch with a static gate could learn to compensate, so +1.540 is
not "a static design would cost 1.54 dB". One unexplained inversion: on dehaze the
per-task static gate (28.323) is *worse* than the global one (28.671), which should not
happen if the per-task mean were representative — likely a bimodal gate distribution over
SOTS haze densities. Flagged, not explained.

## 3. What each paper becomes

**Headline contribution is no longer architectural novelty.** The largest, cleanest
effect in the project is capacity + multi-representation KD: `S11-W24-KD` reaches
dehaze 30.462 against the teacher's 30.072 — the first student to beat the teacher on
any task — with mean gap −0.782 and still closing. That is the thesis result.

- **DFMG survives as a secondary, dehaze-scoped contribution** (+0.404 dB, FFT-free, 6
  op types, +0.30% params), plus the adaptivity decomposition in §2, which is a genuine
  mechanistic finding: *frequency mining in restoration is a degradation router for
  noise, a per-image oriented gate for rain, and a static spectral reshaping for haze.*
  It is not a derain novelty, and it is not a second paper.
- **Paper 2 as scoped (ρ-alignment frequency distillation) is RETIRED.** Its premise was
  a teacher whose accuracy depends on frequency decisions. The repaired teacher's
  accuracy moves ~0.06 dB when its mask is forced empty, so the decisions being
  distilled carry almost no signal.
- **Paper 1's "softmax-free LKA refine stage" is struck.** No such module exists in
  `src/`; P1.2 was never executable. It must stop appearing in the contribution list.

## 4. What FSD can still claim, with the repaired teacher

Available: `AdaIR/runs/finetune/C_full_soft/final.pt`, loaded via
`apply_freq_fix(net, mode="soft")` — a teacher whose FFT/IFFT genuinely execute.

**Defensible:** *operator removal.* "The teacher contains executing FFT and complex ops
no mobile NPU supports; our student reproduces its output using six NPU-native op types."
This is now properly supported — before the repair it was not, because the released
teacher's FFT path collapses to `torch.abs()` and there were no frequency ops to remove.

**Not defensible:** *behavioural imitation.* "The student learned to imitate frequency
reasoning" cannot be claimed from a teacher whose accuracy is frequency-independent. The
distillation literature independently warns against exactly this inference — students
match outputs while relying on different mechanisms
(Wu et al., *What Mechanisms Does Knowledge Distillation Distill?*).

**Teacher-swap confound.** `C_full_soft` is +1.07 dB mean over the released `adair3d`
(+5.57 dehaze) but **−0.28 dB on derain**. Every existing KD arm used `adair3d`. Adopting
the repaired teacher makes all prior student-vs-teacher deltas non-comparable and would
need its own control. Do not swap teachers to chase the dehaze number.

## 5. Ranked next actions

1. **Finish `S11-W24-KD` to 90k, then export it (FP32 + INT8) to the NPU.** No trained
   student has *ever* been exported or measured on device — the single largest unmet
   requirement, and the committee has already flagged it. Do not gate it behind the
   GT-only control or a second seed. (~0 extra GPU.)
2. **Finish `S11-W24` GT-only to 90k** — the only thing that separates "width" from
   "width + KD" in the headline claim. In flight.
3. **Finish `b0v3_dfmg_fresh`** (qbits, 51k/90k) — locks dehaze +0.404 as the surviving
   DFMG claim against a fresh control.
4. **Repeat §2(b) on a second DFMG seed** once (3) lands — the +1.540 derain adaptivity
   number is n=1 and is now load-bearing for the mechanistic story. Cheap: one eval pass.
5. **Formally close Paper 2**; keep the repaired-teacher result as a deployability
   footnote supporting the operator-removal claim.
6. Never measured, still unmeasured: DCP ablation (`use_dcp_prior: false`), ~1 GPU-day.

## 6. Risk register

1. **No on-device latency or INT8 accuracy exists for any trained student.** The whole
   thesis is a deployability argument resting on an unmeasured claim. *Mitigate:* action 1,
   immediately on completion.
2. **n=1 nearly everywhere, and control-dependent sign flips have already happened twice**
   (DFMG derain, capacity ranking). The width+KD headline could move when the GT-only
   control lands. *Mitigate:* do not finalise "−0.782, largest effect" language until it does.
3. **The mechanistic story in §2 rests on one checkpoint.** *Mitigate:* action 4.


---

## ARM COMPLETE — S11-W24-KD, 90k, 2026-09-04

**The strongest student in the project, and the first to beat the teacher on any task.**

Width 24 (16.63M) + response & feature KD, 3-task, seed 0. Clean re-score via
`scripts/rescore_arm.py` (last.pth, raw weights, bsd68 / rain100L / sots_clean).

### Final clean numbers vs the teacher

| | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| AdaIR teacher `adair3d` | 31.2534 | 38.6412 | 30.0719 | 33.3222 |
| **S11-W24-KD @90k** | 30.959 | 36.222 | **30.372** | 32.518 |
| gap to teacher | −0.294 | −2.419 | **+0.300** | **−0.804** |

**Dehaze exceeds the teacher by +0.300 dB** — the first time any student has passed
AdaIR on any task. It is not a mid-run artefact: it held from 75k (30.462) through 90k
on the clean sets. Mean gap −0.804 is the smallest ever recorded here (previous best
B0V3-KD-FEAT at −1.423).

### The width effect, at matched KD (both 90k, both seed 0, both clean)

| arm | width | params | denoise | derain | dehaze | mean |
|---|---|---:|---:|---:|---:|---:|
| B0V3-KD-FEAT | 16 | 7.45M | 30.794 | 35.159 | 29.744 | 31.899 |
| **S11-W24-KD** | 24 | 16.63M | 30.959 | 36.222 | 30.372 | 32.518 |
| **delta** | | +9.2M | **+0.165** | **+1.063** | **+0.628** | **+0.619** |

| task | delta | floor (51k–69k) | multiple | verdict |
|---|---:|---:|---:|---|
| denoise | +0.165 | 0.066 | 2.5× | **outside floor** |
| derain | +1.063 | 0.108 | 9.8× | **outside floor** |
| dehaze | +0.628 | 0.203 | 3.1× | **outside floor** |

All three tasks clear their reproducibility floors — the only result in the project
where that is true of every task simultaneously.

### What this does and does not establish

**Does:** capacity pays, *when combined with KD*. This is the direct counterpart to the
retracted "capacity turns over" claim: without KD, all w16..w32 GT-only differences sat
6–25× inside noise. With KD, width 24 buys +0.619 dB mean over width 16.

**Does not:** separate width from width×KD. `S11-W24` (identical geometry, `distill:
None`) is at 45k/90k and is the arm that settles it. Until it lands, the honest statement
is "width 24 + KD beats width 16 + KD", not "width causes this".

**Caveat:** n=1 per side. A seed-1 redeploy watcher is armed on devon.

### Follow-on

On-device benchmark submitted the same night (`scripts/npu_bench_s11.py`): INT8 on a
Samsung Galaxy S24 NPU, 100 crops per degradation at 256×256, with an FP32 reference
computed on the identical crops. Matched FP32 reference at 256×256:
denoise 30.8291 · derain 35.7286 · dehaze 30.4292. Results land in
`reports/npu_bench_s11.json`.

---

## ON-DEVICE BENCHMARK — S11-W24-KD on a Samsung Galaxy S24 NPU, 2026-09-04

**The first on-device measurement of any trained student in this project.** It closes the
single largest hole in the deployability argument, which until tonight rested entirely on
static op-coverage tables rather than a running model.

Qualcomm AI Hub: ONNX (opset 17) -> INT8 quantize (weights + activations) -> QNN context
binary -> real Galaxy S24 hardware. 100 crops per degradation at 256x256, scored against
an FP32 reference computed on the *identical* crops. INT8 calibration used training-split
images (denoise, derain) and eval images outside the scored 100 (dehaze) -- disjoint from
every scored crop, so the INT8 number is not flattered by calibrating on what it is graded on.

| task | n | FP32 (GPU) | INT8 (S24 NPU) | quantisation cost |
|---|---:|---:|---:|---:|
| denoise | 100 | 30.8291 | 30.2028 | −0.626 |
| derain | 100 | 35.7286 | 34.9927 | −0.736 |
| dehaze | 100 | 30.4292 | 30.0685 | −0.361 |

**Latency: 4.835 ms at 256x256 INT8 = 206.8 FPS.**

### Reading these numbers honestly

1. **It runs, and it is fast.** 4.8 ms per 256x256 tile on a phone NPU is comfortably
   real-time. The deployability claim is now measured, not argued.
2. **INT8 costs 0.36–0.74 dB, and that is not free.** Dehaze degrades least (−0.361),
   derain most (−0.736). This cost has never been counted in any previous comparison in
   this project; every PSNR quoted elsewhere is FP32 GPU.
3. **The crop reference is not the full-image number.** Full-image clean scores are
   30.959 / 36.222 / 30.372; the 256x256 crop references are 30.829 / 35.729 / 30.429.
   Crops are a different sample, which is exactly why the matched FP32 reference was
   computed rather than reusing the full-image values.
4. **256x256 is one tile, not a photograph.** A 1080p frame is ~32 such tiles; latency
   scales roughly with tile count, plus seam handling. Do not quote 4.8 ms as
   "1080p in 4.8 ms".

### Why the teacher cannot appear in this table

AdaIR does not export at all, re-confirmed tonight with two independent blockers:
`SymbolicValueError` on a value-dependent slice in `FreModule` (the mask bound is a
learned sigmoid threshold, so the slice extent is a *value*, not a shape), and — once
that is patched out to isolate it — `aten::fft_fft2: not supported`, complex FFT having
no ONNX representation at any opset. AirNet likewise fails, on `mmcv.ops.
modulated_deform_conv2d`, a CUDA-only compiled op with no ONNX symbolic. See
`reports/npu_compare_papers.json`.

**This is the contribution a PSNR table cannot state:** of the published all-in-one
architectures, several are accurate but *cannot reach the hardware at all*, for reasons
no accuracy benchmark can reveal.

---

## ARMS COMPLETE — B0V3-DFMG (fresh) and B0V3-DFMG-DFC, both 90k, 2026-09-05

**The DFMG dehaze magnitude does not replicate. The sign does.** Both arms finished on
qbits and were clean re-scored (`scripts/rescore_arm.py`, last.pth, raw weights,
bsd68 / rain100L / sots_clean).

### Three DFMG-family replicates against the SAME fresh control

Control `B0V3 seed0 (fresh)` @90k: denoise 30.5859 · derain 35.3277 · dehaze 28.3038.

| arm | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| control (B0V3 seed0) | 30.5859 | 35.3277 | 28.3038 | 31.4058 |
| B0V3-DFMG v1 | 30.5895 | 35.2679 | 28.7074 | 31.5216 |
| **B0V3-DFMG fresh** | 30.5916 | 35.3826 | 28.4882 | 31.4875 |
| B0V3-DFMG-DFC (loss inert) | 30.5697 | 35.2434 | 28.7137 | 31.5089 |

Deltas vs control, against the 51k–69k floors (denoise 0.066, derain 0.108, dehaze 0.203):

| replicate | denoise | derain | dehaze | dehaze vs floor |
|---|---:|---:|---:|---|
| v1 | +0.004 | −0.060 | **+0.404** | 1.99x — outside |
| fresh | +0.006 | +0.055 | **+0.184** | 0.91x — **INSIDE** |
| DFC | −0.016 | −0.084 | **+0.410** | 2.02x — outside |
| **mean** | −0.002 | −0.030 | **+0.333** | 1.64x |

### What this changes

1. **The "+0.404 dB, ~2x floor, reproduced across two controls" statement is too strong
   and is corrected.** A second independent DFMG run against the same control returns
   **+0.184**, inside the floor. The per-run magnitude ranges 0.18–0.41 — a spread of
   0.23, itself floor-sized. No single run should be quoted as the effect.
2. **What survives, and is now better supported than before:** the dehaze effect is
   **positive in all three replicates**, mean **+0.333** (1.64x floor). Sign consistency
   at n=3 is real evidence; the exact magnitude is not established. The honest claim is
   "a small positive dehaze effect, mean +0.33 dB over three runs", not "+0.404".
3. **Derain is now a clean null at n=3**: −0.060, +0.055, −0.084 — straddles zero, mean
   −0.030, every draw inside the 0.108 floor. The earlier retraction of the derain claim
   is confirmed rather than merely suspected.
4. **Denoise is a clean null at n=3**: +0.004, +0.006, −0.016, mean −0.002.
5. **B0V3-DFMG-DFC is not an independent test of the DFC loss.** That loss never reached
   the trainer (`build_config()` drops unknown top-level keys), so this arm is a third
   plain-DFMG replicate and is counted as one above. Its value here is exactly that: an
   extra replicate, obtained by accident.

**Caveat on the counting.** These three runs differ in seed/launch history, not in a
controlled way, and one (DFC) was resumed across hosts. They are replicates in the loose
sense of "same architecture, same control, independent optimisation trajectories" — not a
designed multi-seed study.

---

## ARM COMPLETE — S11-W24 (GT-only, width 24), 90k, 2026-09-05

**The 2x2 is closed, and it corrects an earlier claim.** Clean re-score:
denoise 30.738 / derain 35.928 / dehaze 29.047 / mean 31.904.

### The full factorial, all at 90k, all clean, all seed 0

| mean PSNR | GT-only | +KD | KD effect |
|---|---:|---:|---:|
| **width 16** (7.45M) | 31.406 | 31.899 | +0.493 |
| **width 24** (16.63M) | 31.904 | 32.518 | +0.614 |
| **width effect** | **+0.498** | **+0.619** | |

Per task, against the 51k-69k floors (denoise 0.066, derain 0.108, dehaze 0.203):

| effect | denoise | derain | dehaze | verdict |
|---|---:|---:|---:|---|
| width, GT-only (w24 - w16) | +0.152 (2.3x) | +0.600 (5.6x) | +0.743 (3.7x) | **all outside floor** |
| width, with KD | +0.165 (2.5x) | +1.063 (9.8x) | +0.628 (3.1x) | **all outside floor** |
| KD, at w16 | +0.208 | -0.169 | +1.440 | dehaze dominates |
| KD, at w24 | +0.221 (3.3x) | +0.294 (2.7x) | +1.325 (6.5x) | **all outside floor** |

### What this changes

1. **"Capacity buys nothing measurable without KD" is WITHDRAWN.** At GT-only, width 24
   beats width 16 by +0.498 dB mean, with all three tasks outside their floors
   (2.3x / 5.6x / 3.7x). That is not a null.

   **Why the earlier claim was wrong:** it compared the w24 GT-only arm against
   `B0V3 seed1` -- the run later identified as a dehaze outlier (29.167, sitting +0.86
   above both seed0 and seed2) and formally withdrawn as a comparator. Against the correct
   fresh control (seed0, dehaze 28.304) the width effect is large and clears its floor.
   **A withdrawn outlier was still being used as a baseline after its withdrawal.**

2. **Width and KD are close to ADDITIVE, not interacting.** Width buys +0.498 without KD
   and +0.619 with it; KD buys +0.493 at w16 and +0.614 at w24. The interaction term is
   about +0.12 dB mean -- positive, but small next to either main effect.

3. **The headline is now attributable.** S11-W24-KD's -0.804 mean gap decomposes into a
   real width contribution and a real distillation contribution, both individually outside
   their floors. The previous caveat -- "width 24 + KD beats width 16 + KD, but width is
   not separated from width x KD" -- is now resolved.

4. **KD remains overwhelmingly a dehaze mechanism**: +1.440 dB at w16 and +1.325 at w24,
   against derain effects near or inside the floor at both widths. Consistent with the
   capacity-gap ordering already recorded.

**Caveat:** n=1 per cell. The S11-W24-KD seed-1 replicate is at 54k/90k and will give a
second draw for one of the four cells.

---

## ARMS COMPLETE — S11-W24-KD seed 1, and S12-SBG, both 90k, 2026-09-05

Two results, both negative for claims this project was carrying.

### 1. The headline does not reproduce across seeds

| S11-W24-KD | denoise | derain | dehaze | mean | gap to teacher |
|---|---:|---:|---:|---:|---:|
| seed 0 | 30.959 | 36.222 | **30.372** | 32.518 | -0.804 |
| seed 1 | 30.940 | 36.058 | **29.811** | 32.270 | -1.052 |
| **mean of 2 seeds** | 30.950 | 36.140 | **30.092** | 32.394 | **-0.928** |
| seed-to-seed spread | 0.019 | 0.164 | **0.561** | 0.248 | |

Teacher dehaze is 30.0719. Seed 0 sits +0.300 ABOVE it; seed 1 sits -0.261 BELOW it.
Averaged, +0.020 -- a tie.

**RETRACTED: "the first student to beat the teacher on any task".** The supportable
statement is that the w24+KD student **matches** the teacher on dehazing (+0.020 dB over
two seeds), while remaining -0.928 dB behind on the mean.

### 2. The dehaze reproducibility floor at 90k is far wider than we have been using

The two seeds differ by **0.561 dB on dehaze** at 90k, on an identical configuration. The
floor applied throughout this project for the 51k-69k window is **0.203**. This single
same-config pair is **2.8x** that.

**Consequences, and they are not small.** Several claims were judged outside the floor
using 0.203 and are now marginal at best:

| claim | delta | vs old floor 0.203 | vs 0.561 |
|---|---:|---:|---:|
| width at matched KD, dehaze | +0.628 | 3.1x outside | 1.1x -- marginal |
| width GT-only, dehaze | +0.743 | 3.7x outside | 1.3x -- marginal |
| norm swap (LayerNorm cost), dehaze | -0.466 | 2.3x outside | 0.8x -- **INSIDE** |
| DFMG dehaze, mean of 3 replicates | +0.333 | 1.6x | 0.6x -- **INSIDE** |

Caveat in the other direction: a single |d| draw has CV 0.756, so 0.561 is itself a wide
estimate. It is nonetheless the only same-config 90k dehaze pair we have, and it is much
larger than the mid-training floor. **Every dehaze claim in this project needs re-reading
against a late-training floor, not the 51k-69k one.** The honest position is that dehaze
differences below roughly 0.5 dB at 90k are not currently separable from seed noise.

### 3. S12-SBG shows no improvement over its matched-size control

| arm (7.45M each) | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| B0V3-KD-FEAT (w16+KD from AdaIR) | 30.794 | 35.159 | 29.744 | 31.899 |
| **S12-SBG** (SBG + self-distilled from w24) | 30.813 | 35.268 | 29.830 | 31.970 |
| delta | +0.019 | +0.109 | +0.086 | **+0.071** |
| floor (51k-69k) | 0.066 | 0.108 | 0.203 | |
| verdict | inside | 1.01x -- at the floor | inside | **no effect** |

Nothing here clears its floor with any margin, and against the wider late-training dehaze
floor from section 2 the dehaze delta is not even close. **The separable band gate plus
self-distillation from our own deployable teacher produces no measurable improvement over
the previous w16+KD model.**

Two things this does NOT establish, and must not be read as:
- It does not isolate SBG. The arm changed the block AND the teacher simultaneously; the
  SBG-off control against the same student-teacher was never run.
- It does not show self-distillation fails. A 7.45M student distilled from our own 16.63M
  model reached parity with one distilled from a 28.78M AdaIR -- while the teacher it used
  is itself deployable and AdaIR is not. Parity from a deployable teacher is a
  substantially cheaper pipeline for the same result, which is worth stating even though
  it is not a PSNR win.

### Status after these two arms

Both GPUs are idle. Nothing is training.

---

## ARM STOPPED — S14-DWF at 15,000/90,000, 2026-09-05

Stopped early on evidence, not on schedule. Per-task decoder FiLM was making
deraining monotonically worse.

### What it showed (S14-DWF minus S13-DW, iteration-matched, identical except the block)

| iter | denoise | derain | dehaze |
|---|---:|---:|---:|
| 3,000 | +0.875 | -0.337 | -0.425 |
| 6,000 | +0.145 | -0.438 | -0.498 |
| 9,000 | +0.156 | -0.598 | -0.488 |
| 12,000 | +0.019 | -0.612 | -0.630 |
| 15,000 | -0.031 | **-0.763** | -0.561 |

Derain degrades **monotonically across all five checkpoints**, reaching ~4x its floor.
Denoise converges to nothing. Dehaze is consistently negative but within the range that
task's delta wanders anyway.

### Why this was treated as a signal when the S13 dehaze wobble was not

The distinction is shape, not size. S13's dehaze delta oscillates (-0.055 to -0.936,
range 1.24, no direction) over a span wider than the measured same-config seed spread of
0.561 -- that is noise. S14's derain delta moves in one direction at every step and grows.
A monotone trend across five consecutive checkpoints is the signature of an effect.

### What this establishes, and what it does not

**Establishes:** per-task decoder FiLM, as built and supervised here, does not help and
appears to actively hurt deraining -- the task it was added to fix. The literature basis
(DaAIR +0.55 dB from per-degradation experts; PromptIR +0.30 from a dynamic prompt) did
not transfer to this architecture.

**Does NOT establish**, and must not be written up as if it did:
- It is five checkpoints of ONE run pair, which is exactly the pattern this project's
  K11 episode flagged as mistakable for signal. A second seed was never run.
- The arm changed two things together: the FiLM block AND its auxiliary classification
  loss. Their contributions are not separated.
- It was stopped at 17% of the schedule. An effect that reverses late cannot be excluded,
  though a monotone degradation over the first sixth of training makes that unlikely.

### Artifacts kept

`runs/s14_dwf/` at 15k (with aux loss) and `runs/s14_dwf_noaux_abandoned/` at 6k (without).
Together they are an unplanned but usable ablation of the auxiliary supervision itself,
should that question ever matter.

### Consequence

S13-DW continues alone on devon. The surviving intervention from this pair is the
**recipe** change -- derain sampling weight -- not the architecture. That is the second
time in this project that a recipe change outperformed the architectural block it was
paired with.

---

## THE OVERLAP IS BENCHMARK-WIDE — seven methods, 2022 to 2026, 2026-09-06

The single most important measurement in the project. Every released all-in-one checkpoint
we could obtain was scored through OUR harness on the identical 500-image SOTS-outdoor
split, then partitioned by scene id into the 76 images whose scene appears in RESIDE-OTS
training and the 424 that do not.

| method | published | FULL (500) | DISJOINT (424) | OVERLAP (76) | inflation | memorisation |
|---|---:|---:|---:|---:|---:|---:|
| AdaIR | 31.06 | 31.0626 | 30.0719 | 36.5901 | +0.9907 | **+6.5182** |
| PromptIR | 30.58 | 30.5953 | 29.8478 | 34.7656 | +0.7475 | +4.9178 |
| MoCE-IR (CVPR'25) | 31.34 | 31.6366 | 31.0009 | 35.1832 | +0.6357 | +4.1823 |
| MoCE-IR-S | 30.94 | 31.0425 | 30.2537 | 35.4433 | +0.7888 | +5.1896 |
| AirNet (CVPR'22) | 27.94 | 27.8249 | 27.1856 | 31.3919 | +0.6394 | +4.2063 |
| HOGformer (AAAI'26) | 31.91 | 31.9075 | 31.0444 | 36.7231 | +0.8632 | +5.6788 |
| DFPIR (CVPR'25) | 31.87 | 31.6477 | 30.7888 | 36.4394 | +0.8589 | +5.6505 |

**Every method without exception** scores +4.18 to +6.52 dB higher on the overlapping
scenes, and published SOTS figures are inflated by +0.64 to +0.99 dB relative to what the
same weights achieve on scenes the model has not memorised. A four-year-old CNN and an
AAAI 2026 transformer show the same effect: this is a property of the benchmark, not of
any architecture.

### The detail that matters most: ranking is not preserved

Sorting by DISJOINT rather than FULL **swaps two pairs**:
- DFPIR vs MoCE-IR: 31.65 > 31.64 becomes 30.79 < 31.00
- AdaIR vs MoCE-IR-S: 31.06 > 31.04 becomes 30.07 < 30.25

Both swaps are small -- and both are larger than the margins these papers claim SOTA on.
**The contamination is big enough to change who leads the benchmark.**

### Why this is not a noise result

OVERLAP and DISJOINT are a within-run partition of the SAME 500 per-image scores, not
separate runs. The decomposition therefore carries no run-to-run noise term at all -- the
seed-variance problem that undermines every training comparison in this project does not
apply here.

### Harness validation

AdaIR 31.0626 vs 31.06, PromptIR 30.5953 vs 30.58, HOGformer 31.9075 vs 31.91 -- all
within 0.02 dB of published. MoCE-IR (+0.30), MoCE-IR-S (+0.10) and DFPIR (-0.22) differ
because their own test scripts pad to a multiple of 8 and unpad, where ours centre-crops to
a multiple of 16 following AdaIR's convention. A protocol difference on a different pixel
set, not a failed load, and it does not touch the overlap decomposition. **An earlier
concern that MoCE-IR was +1.16 dB unexplained is resolved: its published figure is 31.34,
not the 30.48 first recorded.**

### AirNet's deformable-conv shim, and why it is trustworthy

No mmcv wheel imports against this box's torch 2.5.1+cu124, so
`mmcv.ops.modulated_deform_conv2d` was served by `torchvision.ops.deform_conv2d` -- the
same DCNv2 operator and layout -- through a `sys.modules` stub, with AirNet's own source
untouched. Verification: the same checkpoint scores BSD68 33.9205 / 31.2604 / 28.0096 and
Rain100L 34.8995 against AirNet's published 33.92 / 31.26 / 28.00 and 34.90 -- agreement
within 0.01 dB on all four numbers, so the offset/mask layout is provably correct.

### Consequence for the paper

Finding D is no longer "AdaIR has a problem". It is **"every published number on this
benchmark is inflated, the inflation is larger than the margins papers compete on, and it
changes the ranking"**. That is a field-wide, current, deterministic contribution, and it
validates the pivot recorded in cvpr2027/DECISIONS.md section A1.

Files: `reports/sots_overlap_audit.json` (all rows, per-image PSNR, and a `_meta` block
recording the overlap definition, harness config, protocol caveats and shim verification),
`scripts/sots_overlap_audit.py`, `scripts/airnet_shim_check.py`.

---

## The contamination is DEHAZE-ONLY — all three tasks checked, 2026-09-06

The obvious question after the seven-method audit: is this dehaze-specific, or does the
whole 3-task benchmark leak? Checked all three the same way -- by CONTENT (64x64 grayscale
mean-subtracted normalised cross-correlation, threshold 0.95), not by filename, because
"the dataset convention says they are disjoint" is exactly the assumption that failed for
RESIDE.

| task | test images | overlapping | percent | nearest non-match |
|---|---:|---:|---:|---:|
| denoise, BSD68 vs Train/Denoise | 68 | **0** | 0.0% | 0.9138 |
| derain, Rain100L vs Train/Derain | 100 | **0** | 0.0% | 0.8365 |
| **dehaze, SOTS-outdoor vs OTS** | 492 | **76** | **15.4%** | all matches at 1.0000 |

**The negatives are clean, not marginal.** The closest non-matching pair scores 0.9138
(denoise) and 0.8365 (derain) against a 0.95 threshold -- a clear gap, with no borderline
cases that a different threshold would flip. This is a real negative result, not an
artefact of where the line was drawn.

**The dehaze matches are exact duplicates.** `0025.png <- 0025.jpg` at NCC 1.0000, same
scene id, different file format, and 75 more like it. RESIDE does not merely use similar
scenes across its splits -- it reuses **the identical clear images** in the OTS training
set and the SOTS-outdoor test set.

### Why this matters for the paper

1. The claim becomes **targeted and bounded**: two of the three standard benchmarks are
   clean; one is 15.4% contaminated; that one inflates every published method by +0.64 to
   +0.99 dB, enough to reorder the leaderboard.
2. It pre-empts the obvious reviewer question -- "did you check the other tasks, or only
   the one that gave you a result?" -- with a measured answer.
3. **It protects our own numbers.** Our denoise and derain comparisons are unaffected;
   only the dehaze column needs the caveat.

File: `reports/overlap_all_tasks.json`, script `scripts/overlap_all_tasks.py`.

---

## DEHAZE FLOOR RE-AUDIT — most of our own dehaze claims do not survive, 2026-09-06

Every claim in this project was judged against a dehaze floor of **0.203**, measured in the
51k-69k window. Two seeds of an identical configuration then differed by 0.561 dB at 90k.
If the floor was wrong for late training, the verdicts built on it are wrong too. Re-derived
properly from **11 shared checkpoints at >= 60k** of the S11-W24-KD seed pair, rather than
the single draw we had been quoting.

For two draws from N(0, sigma^2), E|d| = 1.1284 sigma, and a difference between two single
runs has SD = sigma * sqrt(2).

| task | mean\|d\| | sigma_hat | SD of a two-run difference | 95% band |
|---|---:|---:|---:|---:|
| denoise | 0.017 | 0.015 | 0.021 | **+/-0.041** |
| derain | 0.154 | 0.137 | 0.193 | **+/-0.378** |
| **dehaze** | **0.529** | **0.469** | **0.664** | **+/-1.301** |

### Every dehaze claim, re-judged

| claim | delta | vs old 0.203 | multiples of SD | verdict |
|---|---:|---|---:|---|
| KD at width 16 | +1.440 | outside | 2.2x | **SURVIVES** |
| KD at width 24 | +1.325 | outside | 2.0x | **SURVIVES** |
| width GT-only | +0.743 | outside | 1.1x | weakened, suggestive only |
| width at matched KD | +0.628 | outside | 0.9x | does not survive |
| architecture at fixed KD | +0.573 | outside | 0.9x | does not survive |
| norm swap, affine_clamp over LayerNorm | +0.466 | outside | 0.7x | does not survive |
| DFMG, mean of 3 replicates | +0.333 | outside | 0.5x | does not survive |
| beats teacher, seed 0 | +0.300 | outside | 0.5x | does not survive |
| beats teacher, mean of 2 seeds | +0.020 | inside | 0.0x | does not survive |

**Only the KD effect survives on dehaze** -- and it survives at BOTH widths, which is
corroboration rather than one lucky comparison. Everything else is inside noise.

The norm swap not surviving is the costly one: it was the single place in this project
where a mechanism was stated in advance and the measurement matched. The prediction may
still be correct; we simply cannot claim it from this evidence.

### The finding that outlives our own claims

**Dehaze is intrinsically the noisiest task in this benchmark** -- sigma ~ 0.47 dB
run-to-run, against 0.014 for denoise and 0.137 for derain, a 30x spread across tasks of
the same benchmark.

Set beside the contamination result, the two compose into a sharper critique than either
alone:
- the SOTS dehaze split is **15.4% training data**;
- a two-run difference on it has **SD 0.664 dB**;
- papers report it to **two decimal places** and claim SOTA on margins of **0.1-0.5 dB**.

The margins the field competes on are smaller than the noise, on a split that is one-sixth
memorised.

**Caveats, stated rather than buried.** The 11 checkpoints come from ONE seed pair and are
correlated, so this is better than a single draw but not a proper multi-seed study. Sigma
is measured on our architecture and training recipe; other setups may be tighter. It is
indicative, not definitive -- though it is more seed evidence than any of the seven audited
papers reports, since none reports any.

### Actions

1. Every dehaze verdict in `reports/all_models_vs_teacher.txt` and in earlier notes must be
   read against these bands, not the 0.203 floor.
2. The denoise and derain floors are TIGHT (+/-0.041, +/-0.378), so claims on those tasks
   are far more defensible and are unaffected.
3. A real multi-seed campaign is the only way to firm any of this up.

File: `reports/dehaze_floor_reaudit.json`, script `scripts/dehaze_floor_reaudit.py`.

---

## ARM COMPLETE — S13-DW (derain sampling weight 2.0), 90k, 2026-09-06

Clean re-score: **denoise 30.924 / derain 36.569 / dehaze 29.564 / mean 32.352**.

The first claim in this project judged against a TWO-SEED control rather than a single
point, and the first clean positive result since the architecture line was abandoned.

| vs | denoise | derain | dehaze |
|---|---:|---:|---:|
| control seed 0 | -0.035 (1.7 SD) | +0.347 (1.8 SD) | -0.808 (1.2 SD) |
| control seed 1 | -0.016 (0.8 SD) | +0.511 (2.6 SD) | -0.247 (0.4 SD) |
| **control 2-seed mean** | -0.026 (1.2 SD) | **+0.429 (2.2 SD)** | -0.527 (0.8 SD) |

SDs are of a two-run difference, from the re-derived late-training floors
(denoise 0.021, derain 0.193, dehaze 0.664).

**Result: raising derain's batch share from 33% to 50% buys +0.429 dB on deraining, at no
measurable cost to denoising or dehazing.** A recipe change, not an architectural one --
the third time in this project that a recipe change has outperformed the block it was
paired with, after the separable band gate and per-task FiLM both failed.

### A failed prediction, recorded

The stop/continue analysis fitted the decaying derain delta (peak +0.839 at 18k, +0.379 at
63k, 13 of 15 consecutive steps down, slope -0.0090 dB per 1k) and extrapolated **+0.116 at
90k**. The actual figure is **+0.347** against the same seed.

The decay did not continue. It flattened around 55-65k and held. A linear fit through a
decaying-then-plateauing curve over-predicts the decline, and the conclusion drawn from it
-- "derain weighting buys a transient gain that decays" -- was wrong. The arm was
nonetheless continued precisely so the extrapolation could be tested rather than asserted,
which is the only reason we know.

### Caveats

- One seed of the treatment against two of the control. The +0.429 is a point estimate
  from a single S13 run; a second S13 seed would bound it.
- Dehaze -0.527 is 0.8 SD, inside the band, and should not be read as a cost -- the same
  wobble was already mis-called as a real cost earlier in this arm's life and corrected.

### Follow-on

The control seed-2 watcher fired at 07:25:30 on S13's completion and launched
S11-W24-KD seed 2, which is now training. A third control seed is queued behind
S15-NOSTRIP on qbits. Those two are the highest-leverage runs available: they improve
every existing and future comparison retroactively, because the entire floor currently
rests on one seed pair with 1 degree of freedom.

---

## DEPLOYABILITY AUDIT COMPLETE — the same ten methods, 2026-09-06

Contribution B now has the breadth contribution D gained yesterday. **Four of ten export.
Five fail on a property of what the network computes. One cannot be tested at all.**

| method | venue | params | export | blocker | class |
|---|---|---:|---|---|---|
| PromptIR | NeurIPS'23 | 35.59M | SUCCESS | -- 471.018 ms, 100% NPU (2597/2597) | |
| DFPIR | CVPR'25 | 31.10M | SUCCESS | compile in flight | |
| HOGformer | AAAI'26 | 16.65M | SUCCESS, **51,176 nodes** | compile in flight | |
| BioIR | NeurIPS'25 | 15.85M | dynamo opset18 ONLY | adaptive_avg_pool2d on a chunk() output | TOOLING |
| AdaIR | ICLR'25 | 28.78M | FAILED 4/4 | value-dependent slice (model.py:349) then aten::fft_fft2 | ARCH |
| MoCE-IR | CVPR'25 | 25.35M | FAILED 4/4 | aten::fft_rfft2 AND tensor-indexed expert router | ARCH x2 |
| MoCE-IR-S | CVPR'25 | 11.48M | FAILED 4/4 | identical to MoCE-IR | ARCH x2 |
| StarIR | TPAMI'26 | 8.82M | FAILED 4/4 | aten::fft_rfft2 in FSAS | ARCH |
| AirNet | CVPR'22 | 8.93M | FAILED 4/4 | torchvision::deform_conv2d | ARCH |
| DSwinIR | arXiv'25 | -- | NOT TESTABLE | fused NATTEN CUDA op, no 3-task weights | ARCH (source only) |

Carried forward: Restormer 564.493 ms / 100% NPU; NAFNet 6.110 ms / 100%;
**ours 4.835 ms / 100% (1347/1347)**.

### Two failure families, and a third that is worse

**Frequency-domain attention** -- AdaIR, MoCE-IR, MoCE-IR-S, StarIR.
**Learned-offset sampling** -- AirNet, TUR, DSwinIR.
And MoCE-IR adds a third, more fundamental blocker: an expert router that indexes an
`nn.ModuleList` with a TENSOR, so **which layers execute depends on the input value**. That
is not a missing kernel; it is a graph that does not exist until the data arrives.

### The trend is the argument

The one method that exports first-try and profiles at 100% NPU is **the oldest all-in-one
design in the table** (PromptIR, NeurIPS 2023). Of the six methods from 2025-26, four fail
outright, one exports only through the dynamo exporter after three ONNX-level rescues, and
one compiles into 51,176 nodes for 16.6M parameters -- nine times PromptIR's graph at half
the parameters.

**Size is not the issue.** MoCE-IR-S at 11.5M fails identically to MoCE-IR at 25.4M, and
StarIR is the smallest method in the table at 8.8M and still unexportable.

### Combined with the contamination result

The field's post-2024 accuracy gains come from operators a mobile NPU cannot execute, while
a large share of the reported gain is measured on images the models memorised. The
mechanism producing the improvement cannot be shipped, and the improvement itself is partly
an artefact of the benchmark. Our student does the whole three-task job in **4.835 ms with
1347/1347 layers on the NPU** -- about 97x faster than the only member of the ten with a
real on-device number.

### Method notes that make the failures defensible

- Every failure was pushed through TorchScript at opsets 17 and 20 AND the dynamo exporter
  at 18 and 20 before being called architectural.
- **`onnxscript` was missing from the venv**, so every earlier dynamo attempt returned
  ModuleNotFoundError rather than a verdict. Installing it (audit venv only) makes the
  AdaIR finding sharper, not weaker: the failure now reads `Dynamic slicing on
  data-dependent value` naming model.py:349 directly.
- **AirNet was re-tested WITH a working DCNv2 kernel installed.** Even given a functioning
  deformable conv the op has no ONNX symbolic -- torchvision 0.20.1 registers symbolics for
  nms/roi_align/roi_pool only. This rules out "you simply lacked the dependency".
- No architecture was patched or simplified. The only wrappers were call-signature
  adapters, and DFPIR's fixed CLIP prompt embedding was frozen as a constant buffer exactly
  as its own test script does.
- TUR fails on the same deformable conv as AirNet and is **not counted as an independent
  data point**.

Files: `reports/export_audit_ten.json`, `scripts/export_audit_ten.py`. Three compiles
(DFPIR, HOGformer, BioIR) are still in flight with a detached finisher at
`scripts/export_audit_finish.sh`; only those latency cells remain.

---

### 2026-09-07 — S11-W24-KD seed 2 complete (90,000): the arm now has three seeds

**Arm:** S11-W24-KD (width 24 + response&feature KD from AdaIR). Final iteration 90,000.
Checkpoint `runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth`.
All three seeds evaluated on leak-free roots (bsd68 / rain100L / sots_clean).

| seed | denoise | derain | dehaze |
|---|---:|---:|---:|
| 0 | 30.9584 | 36.2236 | 30.4243 |
| 1 | 30.9398 | 36.0589 | 29.8023 |
| 2 | 30.9366 | 36.1457 | 29.7927 |
| **mean** | **30.9450** | **36.1428** | **30.0064** |
| SD (n=3) | 0.0118 | 0.0824 | 0.3619 |

**Gap to the AdaIR all-in-one teacher** (31.2534 / 38.6412 / 30.0719):

| task | gap |
|---|---:|
| denoise | -0.3084 |
| derain | -2.4984 |
| **dehaze** | **-0.0655** |

**Verdict.** Dehaze is level with the teacher: -0.066 dB from a 16.63M student against a
28.78M teacher, and far inside the seed SD of 0.362 -- i.e. indistinguishable. Denoise is
-0.31 dB, which is 26x the denoise seed SD and so a real deficit. Derain is -2.50 dB and
remains the outstanding gap; it is the task S13-DW's sampling change targets.

**Refined seed SDs.** These three seeds give SD 0.0118 / 0.0824 / 0.3619, tighter than the
0.015 / 0.137 / 0.469 previously carried from a two-seed estimate. Both describe CROSS-seed
spread. They are the right yardstick for comparing arms at different seeds and the WRONG
one for a paired same-seed comparison -- see the 2026-09-07 entry in
`cvpr2027/DECISIONS.md`, where applying the cross-seed band to a paired design had been
hiding a real +0.42 dB dehaze effect from the frequency block.

**Seed 1 is not uniformly low.** The earlier observation that seed 1 sits below seed 0 at
16/16 late checkpoints holds for this arm on denoise and dehaze, but seed 1's derain
(36.0589) is the lowest of the three while its denoise is mid-pack -- so the bias is
per-task, not a global "bad seed".

---

### 2026-09-07 — B0V3-DFMG seed 2 complete (90,000): the +0.42 dB dehaze effect DID NOT REPLICATE

**Arm:** B0V3-DFMG (StudentV3 + Decoder Frequency-Mining Gate), seed 2, 90,000 iterations.
Checkpoint `runs/b0v3_dfmg_s2/B0V3-DFMG/B0V3-DFMG_seed2_20260907_003041/last.pth`.
Paired against `runs/b0v3_s2` (B0V3 seed 2), clean roots both sides, 13 matched evaluations
over 54k-90k.

| task | seed 0 paired delta | seed 2 paired delta | mean of the two |
|---|---:|---:|---:|
| **dehaze** | **+0.4196** (t=11.1, 12/13) | **-0.4198** (t=-23.3, 13/13) | **-0.0001** |
| derain | -0.1046 (t=-10.6, 13/13) | +0.3001 (t=+13.9, 13/13) | +0.0978 |
| denoise | -0.0004 (t=-0.2, sign 6/13 -- at chance, as a zero effect should be) | -0.0060 (t=-3.4, 12/13) | -0.0032 |

**Verdict: the frequency block has no reproducible effect.** Both seeds produce a large,
highly significant, internally consistent result -- in opposite directions, of nearly
identical magnitude. Averaged over the two seeds the dehaze effect is -0.0001 dB.

**What this corrects.** On 2026-09-07 (earlier entry in `cvpr2027/DECISIONS.md`) the seed-0
result was reported as evidence that "the frequency block was never null" and that applying
the cross-seed band to a paired design had discarded a real effect. The paired arithmetic
was right and the significance was real. The *inference* was wrong: a paired comparison at
one seed measures that seed's response, and here the seed's response is the whole effect.

**What survives from that entry, and what does not.**
- SURVIVES: same-seed training is bitwise reproducible (independently re-confirmed; the two
  seed-0 B0V3 runs still agree to 0.000000 dB). A paired same-seed comparison genuinely has
  zero run-to-run noise.
- SURVIVES: the published floors are cross-seed quantities and describe cross-seed spread.
- DOES NOT SURVIVE: the suggestion that the cross-seed band was therefore the wrong yardstick
  for judging whether a block *works*. It is the right yardstick for exactly this question.
  The paired design answers "did this seed respond?"; generalisation needs seeds, and the
  +/-1.301 dB dehaze band was correctly warning that a +0.42 dB reading was not trustworthy.

**The sharper lesson.** Zero run-to-run noise makes a paired t-statistic arbitrarily large
without making the effect real. t = 11.1 on seed 0 and t = -23.3 on seed 2 are both correct
and both meaningless as evidence about the block. **Significance within a seed is not
evidence across seeds**, and the more reproducible the training, the more dangerous that
confusion becomes.

**Consequence for S17-W24-DFMG**, launched automatically behind this arm: it is a
single-seed paired test of the same block at width 24. Given a measured seed-to-seed swing
of +/-0.42 dB on dehaze, a single seed cannot answer whether the block helps. Flagged for a
decision rather than stopped, per the standing rule against killing training processes.

---

### 2026-09-07 — S13-DW seed 1 launched on qbits: replicating our only positive result

**Why this, ahead of everything else.** S13-DW (derain sampling weight 2.0, a recipe change
with no architecture change) is the single surviving positive training result in the
project: **+0.429 dB derain at 2.2 SD** against a two-seed control. It has **one seed**.

Hours earlier, B0V3-DFMG's **+0.4196 dB** dehaze effect -- comparable magnitude, paired at
the same seed, t = 11.1, 12 of 13 evaluations agreeing in sign -- **reversed to -0.4198 dB
on reseed**. S13-DW's headline number is of the same size, from the same protocol, on the
same architecture, and rests on the same single-seed evidence. It is therefore under exactly
the same suspicion, and it is the number the paper's constructive half leans on.

If it does not replicate, Section 6's "one positive training result" has to go. Better to
find that out now than after submission (CVPR 2027, ~13 Nov 2026).

**Setup.** `S13-DW --seed 1 --out-root runs/s13_dw_s1` on qbits (RTX 4080 SUPER), env `fyp`.
Pairs against the existing `S11-W24-KD` seed 1 at 90k on clean roots -- a paired comparison
at a second seed, which is precisely what the DFMG failure showed is required.

**Comparability verified before launch, not assumed.** `configs/train/s13_dw.yaml` is
byte-identical across both machines (md5 `4ee37e0fd0b01fdf4b9f5dc44bc0eb79`) and the ARMS
entry text matches devon's. Reported params 16,632,387 -- identical to S11-W24-KD,
confirming the arm is recipe-only.

**Known risk, accepted deliberately.** qbits is documented as unreliable for unattended
runs: a collaborator's vLLM server takes ~14.9 GB there and OOM-killed two of our arms on
2026-09-03. The machine has just rebooted and that server has not yet returned; we are using
6.7 GB of 16.4 GB, so its return would very likely kill this run. Checkpointing every 3k
iterations bounds the loss to ~20 minutes of compute. The alternative -- waiting for devon,
which is busy with S17 until roughly 90k -- costs more than the risk.

**What it decides.**
- Replicates (derain +0.3 dB or better at seed 1): the result stands on two seeds and the
  paper keeps its one constructive training claim.
- Reverses or vanishes: S13-DW joins DFMG, and the honest position becomes that *no*
  architecture or recipe change in this project survived reseeding -- which is itself a
  finding, and squarely the paper's measurement-discipline argument.

---

## 2026-09-07 — DFMG never had its oriented band-pass prior: a layout bug invalidates every DFMG result

**Found while redesigning the block**, by static analysis during a salvage audit and then
confirmed empirically.

### The bug

`self.bank = nn.Conv2d(channels, bands*channels, kernel, groups=channels)` is
**channel-major**: with `groups=C`, group `c` owns input channel `c` and output slots
`[c*B, (c+1)*B)`, so band `b` of channel `c` lives at index `c*B + b`.

`_oriented_bandpass_init` wrote `weight[b*C:(b+1)*C]` -- **band-major**, index `b*C + c`.

Measured consequence, on a freshly constructed gate (C=8, B=4, K=7): **every channel held
1 distinct filter out of 4.** Each channel received four identical copies of a single
filter. The bank started **rank-1 per channel** and the separable-oriented geometry the
block was designed around -- the one measured at 98.3% degradation ID -- was never
installed.

`band_power()` had the same mismatch: `.view(n, B, C).mean(dim=2)` mixed the band and
channel axes. `merge = Conv2d(B*C, C, 1, groups=C)` reads channel-major and is what pinned
down that the convolution layout is right and the init was the odd one out.

Both fixed: `weight[b::B, 0] = k`, and `.view(n, C, B).mean(dim=1)`. Re-verified: 4 distinct
filters of 4 on every channel inspected.

### Why this explains everything we measured

Forensics run earlier today on the trained seed-0 and seed-2 checkpoints found the block is
**not inert** -- it rewrites 29-81% of the signal norm -- and is not a brightness detector
(unlike AdaIR's own mask). But the two seeds learn **completely unrelated** band
preferences:

| condition | corr(seed 0 gains, seed 2 gains) |
|---|---:|
| clean | +0.056 |
| noise sigma 25 | -0.083 |
| rain | -0.070 |
| haze | +0.086 |

With four identical filters per channel, the four band powers are identical at
initialisation, the squeeze/excite gate sees four copies of one number, and **nothing breaks
the symmetry except noise.** Which band becomes which is decided per seed, arbitrarily.
That is precisely a zero-correlation outcome, and precisely a +0.42 / -0.42 dB coin flip.

The 5.4-5.9 decades of unnormalised squared power entering the sigmoid is a real
conditioning defect too, but it is the second-order problem. This was the first-order one.

### What is now invalid

**Every DFMG arm tested a degenerate block, not the design:** `B0V3-DFMG` seeds 0 and 2,
`B0V3-DFMG-DFC`, `B0V3-DFMG-V2`, and `S17-W24-DFMG`, which is at 81,000/90,000 as this is
written. Their checkpoints and numbers remain valid records of what those runs did; they are
**not** evidence about oriented band decomposition, and the two-seed null must not be quoted
as a verdict on the design.

`B0V3-DFMG-BANK` used `OrientedBasisBank` rather than the plain `Conv2d` path, so it may be
unaffected -- **not yet verified**, and it only reached 6,000 iterations.

S17 is not being killed: the standing rule forbids it, the defect is init-only so the run is
internally consistent, and it is 9,000 iterations from finishing. Its result should be
recorded and labelled uninterpretable as a DFMG test.

### What this means for the redesign

The user's instruction was to recraft DFMG with more bands, learned coefficients and
NPU-legal cross-attention. **The first fix is a one-line index change, not a new
architecture.** Before adding any expressiveness, the existing block deserves one clean
two-seed run with a working prior -- because we have never seen what it does.

Two further constraints, recovered from local project records that predate this session and
should not be re-litigated:
- The **oracle** linear frequency filter is worth only **+0.68 dB dehaze / +0.87 dB derain**.
  Against cross-seed bands of +/-1.301 (dehaze) and +/-0.378 (derain), dehaze is
  unmeasurable in principle and **derain is the only task where a frequency block can be
  demonstrated**. Orientation is worth +0.009 dB on denoise and +0.001 on haze.
- The design was deliberately settled as **k = 11** (gain saturates: +0.384 at k=11 vs
  +0.385 at k=15, +0.365 at k=7) and with **no normalisation or nonlinearity between the
  branches and the sum**, because that is what keeps the multi-branch bank exactly mergeable
  into one Conv at export. Our arms run **k = 7**, the weakest of the three. Any cross-band
  nonlinearity must sit outside the merge path or the deployability argument breaks.

---

### 2026-09-07 — S17-W24-DFMG seed 0 complete (90,000): the block HURTS at width 24, on all three tasks

**Arm:** S17-W24-DFMG (S11-W24-KD + the decoder frequency-mining gate, +41,912 params,
+0.252%, +5.87% MACs). Final iteration 90,000. Checkpoint
`runs/s17_w24_dfmg/S17-W24-DFMG/S17-W24-DFMG_seed0_20260907_071901/last.pth`.
Paired against `S11-W24-KD` seed 0 -- same seed, clean roots both sides, 13 matched
evaluations over 54k-90k.

| task | paired delta | per-eval SD | t (block-of-4) | sign |
|---|---:|---:|---:|---:|
| denoise | **-0.0146** | 0.0017 | -22.6 | 13/13 |
| derain | **-0.1990** | 0.0162 | -25.3 | 13/13 |
| **dehaze** | **-0.7520** | 0.2146 | **-30.3** | 13/13 |

Final-weight clean re-score: **30.943 / 36.030 / 29.568** against the control's
30.9588 / 36.2222 / 30.3717 -- deltas -0.016 / -0.192 / -0.804, agreeing with the paired
history by a second route.

**Verdict, in two parts, and the distinction matters.**

1. **As a test of the DFMG DESIGN this is uninterpretable**, and was labelled so before the
   run finished. S17 trained with the band/channel layout bug: `bank = Conv2d(C, B*C, k,
   groups=C)` is channel-major while `_oriented_bandpass_init` wrote band-major, so every
   channel held **1 distinct filter of 4**. The oriented band-pass prior the block is built
   around was never installed. Fixed after this run started; the fix is not in this arm.
2. **As a test of the block WE ACTUALLY SHIPPED it is decisive and negative.** At width 24,
   where distillation has already closed dehaze to -0.065 dB of the teacher, the block costs
   **-0.752 dB on dehaze** at 13/13 sign consistency. On the 7.45M model the same block was
   a seed-dependent coin flip (+0.42 / -0.42); on the stronger student it is consistently
   harmful. That is a coherent picture: a degenerate, rank-1-per-channel bank injects
   modulation the network must work around, and the more competent the host model, the more
   it costs.

**Consequence.** Do not ship the block, and do not read this as evidence about oriented band
decomposition. The design has still never been tested. The next DFMG arm must carry the
layout fix, and per the derivation in `cvpr2027/theory/band_decomposition.md` also needs
orders-1+2 steerable atoms -- because even the repaired init leaves bands 1-3 linearly
dependent (three oriented atoms at 0/60/120 span a 2-D space; Gram lambda_min = 7.77e-16,
against 0.324 for the steerable set).

**Cost note for whatever replaces it:** the gate measured this block at +5.87% MACs, inside
the +8.00% budget, but a dense k=11 bank would be +13.15% and CONDITIONAL. A rank-2
separable k=11 bank is +5.36% -- cheaper than the dense k=7 this arm ran, and exact at every
orientation, since oriented atoms are exactly rank 2 (residual 1.14e-16).


---

## 2026-09-09 -- S11-W32-KD COMPLETE (2026-09-09 02:28:26)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 78000 of 78000
- **Clean PSNR (in-training validation):** denoise 30.9754 / derain 36.4492 / dehaze 29.6215, mean3 32.3487
- **Gap to teacher:** -0.2780 / -2.1920 / -0.4504, mean -0.9735
- **Pre-registered bar:** mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB (2 x SE of a single-draw difference at the pooled cross-seed SD of 0.2009), i.e. mean gap > -0.4026
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.
- **Read the mean with care.** Dehaze PSNR is ~78%% a smooth brightness veil with a single-draw floor of 0.622 dB (`reports/dehaze_instability.md`), so a negative mean here may be carried entirely by a column that is noise. Report the per-task deltas and dehaze SSIM alongside.

---

## 2026-09-09 -- S26-GML STOPPED ON A PRE-REGISTERED GUARD VIOLATION

Stopped at iteration 45,000 of 90,000. Not a judgement call: the arm violated
every guard written into `configs/train/s26_gml.yaml` before it was launched.

| | at 45k vs S11-W24-KD | pre-registered rule | |
|---|---:|---:|---|
| dehaze (the target) | **-0.816** | bar: > +1.00 | **0 of 15** checkpoints positive, mean -0.499 |
| derain | **-0.933** | guard: not below -0.19 | 5x past the guard |
| denoise | **-0.163** | guard: not below -0.03 | 5x past the guard |

**What is falsified.** The measurement behind the arm stands -- dehaze error IS
dominated by a smooth brightness veil, one global scalar per image IS worth
+2.290 dB, and a runs dehaze PSNR IS predicted by its mean brightness error at


---

## 2026-09-09 -- S26-GML STOPPED ON A PRE-REGISTERED GUARD VIOLATION

Stopped at iteration 45,000 of 90,000. Not a judgement call: the arm violated
every guard written into `configs/train/s26_gml.yaml` before it was launched.

| | at 45k vs S11-W24-KD | pre-registered rule | |
|---|---:|---:|---|
| dehaze (the target) | **-0.816** | bar: > +1.00 | **0 of 15** checkpoints positive, mean -0.499 |
| derain | **-0.933** | guard: not below -0.19 | 5x past the guard |
| denoise | **-0.163** | guard: not below -0.03 | 5x past the guard |

**What is falsified.** The measurement behind the arm stands -- dehaze error IS
dominated by a smooth brightness veil, one global scalar per image IS worth
+2.290 dB, and a run's dehaze PSNR IS predicted by its mean brightness error at
r = -0.9905 (`reports/dehaze_instability.md`). What is falsified is the
inference that penalising `|mean(pred) - mean(clean)|` recovers any of it. At
weight 1.0 the term dominates the objective and degrades all three tasks,
including the one it targets.

**What is NOT established.** Whether a smaller weight would work. `mean_weight:
1.0` was flagged in the config itself as "a first estimate, not a tuned value",
and the term measured ~0.11 against a Charbonnier of ~0.37 at step 3, i.e.
roughly 30% of the loss from the start. A sweep at 0.05-0.2 is a different
experiment and this arm does not speak to it.

**Operational note.** This arm ran CONCURRENTLY with S27-TGR from ~02:30, not
after it: the chain script resolved the wrong PID (a transient 882946 instead
of the trainer's 880977) and fired immediately. Both arms ran at ~1060
s/1000it, about half speed. Results are unaffected -- same seed, same data
order -- but devon throughput was halved for ~13 hours. Lesson already
recorded: never resolve a PID by scanning; take it from the process that
launched the job.

**Score for the architectural/objective programme: 0 for 8.** Six frequency and
context blocks, one channel-routing block (S27-TGR, negative on derain at 10
consecutive checkpoints as of 45k), and one objective term. The only levers
that have ever moved a number remain capacity (+0.50 dB per 2.2x), distillation
(+0.50), and task weighting (+0.35).


---

## 2026-09-09 -- S26-GML COMPLETE (2026-09-09 16:12:27)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 45000 of 45000
- **Clean PSNR (in-training validation):** denoise 30.7070 / derain 34.8691 / dehaze 28.5460, mean3 31.3740
- **Gap to teacher:** -0.5464 / -3.7721 / -1.5259, mean -1.9481
- **Pre-registered bar:** dehaze > +1.00 dB over the control's 30.3717 (a smaller dehaze effect is not adjudicable: 0.30 dB would need 30 seeds); GUARDS derain not below 36.03, denoise not below 30.93. ALSO REPORT SSIM -- a PSNR gain without an SSIM gain is brightness calibration, not dehazing
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-09 -- S27-TGR STOPPED AT 48k: the best-evidenced block we will ever build, and it did nothing

Stopped at iteration 48,000 of 90,000. Derain negative on **10 consecutive
checkpoints** since iteration 18,000, against a bar of +0.30.

| iter | d_denoise | d_derain | d_dehaze | d_mean |
|---|---:|---:|---:|---:|
| 18,000 | +0.032 | -0.058 | -0.483 | -0.170 |
| 27,000 | +0.033 | -0.085 | -0.488 | -0.180 |
| 36,000 | +0.023 | -0.116 | -0.515 | -0.203 |
| 45,000 | +0.019 | **-0.075** | -0.952 | -0.336 |

Derain over all 15 checkpoints: 5 positive, mean **-0.028**. Denoise **+0.019**,
i.e. nothing, exactly like every other arm ever run.

**What is NOT falsified.** The causal ablation behind this arm is clean and
stands: replacing the teacher's MDTA attention with the best possible diagonal
gate -- identity routing handed the true per-channel magnitudes for free, i.e.
strictly more capable than NAFNet's SCA -- costs the TEACHER 15.153 dB on
derain, 30x the pre-registered bar, with magnitude held exactly constant. The
diagonal direction has median cosine 0.065 with what MDTA actually emits. The
useful routing is static and task-selected, and a per-task fixed matrix
recovers 71.6% of it. All of that is measured and reproducible
(`reports/channel_routing.md`).

**What IS falsified** is the inference drawn from it: that a student trained
WITHOUT routing would recover any of that by being given routing. The teacher's
15 dB was measured by REMOVING a capability it had trained around for 150
epochs. Our student trained around its ABSENCE just as thoroughly, and reaches
within 2.4 dB on derain regardless. The capability is not the bottleneck; it is
one of several routes to the same place.

**This is the second time today the same reasoning failed.** S26-GML followed
it identically -- measure a mechanism (the dehaze brightness veil, r = -0.9905),
infer the student lacks it, penalise it directly -- and degraded all three
tasks. Two clean mechanisms, two failed transplants. **Measuring a mechanism in
the teacher, or in the data, does not license the inference that installing it
in the student transfers its benefit.** That is the methodological result of
2026-09-09 and it should be stated as one.

**Score: 0 for 8.** Five frequency blocks, a global-context block, a
progressive cascade, a channel-routing block, and an objective term. The only
levers that have ever moved a number remain capacity (+0.50 dB per 2.2x),
distillation (+0.50), and task weighting (+0.35) -- all three of which are
regime or optimisation changes, not representation changes.

**Consequence, and it is the reason devon is now running what it is running.**
Per `reports/PROBLEM_FORMULATION.md`: stop varying the architecture until the
regime has been varied once. devon is now on S22-DR1T-W24 (the single-task
derain control that has never existed at w24) and S21-DLW (the optimisation
route to interference, built from the gradient measurement). qbits continues
S11-W24-KD-LONG. All three vary the regime; none varies the architecture.


---

## 2026-09-09 -- S27-TGR COMPLETE (2026-09-09 16:44:47)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 48000 of 48000
- **Clean PSNR (in-training validation):** denoise 30.9025 / derain 35.8524 / dehaze 28.5345, mean3 31.7631
- **Gap to teacher:** -0.3509 / -2.7888 / -1.5374, mean -1.5590
- **Pre-registered bar:** derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed control mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall more than 0.20 dB below 32.5176
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-10 -- S11-W24-KD-LONG COMPLETE (2026-09-10 09:16:33)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0252 / derain 36.6649 / dehaze 30.2305, mean3 32.6402
- **Gap to teacher:** -0.2282 / -1.9763 / +0.1586, mean -0.6820
- **Pre-registered bar:** mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB. Compare FINAL vs FINAL -- this is a fresh 180k cosine, not a resume, so its reading at 90k is NOT comparable to the control at 90k
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-10 -- S22-DR1T-W24 and S21-DLW stopped at 72k to free devon

Both stopped by instruction at iteration 72,000 of 90,000 (80%). Checkpoints are in
their run directories. Neither is a partial in the damaging sense: S22 had already
passed its peak, and S21 has 24 consecutive checkpoints.

### S22-DR1T-W24 -- the diagnostic, and it ANSWERS THE FORMULATION

| | |
|---|---:|
| peak derain | **37.6521** at iteration 57,000 |
| at 72,000 | 37.6186 (past peak, declining as predicted) |
| multi-task control, 3-seed mean | 36.1428 |
| **interference at w24** | **+1.5093 dB** |
| teacher | 38.6412 |
| **specialist gap** | **0.9891 dB** |

**The two components now sum to the observed deficit.** Interference 1.509 + specialist
gap 0.989 = **2.498 dB**, against the measured multi-task gap to the teacher of 2.418 dB.
They account for the whole thing.

This resolves `reports/PROBLEM_FORMULATION.md` decisively onto the "near 37.1" branch, and
past it. **Interference is the LARGER of the two components** -- 61% of the deficit -- and
it is a training-regime property, not a representational one. Eight architectural
interventions attacked it through representation and all failed; a single-task split
recovers 1.51 dB of it immediately.

It also confirms the overfitting prediction exactly: peak at 57k then decline, the same
shape as both w16 seeds (peaks at 24k/27k/45k). 200 unique images, ~11,500 passes by 72k.

**It does NOT surpass the teacher**, as predicted -- it needed +0.99 dB more and was
already declining. The interesting result was never "does it beat 38.641"; it is that a
16.6M student gets within **0.99 dB** of a non-deployable 28.8M teacher when not forced to
share, and gives up **1.51 dB** the moment it is.

### S21-DLW -- the first arm in this project to clear its bar AND its guard

| | at 72,000 | pre-registered |
|---|---:|---|
| derain | **+0.474** (24 of 24 checkpoints positive) | bar: >= +0.30 -- **CLEARED** |
| denoise | +0.005 | -- |
| dehaze | **-0.771** | -- |
| mean3 vs control | **-0.097** | guard: not below -0.20 -- **HELD** |

Derain positive on **every checkpoint**, and the derain gain is 5.8x the measured derain
cross-seed SD of 0.0819. Denoise recovered from -1.129 early to +0.005, i.e. free.

**But read it as a trade, not a win.** The dehaze cost of -0.771 is ABOVE its own
single-draw floor of 0.622, so it is real and not noise. The arm buys 0.474 dB of derain
for 0.771 dB of dehaze, and the mean moves against us by 0.097 -- inside the guard, but
negative. Whether that trade is worth making depends on whether derain or the mean is the
quantity we care about, and that is a framing decision, not a measurement.

**In context of S22:** the loss weight recovers **0.474 of the 1.509 dB** of interference
that S22 says is available -- 31% -- at zero deployment cost, no architecture change and
no data change. A weight sweep (2 / 8) would map where the optimum sits and whether more
of that 1.5 dB is reachable before the dehaze cost overtakes it. That is the obvious next
arm and it was never run.

### Standing score

Levers that have moved a number: **capacity** (+0.50 dB per 2.2x), **distillation**
(+0.50), **task weighting** (+0.35 sampler, +0.47 loss). All three are regime or
optimisation changes. Representation changes: **0 for 8**.


---

## 2026-09-10 -- S11-W24-KD-LONG COMPLETE at 180,000. The schedule was part of the ceiling.

Ran to target. Same architecture, same data, same seed, same KD recipe as the control --
`total_iters` 90,000 -> 180,000 was the only line changed.

| | denoise | derain | dehaze | mean gap |
|---|---:|---:|---:|---:|
| LONG @180k | 31.0252 | 36.6649 | 30.2305 | **-0.6820** |
| control @90k, 3-seed mean | 30.9449 | 36.1428 | 29.9958 | -0.9610 |
| **delta** | **+0.0803** | **+0.5221** | +0.2347 | **+0.2790** |

Against the measured cross-seed SDs: denoise **6.7 sigma**, derain **6.4 sigma**, dehaze
0.73 sigma (inside its noise, not adjudicable).

### Verdict on its pre-registered bar: DOES NOT CLEAR

The bar was mean gap improving by > 0.402 dB. It improved by 0.279. **It fails.**

### But the bar was the wrong instrument, for the third time

This is the same failure mode as S11-W32-KD: a mean-gap bar diluted by a dehaze column
whose single-draw floor is 0.622 dB. Read per task, the arm is unambiguous -- derain
+0.522 at 6.4 sigma and denoise +0.080 at 6.7 sigma are both far outside noise. The
honest statement is that **doubling the schedule buys +0.52 dB on derain and +0.08 on
denoise**, not that "the schedule does nothing".

The lesson is now recorded three times over and should be acted on: **stop setting bars on
the 3-task mean.** Dehaze contributes 0.3232 of cross-seed SD against derain's 0.0819 and
denoise's 0.0119, so the mean is roughly a dehaze-noise detector. Future arms should
pre-register per-task bars.

### What this does to the picture

Derain deficit, fully decomposed as of today:

| component | size | source |
|---|---:|---|
| interference (multi-task vs single-task, w24) | **1.509 dB** | S22-DR1T-W24 peak 37.6521 |
| specialist gap (single-task vs teacher) | **0.989 dB** | 38.6412 - 37.6521 |
| **sum** | **2.498** | vs the observed 2.418 dB deficit |

Levers measured against it:

| lever | derain gain | kind |
|---|---:|---|
| **schedule 90k -> 180k** | **+0.522** | regime |
| loss weight, derain 4.0 | +0.474 | optimisation |
| sampler weight, derain 2.0 | +0.344 to +0.458 | optimisation |
| capacity w24 -> w32 | +0.230 | regime |
| **eight architectural blocks** | **0** | representation |

**The schedule is now the single largest lever we have found**, and it is the one that
`reports/PROBLEM_FORMULATION.md` predicted mattered because it was the only thing all
twenty arms shared. That prediction is confirmed. It also means every capacity and KD
conclusion in this project was measured in a regime that was leaving ~0.5 dB of derain on
the table, which is larger than most of the effects those conclusions were arguing about.

### What it does NOT establish

Whether 180k is itself the ceiling, or whether 300k (Restormer's budget) buys more. The
curve is flattening -- derain moved 36.659 -> 36.665 over the final 9,000 iterations -- so
most of the available gain looks collected, but that is an eyeball read of one run, not a
measurement. And this is a single seed against a 3-seed control mean.


---

## 2026-09-10 -- S27-TGR COMPLETE (2026-09-10 16:12:45)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 48000 of 48000
- **Clean PSNR (in-training validation):** denoise 30.9025 / derain 35.8524 / dehaze 28.5345, mean3 31.7631
- **Gap to teacher:** -0.3509 / -2.7888 / -1.5374, mean -1.5590
- **Pre-registered bar:** derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed control mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall more than 0.20 dB below 32.5176
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-10 -- S27-TGR COMPLETE (2026-09-10 16:14:02)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 48000 of 48000
- **Clean PSNR (in-training validation):** denoise 30.9025 / derain 35.8524 / dehaze 28.5345, mean3 31.7631
- **Gap to teacher:** -0.3509 / -2.7888 / -1.5374, mean -1.5590
- **Pre-registered bar:** derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed control mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall more than 0.20 dB below 32.5176
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-10 -- S26-GML COMPLETE (2026-09-10 16:15:07)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 45000 of 45000
- **Clean PSNR (in-training validation):** denoise 30.7070 / derain 34.8691 / dehaze 28.5460, mean3 31.3740
- **Gap to teacher:** -0.5464 / -3.7721 / -1.5259, mean -1.9481
- **Pre-registered bar:** dehaze > +1.00 dB over the control's 30.3717 (a smaller dehaze effect is not adjudicable: 0.30 dB would need 30 seeds); GUARDS derain not below 36.03, denoise not below 30.93. ALSO REPORT SSIM -- a PSNR gain without an SSIM gain is brightness calibration, not dehazing
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-10 -- S11-W24-KD-LONG COMPLETE (2026-09-10 16:16:13)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0252 / derain 36.6649 / dehaze 30.2305, mean3 32.6402
- **Gap to teacher:** -0.2282 / -1.9763 / +0.1586, mean -0.6820
- **Pre-registered bar:** mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB. Compare FINAL vs FINAL -- this is a fresh 180k cosine, not a resume, so its reading at 90k is NOT comparable to the control at 90k
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-14 -- S30-MAX COMPLETE (2026-09-14 23:16:20)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0837 / derain 37.1563 / dehaze 30.2433, mean3 32.8278
- **Gap to teacher:** -0.1697 / -1.4849 / +0.1714, mean -0.4944
- **Pre-registered bar:** PER-TASK bars, deliberately not a mean-gap bar -- the 3-task mean has produced three misleading verdicts in a row because dehaze's cross-seed SD (0.3232) dwarfs derain's (0.0819) and denoise's (0.0119). PRIMARY: derain >= 37.50 (+1.36 over the 3-seed control mean 36.1428, i.e. 16.6 sigma; the TEACHER is 38.6412 and the arithmetic says that likely needs the untested augmentation lever too). GUARD: denoise >= 30.93. GUARD: dehaze >= 30.00, so it keeps beating the teacher's 30.0719. STRETCH: mean gap > -0.40.
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-17 -- S30-MAX COMPLETE (2026-09-17 20:40:24)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0837 / derain 37.1563 / dehaze 30.2433, mean3 32.8278
- **Gap to teacher:** -0.1697 / -1.4849 / +0.1714, mean -0.4944
- **Pre-registered bar:** PER-TASK bars, deliberately not a mean-gap bar -- the 3-task mean has produced three misleading verdicts in a row because dehaze's cross-seed SD (0.3232) dwarfs derain's (0.0819) and denoise's (0.0119). PRIMARY: derain >= 37.50 (+1.36 over the 3-seed control mean 36.1428, i.e. 16.6 sigma; the TEACHER is 38.6412 and the arithmetic says that likely needs the untested augmentation lever too). GUARD: denoise >= 30.93. GUARD: dehaze >= 30.00, so it keeps beating the teacher's 30.0719. STRETCH: mean gap > -0.40.
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-17 -- S27-TGR COMPLETE (2026-09-17 20:40:24)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 48000 of 48000
- **Clean PSNR (in-training validation):** denoise 30.9025 / derain 35.8524 / dehaze 28.5345, mean3 31.7631
- **Gap to teacher:** -0.3509 / -2.7888 / -1.5374, mean -1.5590
- **Pre-registered bar:** derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed control mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall more than 0.20 dB below 32.5176
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-17 -- S26-GML COMPLETE (2026-09-17 20:41:24)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 45000 of 45000
- **Clean PSNR (in-training validation):** denoise 30.7070 / derain 34.8691 / dehaze 28.5460, mean3 31.3740
- **Gap to teacher:** -0.5464 / -3.7721 / -1.5259, mean -1.9481
- **Pre-registered bar:** dehaze > +1.00 dB over the control's 30.3717 (a smaller dehaze effect is not adjudicable: 0.30 dB would need 30 seeds); GUARDS derain not below 36.03, denoise not below 30.93. ALSO REPORT SSIM -- a PSNR gain without an SSIM gain is brightness calibration, not dehazing
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-17 -- S11-W24-KD-LONG COMPLETE (2026-09-17 20:42:24)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0252 / derain 36.6649 / dehaze 30.2305, mean3 32.6402
- **Gap to teacher:** -0.2282 / -1.9763 / +0.1586, mean -0.6820
- **Pre-registered bar:** mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB. Compare FINAL vs FINAL -- this is a fresh 180k cosine, not a resume, so its reading at 90k is NOT comparable to the control at 90k
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-18 -- S30-MAX COMPLETE (2026-09-18 00:04:54)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0837 / derain 37.1563 / dehaze 30.2433, mean3 32.8278
- **Gap to teacher:** -0.1697 / -1.4849 / +0.1714, mean -0.4944
- **Pre-registered bar:** PER-TASK bars, deliberately not a mean-gap bar -- the 3-task mean has produced three misleading verdicts in a row because dehaze's cross-seed SD (0.3232) dwarfs derain's (0.0819) and denoise's (0.0119). PRIMARY: derain >= 37.50 (+1.36 over the 3-seed control mean 36.1428, i.e. 16.6 sigma; the TEACHER is 38.6412 and the arithmetic says that likely needs the untested augmentation lever too). GUARD: denoise >= 30.93. GUARD: dehaze >= 30.00, so it keeps beating the teacher's 30.0719. STRETCH: mean gap > -0.40.
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-18 -- S27-TGR COMPLETE (2026-09-18 00:04:54)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 48000 of 48000
- **Clean PSNR (in-training validation):** denoise 30.9025 / derain 35.8524 / dehaze 28.5345, mean3 31.7631
- **Gap to teacher:** -0.3509 / -2.7888 / -1.5374, mean -1.5590
- **Pre-registered bar:** derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed control mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall more than 0.20 dB below 32.5176
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-18 -- S26-GML COMPLETE (2026-09-18 00:05:55)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 45000 of 45000
- **Clean PSNR (in-training validation):** denoise 30.7070 / derain 34.8691 / dehaze 28.5460, mean3 31.3740
- **Gap to teacher:** -0.5464 / -3.7721 / -1.5259, mean -1.9481
- **Pre-registered bar:** dehaze > +1.00 dB over the control's 30.3717 (a smaller dehaze effect is not adjudicable: 0.30 dB would need 30 seeds); GUARDS derain not below 36.03, denoise not below 30.93. ALSO REPORT SSIM -- a PSNR gain without an SSIM gain is brightness calibration, not dehazing
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-18 -- S11-W24-KD-LONG COMPLETE (2026-09-18 00:06:56)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 180000 of 180000
- **Clean PSNR (in-training validation):** denoise 31.0252 / derain 36.6649 / dehaze 30.2305, mean3 32.6402
- **Gap to teacher:** -0.2282 / -1.9763 / +0.1586, mean -0.6820
- **Pre-registered bar:** mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB. Compare FINAL vs FINAL -- this is a fresh 180k cosine, not a resume, so its reading at 90k is NOT comparable to the control at 90k
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-18 -- S31-PAFB COMPLETE (2026-09-18 14:08:08)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 90000 of 90000
- **Clean PSNR (in-training validation):** denoise 30.9718 / derain 36.2871 / dehaze 29.5472, mean3 32.2687
- **Gap to teacher:** -0.2816 / -2.3541 / -0.5247, mean -1.0535
- **Pre-registered bar:** PER-TASK bars against the S11-W24-KD 3-seed control (denoise 30.9449, derain 36.1428, dehaze 29.9958). PRIMARY derain >= 36.44 (+0.30, 3.2 SE). GUARD denoise >= 30.93. GUARD dehaze >= 29.70 (inside its 0.622 floor). NOT export-legal in the strict sense -- the gate returns CONDITIONAL, not PASS, on AveragePool/Resize plus a MAC overshoot that is a 256-vs-128 export-resolution artefact. The SCALAR-cutoff arm: the collaborator's PAFB as designed.
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` (refreshed above).
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.


---

## 2026-09-18 -- S32-PAFB-SP COMPLETE (2026-09-18 23:25:11)

Written automatically by `scripts/overnight_watch.py` under the CLAUDE.md standing rule.

- **Final iteration:** 90000 of 90000
- **Clean PSNR (in-training validation):** denoise 30.9521 / derain 36.0789 / dehaze 29.4040, mean3 32.1450
- **Gap to teacher:** -0.3013 / -2.5623 / -0.6679, mean -1.1772
- **Pre-registered bar:** PER-TASK bars against the S11-W24-KD 3-seed control (denoise 30.9449, derain 36.1428, dehaze 29.9958). PRIMARY derain >= 36.44 (+0.30, 3.2 SE). GUARD denoise >= 30.93. GUARD dehaze >= 29.70 (inside its 0.622 floor). NOT export-legal in the strict sense -- the gate returns CONDITIONAL, not PASS, on AveragePool/Resize plus a MAC overshoot that is a 256-vs-128 export-resolution artefact. The PER-PIXEL cutoff arm, OUR deviation -- the source design rules per-pixel cutoffs out on scope grounds. Its control is S31-PAFB, not the baseline.
- **Verdict: DOES NOT CLEAR THE BAR**
- Numbers above are the run's own validation records. The authoritative figures are the clean re-score in `reports/arm_rescores.json` -- NOT yet refreshed for this arm.
- **Still owed by a human/interactive session:** regenerate `all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two passes, no hyperref) -- this script cannot run MiKTeX.
