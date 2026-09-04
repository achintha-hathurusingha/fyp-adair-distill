# What did not work — failed hypotheses and testing errors

**Compiled 2026-09-04 by reading the repository record**, not from memory: every report
under `reports/`, the `teacher-experiments/` TEST01–20 series, `runs/*/history.json` for
every arm stopped before target, and `reports/methodology/measurement_failure_modes.md`.

The baseline throughout is **StudentV3 / B0V3**: a 7.45M NAFNet-based U-Net
(width 16, enc `[2,2,4,8]`, middle 12, dec `[2,2,2,2]`) with a dark-channel-prior input
channel, two strip-pooling gates and two oriented-streak gates. Every entry below states
**how it differed from that baseline**, **what it was meant to achieve**, and **what
actually happened**.

---

# PART A — Architectural hypotheses that failed

## A1. LaplacianFrequencyGate — deleted before it was ever trained

**Difference from baseline:** a Laplacian-pyramid decomposition plus an SE-style gate
inserted in the decoder path.

**What we were trying to do:** reproduce AdaIR's headline claim that "frequency mining" is
worth **+1.58 dB** (its Table 7).

**What happened:** the premise was false. AdaIR's frequency mask half-width is
`(h // 128 * rate).int()` with `rate ≈ 0.5`, which **truncates to exactly 0** for any
feature map under 256 px — and AdaIR trains on 128 px patches. FFT and IFFT then cancel
(measured 2.4e-07) and the module computes `torch.abs()`. Confirmed independently on 300
images (TEST01), re-derived in TEST18 and TEST20. Repaired properly — resolution-
independent and differentiable — and retrained with a control arm, the fix is worth
**~0.00 dB**; every arm landed within 0.02 dB of baseline.

**Why it matters:** we deleted a module whose only justification we had ourselves
disproved. Keeping it would have been incoherent.

## A2. DFMG v1 — the frequency-mining block (derain claim failed; dehaze survived)

**Difference from baseline:** two extra gates at the two highest-resolution decoder stages
(+22,184 params, **+0.30 %**). Each: a static oriented depthwise bank `C → B·C`, per-band
spectral power read off by `conv → square → global-pool` (the Plancherel identity,
verified to 1.97e-16), SE-style per-band gains, a grouped 1×1 merge, residual add.

**What we were trying to do:** obtain AdaIR's *mine-and-modulate* behaviour in NPU-static
ops — no FFT, no attention — targeting derain, whose oriented, local structure AdaIR's
isotropic mask cannot express.

**What happened:** **the derain claim did not survive.**

| comparison | Δ derain | Δ dehaze |
|---|---:|---:|
| vs `b0v3_s2` (control degraded by an OOM interruption) | +0.230 | +0.381 |
| vs `b0v3_s0_clean` (**fresh, uninterrupted** control) | **−0.060** | **+0.404** |

Against a clean control the derain gain is **−0.060 — inside the 0.108 floor, i.e. nothing.**
The +0.230 was an artifact of comparing against a control that had itself been damaged.
**Dehaze (+0.40, ~2× its floor) reproduced across both controls and is the block's one real
effect** — on the smooth, global, low-frequency task, not the oriented one it was designed for.

## A3. DFMG-V2 / "BANK" — constraining the filters to a fixed oriented basis

**Difference from baseline (and from A2):** the bank's free depthwise weights were replaced
by **learned coefficients over a fixed oriented dictionary** (DCFNet-style, 3 atoms per
band), so orientation could not drift.

**What we were trying to do:** the trained v1 bank had drifted far off its oriented
initialisation (cosine-to-init **0.05–0.39**). We read that as *losing valuable geometry*
and built V2 to prevent it.

**What happened:** **it regressed derain by −0.18 to −0.26 dB across six consecutive
checkpoints** against a fresh control, and was stopped at 24k.

**Why — and the reading we had under-weighted:** training drifted away from oriented
*because oriented is not where the optimum lies*; V2 forced the filters back into a subspace
they had deliberately left. Our own S0.1 had already implied this: an oriented bank and a
free k×k conv have **identical capacity** ("orientation is an inductive bias, not
capacity"), and a **random support of the same size loses 0.86–2.05 dB** — a 3-atom basis is
far more restrictive than oriented4's 49 taps. The literature agrees and explains the regime
boundary: no paper shows a fixed oriented dictionary beating free filters *in restoration*
(every positive DCFNet/steerable result is classification); FILTRA reports steerable filters
are disadvantaged on **high-frequency-texture** data; Wang et al. (ICML'22) show strict
structured constraints hurt when the true symmetry is **imperfect** — and rain is curved,
motion-blurred and continuously angled, not a clean discrete set.

## A4. DFMG + DFC supervision — no measurable benefit, and initially inert

**Difference from baseline:** an auxiliary loss supervising each gate's predicted band curve
against a Degradation Frequency Curve computed from `(degraded, clean)` by the same
`conv → square → pool` — no teacher, no FFT.

**What we were trying to do:** give the band gains an explicit target so a *trained* network
could reach the per-image band-gain oracle that end-to-end PSNR training alone did not.

**What happened:** two failures.
1. **The loss was entirely inert for the whole of the first run.** `build_config()` carries
   only a fixed set of top-level YAML sections and **silently drops unknown ones**; the
   `dfmg:` block never reached the trainer, so the weight defaulted to 0. Caught only
   because the ablation arm produced **bit-identical** numbers to the arm that supposedly
   had the loss on.
2. Once genuinely wired, the delta stayed **inside the noise band for 60k iterations**,
   with the mean drifting slightly negative. Stopped at 69k.

## A5. S3.3 reparameterisable block (K11 / ORI) — abandoned mid-run

**Difference from baseline:** a large-kernel (K11) or oriented (ORI) reparameterisable block
at the decoder stages, mergeable into a single conv at deploy.

**What we were trying to do:** buy training-time capacity that costs nothing at inference.

**What happened:** **abandoned** — K11 stopped at 42k, ORI at 3k, ORI-MID never launched,
the orchestrator killed. No placement question was answered. This is an *interrupted
experiment*, not a negative result, and should be reported as such.

## A6. S0.4 / S3.4 input-space adaptive band gating — measured ≈ 0, then reopened

**Difference from baseline:** per-image spectral band gains applied in the input space.

**What we were trying to do:** escape the static-filter ceiling by making the frequency
selection input-dependent.

**What happened:** measured **≈0 dB** adaptive advantage, and the route was closed — then
the **closure was withdrawn**, because the holdout that produced it was confounded by a
top/bottom luminance domain shift that penalised only the adaptive arm. On corrected
interleaved/strip splits the advantage is real, but only as a **GT-access oracle bound**, and
**oriented geometry never converged**. Net: not a clean negative, a *disputed* one.

## A7. S0.5 local band gating — +0.005 dB

**Difference from baseline:** the same band-gain idea fitted **locally** rather than globally.

**What we were trying to do:** test whether spatially-varying gains carry information a
single global gain does not.

**What happened:** the adaptive advantage was **+0.005 dB**. Clean, cheap negative — killed,
and it correctly cascaded to kill the dependent LKA-style spatial block.

## A8. S1.1 width scaling (GT-only) — killed, then partially retracted

**Difference from baseline:** width 16 → 24 (16.63M) → 32 (29.46M), GT-only.

**What we were trying to do:** close the 3.48 dB derain gap with capacity.

**What happened:** **+77 % params (w24→w32) bought +0.012 dB mean.** Killed.

**And then our own claim was retracted.** We had reported "capacity turns over — w24 beats
w32". Every difference in that table (w24−w32 = **0.089 dB**) is **6–9× smaller than the
run-to-run variation measured on this exact architecture**, so *no ranking between those
models is supportable*. The defensible statement is only: **quadrupling capacity buys no
measurable quality**, so 7.45M is the right choice.

**Important scope note:** this sweep was **GT-only**. Capacity *with KD* was never tested
here, and when it later was (w24 + KD), it produced the largest effect in the project.

## A9. FiLM degradation conditioning — a consistent, *growing* regression

**Difference from baseline:** an auxiliary degradation classifier on `middle_blks` plus FiLM
(scale+shift) conditioning of the same features.

**What we were trying to do:** give the network explicit degradation-awareness so the three
tasks would interfere less.

**What happened:** it got **worse, and the gap widened with training**:

| iter | combined Δ | denoise Δ | derain Δ | dehaze Δ |
|---:|---:|---:|---:|---:|
| 15k | −0.385 | −0.175 | −0.172 | −0.808 |
| 45k | −0.615 | −0.163 | −0.486 | −1.198 |
| 69k | −0.598 | −0.146 | −0.429 | −1.220 |

Stopped at 69k. **Not a divergence** — clamps at 0 %, grad norms small, and the classifier
itself worked (>99.9 % confident by 15k). The model simply converged to a worse solution,
worst on dehaze.

---

# PART B — Distillation hypotheses that failed (`teacher-experiments/`)

| test | hypothesis | verdict |
|---|---|---|
| **TEST01–06R** | AdaIR's FFT frequency path is load-bearing for restoration | **CLOSED** — not causally load-bearing at any tested resolution; 6 tests, increasing rigour |
| **TEST07-B** | plain latent KD improves a compact student | **NO-GO, −0.79 dB**, negative in all 3 seeds — the student matched the teacher's representation almost perfectly (cosine ≈0.99, probe ≈96.2 %) and still restored *worse*. Exception: noise favoured KD (+1.24) |
| **TEST09 / TEST11** | more operator rank ⇒ more capacity to use the degradation code | **NO-GO** — effective rank plateaus at ~1–3 regardless of configured rank (F2≈F4≈F8≈F16, ≤16 % utilisation). The bottleneck is coefficient generation, not operator capacity |
| **TEST10** | distil the teacher's restoration *trajectory* | **INVALID** — representational collapse in jointly-trained projection heads, caught only by a cross-input pairwise-cosine diagnostic |
| **TEST10-R** | same, with frozen leakage-safe PCA-32 targets | valid, trustworthy **NO-GO** |
| **TEST13** | let the low-rank operator's *basis* adapt to degradation | decisive **NEGATIVE** — underperformed the fixed basis in all 3 seeds despite 8.5–13.7× adaptation magnitude |
| **TEST14** | an explicit 8-band radial FFT descriptor adds information beyond `e_D` | **NO-GO + REDUNDANT** — zero incremental probe accuracy, and CCA = 0.867 with the already-distilled code |
| **kd_freq** | FFT-magnitude loss between student and teacher *output pixels* | **null** — delta oscillates in a ±0.1 dB band with no consistent sign. Mechanism understood afterwards: magnitude-only loss discards phase, and complex-mode loss is near-redundant with the spatial term by Parseval |

---

# PART C — Data and schedule hypotheses that failed

## C1. DERAIN-W50 — reallocating sampling share does not recover dilution

**Difference from baseline:** task sampling weights changed from equal thirds to
`{denoise 1, derain 2, dehaze 1}` — a 50 % derain share.

**What we were trying to do:** single-task derain training is worth ~+1.6 dB over
all-in-one; we tested whether *partially* reallocating share recovers part of that.

**What happened:** **fails both pre-registered conditions.** Derain gained +0.05 dB
(bar: ≥ +0.40) while denoise+dehaze degraded by 0.64 dB (bar: ≤ 0.15). The dilution benefit
**does not interpolate** — a 50 % share recovers ~2.7 % of the isolation effect.

**Explanation found later:** the derain corpus is ~200 images against dehaze's 72,135. At
equal thirds derain already sees **~2,400 epochs** vs dehaze's **6.7**, so it is heavily
overfitted; giving it more share had nothing left to learn from.

## C2. Unlimited-data distillation (teacher-labelled synthetic rain) — closed

**What we were trying to do:** escape the 200-image rain corpus by generating unlimited
teacher-labelled synthetic rain.

**What happened:** closed after three pre-registered attempts with a held-out final test.
A related finding stands on its own: the real-vs-synthetic difference traced to **one line**
of screen compositing (`out += layer*(1−out/255)`), which anti-correlates rain with
luminance (d = 2.74) — an artifact absent from Rain100L. A claim that "the student
generalises better off-distribution" was **withdrawn** once that was found.

---

# PART D — Where the *testing* went wrong

These are our own measurement errors, not failed hypotheses. The full catalogue is
`reports/methodology/measurement_failure_modes.md` (14+ documented instances). The
representative classes:

| # | error | how it was caught |
|---|---|---|
| 1 | A floor computed over the **wrong iteration window**, then applied to a different window | a collaborator checked the window |
| 2 | A **correct command that did nothing** — ran, exited 0, changed nothing | checking the artifact, not the exit code |
| 3 | **Arithmetic done correctly on an undefined quantity** | asking what the number meant |
| 4 | A **verifier that answered a different question** than the one asked | reading the verifier |
| 5 | **A number invented to fill a slot** (a third decimal that did not exist in the source) | challenged and traced to source |
| 6 | A **regex that silently dropped configuration** | comparing intended vs saved config |
| 7 | **Checking a claim against your model of the data, rather than the data** | going back to the data |

**Four more added during this session:**

8. **A config key silently dropped by the pipeline** — `dfmg.dfc_weight` never reached the
   trainer, so the DFC loss was inert for an entire run. Caught only because the control arm
   was **bit-identical** to the treatment arm. *The same failure class as a pre-registration
   written as a YAML comment, which the trainer stripped when it re-serialised the config.*
9. **A degenerate proxy that returned a plausible null** — an "adaptive" arm implemented as
   the *mean* of per-region fits, which collapses to the global fit by construction and so
   returned ≈0 trivially. It would have been reported as a false NO-GO; caught by asking why
   the number was *exactly* zero, and fixed with a degenerate-parameter identity self-check
   (which then read exactly 0.0e+00, confirming the harness).
10. **A control-dependent result reported as a finding** — DFMG's derain "+0.230" measured
    against a control that had been degraded by an OOM interruption; against a fresh control
    the same arm reads **−0.060**. The direction of the conclusion depended on which control
    was used.
11. **A ranking asserted inside the noise floor** — "capacity turns over, w24 beats w32" rests
    on 0.089 dB, 6–9× smaller than measured run-to-run variation. Retracted.

**And an eval trap that produced a false alarm:** runs before ~2026-08-31 validated on
`test/{derain,dehaze}/demo`, carved from training data — **derain +1.08 dB, dehaze +4.57 dB
inflated**. Comparing a clean-eval arm against a leaked-eval arm once made a model look
"4.23 dB worse" when nothing was wrong with it.

---

# PART E — The patterns

**1. Single-pair results were repeatedly wrong.** DFMG derain flipped sign with the control.
The capacity ranking was inside noise. A single |d| draw has CV 0.756, so one checkpoint or
one pair is never a trend — and we acted as if it were, more than once.

**2. Explicit degradation-awareness kept failing.** FiLM conditioning regressed and the
regression *grew*; TEST13's adaptive basis lost in all seeds; TEST14's explicit frequency
descriptor was redundant with the code already being distilled. The pattern: **adding
explicit structure the network can already infer implicitly costs more than it returns.**

**3. Constraining the solution space hurt more than it helped.** Fixed oriented dictionary
(A3), adaptive basis (TEST13), higher operator rank (TEST09/11) — each imposed or extended
structure, each lost to the freer alternative.

**4. AdaIR's headline mechanism was inert.** Six independent tests closed it. Almost every
frequency-module idea in this project descended from a claim that was never true at the
resolutions anyone actually uses.

**5. What actually worked was capacity plus distillation together** — the one combination
the sweep never tested, because the sweep was GT-only and the KD arms were all width 16.

---

## What survives from all of this

- **Dehaze +0.40 dB** from DFMG, reproduced across two independent controls.
- **KD is neutral on single-task derain (+0.047, inside floor)** — the −0.388 penalty seen in
  the 3-task setting is *task competition*, not a property of KD.
- **Width + KD**, the current strongest effect, still under test.
- A methodology record that caught most of these errors *before* they reached a claim — which
  is itself the most transferable output of the project.
