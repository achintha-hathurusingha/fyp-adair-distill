# DERAIN-W50 - pre-registered reading rule

**Fixed before the first checkpoint existed** (verified: 0 entries in
history.json at time of writing). Nothing below was chosen with knowledge of a
result.

## The arm

Derain-weighted sampling, `{denoise 1.0, derain 2.0, dehaze 1.0}` = **50% derain**
of each batch against the control's 33%. GT-only, 7,447,331 params, identical to
`b0v3` in every other respect. Control: **`b0v3` GT-only**, so no KD correction
enters anywhere.

## Why this arm

Dilution is measured at **+1.864 dB** epoch-matched (b0v3 @69k 35.238 vs
DERAIN-ONLY @23k 37.102, both GT-only, both clean-eval). But DERAIN-ONLY is
single-task and therefore not deployable. This tests whether any of that is
recoverable **while keeping all three tasks**. It interpolates between two
measured endpoints rather than probing blind.

## Comparison - BOTH matchings reported, epoch-matched is primary

Derain exposure is 0.040 epochs/iter at 50% against 0.027 at 33%, so:

| arm iter | matches `b0v3` at | control derain (clean) |
|---:|---|---:|
| 46,000 | 69,000 (1,840 derain epochs) | 35.238 |
| 60,000 | 90,000 (2,400 derain epochs) | 35.547 |

Iteration-matched is also reported. Neither matching is unconfounded - epoch
matching gives the arm fewer optimizer steps, iteration matching gives it more
derain exposure - so **both are stated and neither is presented alone.**

## Metric and aggregation

- **Metric:** derain PSNR on leak-free `test/derain/rain100L`.
- **Aggregation:** a single value at the arm's **derain peak**, with the peak
  iteration reported alongside.
- **Floor:** the 46k read point falls in no measured window, so the conservative
  adjacent value is used - 21k-33k derain E|d| 0.160, one-seed 95% band
  **+/-0.393**. The 60k point sits inside 51k-69k and uses **+/-0.265**.

## SUCCESS REQUIRES BOTH CONDITIONS

The arm reallocates *away* from denoise and dehaze by a third each, so a
derain-only criterion would score a destructive trade as a win. The all-in-one
property is the entire reason this is not simply DERAIN-ONLY.

**1. Derain gain vs control, epoch-matched:**

| band | reading |
|---|---|
| >= +0.932 | major recovery (>= half the measured dilution effect) |
| +0.393 .. +0.932 | partial recovery, real |
| -0.393 .. +0.393 | **UNRESOLVED** - inside one-seed noise |
| <= -0.393 | worse than the control |

**2. Cost cap:** mean degradation of denoise + dehaze vs the same control
**<= 0.15 dB**. That is the tighter of the two late-window one-seed bands
(denoise +/-0.163, dehaze +/-0.499), so a loss beneath it is undetectable on the
tighter task and well inside noise on the looser one.

**Only the +/-0.393 line gates anything.** The labels above it are reporting
categories, not decision thresholds, and the recovered fraction of +1.864 is an
**output**, never the bar.

## Stopping rule

More derain share means more passes over the same 200 images. DERAIN-ONLY peaked
at 27k (2,160 derain epochs) and declined thereafter while train loss kept
falling. This arm reaches 2,160 derain epochs at **54,000**, so it should peak
**earlier than the control** and then decline.

**Stop when derain PSNR has declined at two consecutive checkpoints.** Report the
peak and its iteration.

## Note against misreading

`b0v3` at 90k has **2,400** derain epochs - *more* than DERAIN-ONLY had at its
27k peak - and still sits 1.9 dB below it. Epochs alone do not produce the
effect, so this arm is **not** an epoch experiment.

## Power

Unlike S3.3, this arm can return a finding at one seed. Against the +/-0.393
band, recovering even a **quarter** of the dilution effect (+0.466) is
resolvable; S3.3's +0.07 bar needed ~15 seeds.

---

## AMENDMENT - fixed 2026-09-02 02:25, at ZERO checkpoints on both arms

**Defect in the rule above:** it reads the arm at its **derain peak** (a maximum
over checkpoints) but the control at a **fixed** epoch-matched iteration.
`b0v3`'s derain rises *monotonically* to 90k (35.951 → 36.129, peak at the final
checkpoint), so the control is never read at its own best while the arm always
is. Two biases, both favouring the arm:

- **selection** — a maximum over a noisy series is a biased-high estimator
- **asymmetry** — the control is denied the same treatment, costing it ≈0.08 dB
  at the 69k read point relative to its own peak

**Corrected rule.** The primary comparison is at the **epoch-matched iteration**,
both sides read at a *fixed* point:

| primary read | arm | control |
|---|---|---|
| 46,000 ↔ 69,000 | W50 @46k | `b0v3` @69k |
| 60,000 ↔ 90,000 | W50 @60k | `b0v3` @90k |

The arm's **peak and its iteration are still reported**, as a secondary figure
and explicitly labelled as peak-selected. The bands apply to the **primary**
number. The stopping rule is unchanged.

**Why amending now is not a retreat.** Both arms had zero checkpoints when this
was written (verified programmatically; the script aborts otherwise), and the
change makes the criterion **harder** for the arm rather than easier. A retreat
softens a bar after seeing a result; this tightens one before any result exists.
Direction of the change is the test, and it is auditable from the timestamps.

**Open question the seed-1 arm will settle.** If `DERAIN-ONLY` seed 1 peaks at a
materially different iteration than seed 0's 27k, then "the peak" is itself a
seed-dependent quantity and any peak-based reading needs a window rather than a
point. That is a further reason the primary comparison is now fixed-iteration.

---

## AMENDMENT 2 — the ±0.393 band has no margin

Added 2026-09-02 02:28, **at zero checkpoints on both arms** (verified
programmatically before writing). This states a limitation and can only *widen*
the unresolved zone, so it makes claiming a result **harder**, never easier —
the same direction test that licensed Amendment 1.

### The problem

A sensitivity analysis across every threshold this project has set, inverting the
one-seed band to ask *how large would the true floor have to be to threaten this
result?*

| result | effect | needs E&#124;d&#124; | 3-task E&#124;d&#124; | ratio |
|---|---:|---:|---:|---:|
| dilution, epoch-matched 69k/23k | 1.864 | 0.759 | 0.160 | 4.7× |
| dilution, epoch-matched 81k/27k | 1.682 | 0.685 | 0.108 | 6.3× |
| W50 major-recovery band | 0.932 | 0.379 | 0.160 | 2.4× |
| **W50 resolvable band** | **0.393** | **0.160** | **0.160** | **1.0×** |
| S3.3 K11 original bar | 0.070 | 0.028 | 0.108 | 0.3× |

**The W50 resolvable band sits at exactly 1.0× — it *is* the 3-task floor, by
construction, because ±0.393 was derived from it.** It has **zero margin**. Every
other threshold in the project has at least 2.4×.

So any upward revision of the floor makes this band too narrow and W50's
"unresolved" zone wider than written.

### Why the floor might not apply

The floor was measured on **B0V3, equal task thirds**. W50 runs **8/4/4**.
Nothing establishes that seed variance is invariant to task proportion, and
W50 is the arm that changes exactly that. The most defensible available choice is
still the 3-task floor — W50 *is* a 3-task arm — but "most defensible available"
is not "verified".

### What is recorded, not fixed

The band **stays at ±0.393**. Changing it now would be picking a number to suit an
argument, with no measurement behind the new value either.

What changes is how a result near the boundary must be read:

> **A `DERAIN-W50` result between ±0.393 and ±0.60 must be reported as
> UNRESOLVED-OR-MARGINAL, not as resolved.** The band beneath it has no
> demonstrated margin, and the arm that would measure the correct floor — a W50
> seed pair — is not running.

Results comfortably above `+0.60`, or the two-sided failure of the
denoise+dehaze condition, are unaffected: they do not depend on the band's exact
position.

### What would settle it

A second seed of `DERAIN-W50`. Not scheduled. Until then this is the least
defended number in this pre-registration, and it is recorded as such **before any
result exists** rather than discovered at read time.

*For scale, and this is why the dilution result is not in the same position: our
measured floors vary ~2× across tasks (0.121 / 0.192 / 0.166) and ~2× across
windows. The 4.7–6.3× needed to threaten the dilution result exceeds any variation
measured on any axis. The 1.0× here does not.*
