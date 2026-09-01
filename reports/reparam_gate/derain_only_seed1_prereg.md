# PRE-REGISTRATION — DERAIN-ONLY-W16 seed 1

Written 2026-09-02, **before the first checkpoint** (history.json had 0 entries at
the time of writing; timestamps are auditable against the run directory).

This arm is a **pure replicate** of `runs/derain_only/.../DERAIN-ONLY-W16_seed0_20260901_133425`.
Configs are byte-identical apart from the seed (verified: parsed YAML with `seed`
popped diffs empty; `seed.txt` reads 0 and 1). It is *not* a new experiment and
must not be read as one.

## Why it exists

Every dilution figure in this project rests on **one seed** of the single-task
side: `+1.864 dB` (b0v3 @69k vs seed 0 @23k) and `+1.682 dB` (ctrl_live @81k vs
seed 0 @27k). Neither has a floor for the single-task regime, because no second
seed existed. This arm supplies it.

## What it establishes, and the rule for each

### 1 · A seed floor for the single-task derain regime

`E|d| = mean |seed0 − seed1|` on clean rain100L derain, computed **per matched
iteration** over a stated window, never pooled across windows. The existing
floors (3k–18k → 0.192, 21k–33k → 0.160, 51k–69k → 0.108) were measured on
**3-task B0V3 arms** and there is no reason they transfer to a single-task arm —
that assumption has been load-bearing and untested all night.

**Reporting rule:** the dilution deltas are re-stated with this floor attached, in
the window they are read in. If `E|d|` for the single-task regime materially
exceeds the 3-task floors, **the dilution result weakens** and that must be
reported as readily as if it strengthened.

### 2 · Whether "the peak" is a property of the arm or of the seed

Seed 0 peaked at **it 27,000** (derain 37.135) and declined thereafter. Both
`DERAIN-W50`'s original reading rule and the recorded `+1.682` used a
peak-selected value from a single trajectory.

**Pre-registered test, fixed now:**

> If `|peak_iter(seed0) − peak_iter(seed1)| > 3000` (one checkpoint interval),
> **"read at peak" is a seed-dependent quantity** and any peak-based reading in
> this project must be replaced by a fixed-iteration reading or a stated window.
> If it is ≤ 3000, peak-reading is stable at this granularity and may stand.

This is the same defect class as the single-draw noise floor: an estimator whose
own variability was never checked. It is checkable here as a by-product and is
recorded as the open question this arm settles.

### 3 · A peak-height floor

`|peak_psnr(seed0) − peak_psnr(seed1)|` bounds how much of seed 0's 37.135 is
seed rather than signal.

## What this arm does NOT do

- It does not test any intervention. There is nothing to succeed or fail.
- It does not re-decide the dilution result. It attaches a floor to a number
  already recorded; the number does not change.
- It is not a 3-task arm and its `psnr` mean is a three-task eval on a one-task
  model — expected, not a regression.

## Stopping

Run to 90k or until derain declines at two consecutive checkpoints, whichever is
first — matching seed 0's treatment so the pair stays comparable. Seed 0 was
stopped at 39k, so **comparisons use iterations ≤ 39,000 on both sides.**

## Known defect inherited from seed 0

`best.pth` selects on `metrics["psnr"]`, the **three-task mean**, which for a
single-task arm is dominated by tasks it never trains. Seed 0's `best.pth` is at
24k, not its 27k derain peak. **Read both seeds from `history.json`, not from
`best.pth`**, or the comparison inherits a selection artefact on both sides.
