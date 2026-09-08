# Capacity audit — what width has actually bought us, with and without distillation

Audited 2026-09-08 on devon. Every number below was re-derived from the run artefact that
owns it (checkpoint, `history.json`, `metrics.json`, or the re-score JSON named in the row).
Nothing is carried over from a summary. Teacher reference (`adair3d`, clean sets):
denoise 31.2534 / derain 38.6412 / dehaze 30.0719, **mean 33.322167**.

---

## VERDICT

**Q1 — Is the KD benefit +0.111 dB at w16 and +0.562 dB at w24?**
Both arithmetic results reproduce exactly (+0.1112 and +0.5617), but **both subtractions are
invalid**: the w16 one is same-regime and same-iteration but uses **B0V3 seed 1** as the control —
a run this project formally withdrew as a dehaze outlier on 2026-09-05 (commit `91bfe35`); the w24
one is **not iteration-matched** (KD @90k minus GT @63k) and its GT side is an orphaned cross-host
run that does *not* reproduce the completed w24 GT arm. Seed- and iteration-matched, the KD effect
is **+0.4931 dB at w16** and **+0.6133 dB at w24**.

**Q2 — Cross-seed SD of the MEAN GAP, and does +0.451 dB clear it?**
**SD = 0.1359 dB** for S11-W24-KD (3 seeds) and **0.2496 dB** for B0V3 GT-only (3 seeds);
**pooled 0.2009 dB (df=4)**. A four-cell difference-in-differences at n=1/cell has
SE = 2σ = **0.402 dB**, so the asserted +0.4504 dB DiD is **1.12 SE — not resolvable**.
The corrected DiD is **+0.1202 dB (0.30 SE)**, and on 3-seed means **+0.0622 dB**. **No.**

**Q3 — Is S11-W32 GT-only (−1.4547) genuinely worse than S11-W24 GT-only (−1.3663)?**
**No — the 0.0885 dB difference is 0.31 SE, deep inside noise.** And S11-W32 **did not finish**:
it stopped at **63,000 of 90,000** (deliberate KILL, 2026-09-02) and it is the **only arm in this
set with a documented training excursion** — `max_grad_norm` 208.96 and pre-clamp activation
**3,279** at iteration 27k (w24's worst was 7.81 / 403), with dehaze PSNR regressing 27.68 → 27.16
across it. It recovered by 42k, but it ends with a **3.5x higher clamp engagement rate** than w24
(1.42 % vs 0.40 %), i.e. it is still pressing the `affine_clamp` bound of 8.0 much harder.

**Q4 — Did S11-W32 use the same LR and batch size as S11-W24?**
**Yes, identical, and the LR was never retuned.** `diff configs/train/s11_w24.yaml
configs/train/s11_w32.yaml` returns exactly two hunks: a comment line and `width: 24 → 32`.
lr 1e-3, batch 16, accum 2, cosine 90k, warmup 3k are shared. **The w32 GT-only result is
therefore confounded with optimisation at an untuned LR, and — given the 27k excursion — cannot
be used to claim "capacity does not help".**

**Q5 — The recorded conclusion.** Found and quoted verbatim below. It rests on **GT-only arms
only** (its own text says so), and its 7.45M anchor is **B0V3 seed 1 — the comparator withdrawn
one day after the claim was written and never propagated into the PDF.**

### The single most important finding

The published comparison (`reports/all_models_vs_teacher.{txt,tex,pdf}`, regenerated
2026-09-07) still asserts the capacity-null using the **withdrawn** B0V3 seed-1 baseline.
`scripts/compare_all.py` **never reads `reports/arm_rescores.json`**, so the completed
90k S11-W24 GT-only arm and the fresh B0V3 seed0/seed2 re-scores — the exact evidence that
withdrew the claim in commit `91bfe35` (2026-09-05) — cannot reach the table. Against the
correct same-seed control the width effect at GT-only is **+0.4985 dB**, not +0.1167 dB.

---

## THE AUDITED TABLE

Gap = arm mean3 − 33.322167. "Regime" is per task, read from the snapshot `config.yaml`
inside the run directory (or the `config` dict inside the orphan checkpoint).

| arm | params | width | run dir / checkpoint | final iter | seed | eval regime (dn / dr / dh) | denoise | derain | dehaze | mean3 | **mean gap** | number from |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **B0V3** seed 1 (w16 GT) | 7,447,331 | 16 | `runs/b0v3/B0V3/B0V3_seed1_20260830_180851` | **90,000** | 1 | clean / **LEAKED** / **LEAKED** | 30.6492 | 35.5465 | 29.1672 | 31.7876 | **−1.5345** | re-score `clean_eval_rescore.json` |
| B0V3 seed 0 (w16 GT, superseded) | 7,447,331 | 16 | `runs/b0v3/B0V3/B0V3_seed0_20260830_141103` | **69,000** | 0 | clean / **LEAKED** / **LEAKED** | — | — | — | — | *not scored* | history only; no metrics.json |
| **B0V3** seed 0 fresh (w16 GT) | 7,447,331 | 16 | `runs/b0v3_s0_clean/B0V3/B0V3_seed0_20260903_121102` | **90,000** | 0 | clean / clean / clean | 30.5859 | 35.3277 | 28.3038 | 31.4058 | **−1.9164** | re-score `arm_rescores.json` |
| **B0V3** seed 2 (w16 GT) | 7,447,331 | 16 | `runs/b0v3_s2/B0V3/B0V3_seed2_20260903_024109` | **90,000** | 2 | clean / clean / clean | 30.5906 | 35.0375 | 28.3266 | 31.3182 | **−2.0039** | re-score `arm_rescores.json` |
| **B0V3-KD-FEAT** (w16 +KD) | 7,447,331 | 16 | `runs/b0v3_kd_feat/B0V3-KD-FEAT/B0V3-KD-FEAT_seed0_20260831_083259` | **90,000** | 0 | clean / **LEAKED** / **LEAKED** | 30.7937 | 35.1590 | 29.7439 | 31.8989 | **−1.4233** | re-score `clean_eval_rescore.json` |
| **S11-W24** GT-only (completed) | 16,632,387 | 24 | `runs/s11_w24_gt/S11-W24/S11-W24_seed0_20260904_163008` | **90,000** | 0 | clean / clean / clean | 30.7384 | 35.9275 | 29.0470 | 31.9043 | **−1.4179** | re-score `arm_rescores.json` |
| S11-W24 GT-only (orphan, the row the PDF uses) | 16,632,387 | 24 | **no run dir** — `/tmp/s11_w24.pth` | **63,000** | 0 (unverified) | clean / clean / clean | 30.7321 | 35.8964 | 29.2391 | 31.9559 | **−1.3663** | re-score `s11_test_eval.json` |
| **S11-W32** GT-only | 29,458,371 | 32 | **no run dir** — `/tmp/s11_w32.pth` | **63,000 of 90,000** | 0 (unverified) | clean / clean / clean | 30.7547 | 36.0817 | 28.7659 | 31.8674 | **−1.4547** | re-score `s11_test_eval.json` |
| **S11-W24-KD** seed 0 | 16,632,387 | 24 | `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017` | **90,000** | 0 | clean / clean / clean | 30.9588 | 36.2222 | 30.3717 | 32.5176 | **−0.8046** | re-score `arm_rescores.json` |
| **S11-W24-KD** seed 1 | 16,632,387 | 24 | `runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211` | **90,000** | 1 | clean / clean / clean | 30.9403 | 36.0584 | 29.8106 | 32.2698 | **−1.0524** | re-score `arm_rescores.json` |
| **S11-W24-KD** seed 2 | 16,632,387 | 24 | `runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533` | **90,000** | 2 | clean / clean / clean | 30.9365 | 36.1418 | 29.8130 | 32.2971 | **−1.0250** | re-score `arm_rescores.json` |
| *(context)* S11-W16-DEEP | 14,469,731 | 16 deep | `runs/s11_w16_deep/...` (90k) **and** `/tmp/s11_w16_deep.pth` (33k) | 90,000 / 33,000 | **no seed.txt** | clean / clean / clean | 30.3462 | 34.1539 | 28.7846 | 31.0949 | −2.2273 | re-score of the **33k** orphan, `s11_test_eval.json` |
| *(context)* B0V3-KD-FEAT-LN | 7,447,331 | 16 | `runs/b0v3_kd_feat_ln/...` | 90,000 | 0 | clean / clean / clean | 30.7563 | 35.1794 | 29.2777 | 31.7378 | −1.5844 | re-score `arm_rescores.json` |

Parameter counts were **counted from the checkpoints**, not taken from the plan:
7,447,331 / 16,632,387 / 29,458,371 / 14,469,731 all confirmed to the digit.

### (a) Where the checkpoints actually live

`runs/*/checkpoints/*.pth` finds nothing because there is no `checkpoints/` level. The layout is:

```
runs/<run_name>/<ARM-TAG>/<ARM-TAG>_seed<N>_<YYYYMMDD_HHMMSS>/{last.pth,best.pth,
        config.yaml, metrics.json, history.json, seed.txt, train.log, git_commit.txt}
```

so the glob that works is `runs/*/*/*/last.pth`. **S11-W32 has no run directory at all** — the only
surviving artefact is `/tmp/s11_w32.pth` (472 MB, mtime 2026-09-02 10:09), which fortunately
carries `iteration`, `config`, `history` (21 records) and both raw and EMA weights. The same is
true of the 63k S11-W24 orphan (`/tmp/s11_w24.pth`) and the 33k S11-W16-DEEP orphan. These live in
`/tmp` and **will not survive a reboot** — they are the sole evidence for three published rows.

### (f) Multi-seed coverage

| arm | seeds on disk | mean-gap sample SD | pop SD | range |
|---|---|---:|---:|---:|
| **S11-W24-KD** (w24 + KD) | **0, 1, 2** | **0.1359** | 0.1109 | 0.2478 |
| **B0V3** (w16 GT-only) | **0, 1, 2** | **0.2496** | 0.2038 | 0.4694 |
| S11-W24 GT-only | 0 only (plus a non-reproducing 63k orphan) | — | — | — |
| S11-W32 GT-only | 0 only | — | — | — |
| B0V3-KD-FEAT (w16 + KD) | 0 only | — | — | — |

**Pooled cross-seed SD of the mean gap = 0.2009 dB (df = 4).**

Per task:

| arm | denoise SD | derain SD | dehaze SD |
|---|---:|---:|---:|
| S11-W24-KD (3 seeds) | 0.0119 | 0.0819 | **0.3232** |
| B0V3 GT-only (3 seeds) | 0.0353 | 0.2553 | **0.4920** |

Dehaze carries essentially all of the seed variance in both arms.

---

## DETAIL

### 1. The +0.111 dB / +0.562 dB KD claims, traced to source

Every pairing that has been used anywhere in the repo:

| pairing | Δ mean3 | same eval regime? | same iteration? | same seed? |
|---|---:|---|---|---|
| w16: KD-FEAT s0 − **B0V3 seed 1** — *the "+0.111"* | **+0.1112** | yes (both clean re-score) | yes (both 90k) | **NO** (KD s0 vs GT s1) |
| w16: KD-FEAT s0 − B0V3 seed 0 (fresh) | **+0.4931** | yes | yes | **yes** |
| w16: KD-FEAT s0 − B0V3 3-seed mean | +0.3950 | yes | yes | n/a |
| w24: KD s0 @90k − **W24 GT orphan @63k** — *the "+0.562"* | **+0.5617** | yes (both clean) | **NO — 90k vs 63k** | nominally, but a different run |
| w24: KD s0 @90k − W24 GT s0 @90k | **+0.6133** | yes | **yes** | **yes** |
| w24: KD 3-seed mean − W24 GT s0 @90k | +0.4572 | yes | yes | n/a |

The `+0.111` figure is recorded in `reports/research_plan/SESSION_CONTEXT.md:459` and
`reports/research_plan/plan.md:53`. The `+0.562` figure is **not written down anywhere in the
repo** — it is reconstructible only as `32.5176 − 31.9559`, i.e. the 90k KD re-score minus the
63k orphan GT re-score.

**Why the w16 control is wrong.** `scripts/rescore_clean.py` hard-codes
`"B0V3": runs/b0v3/B0V3/B0V3_seed1_.../last.pth`. That checkpoint's dehaze is **29.1672**, sitting
**+0.86 dB above both seed 0 (28.3038) and seed 2 (28.3266)**. Commit `91bfe35` (2026-09-05)
states: *"it compared against `B0V3 seed1` — the run later identified as a dehaze outlier … and
formally withdrawn as a comparator. **A withdrawn outlier was still being used as a baseline after
its withdrawal.**"* It still is: `compare_all.py` reads only `clean_eval_rescore.json`, whose
`B0V3` row is that same seed-1 checkpoint.

**Why the w24 control is wrong.** `reports/s11_test_eval.json` was produced by
`scripts/s11_testeval_devon.py`, which scores three hard-coded paths `/tmp/s11_w{16_deep,24,32}.pth`.
Those are the S1.1 sweep checkpoints, halted 2026-09-01 "when qbits was taken" and later resumed
(`plan.md`: *"Halted 2026-09-01 at 15k/24k/24k when qbits was taken"*, *"the arms were resumed at
some point (`/tmp/s11_w{24,32}_resume.log`)"*). They stop at 33k / 63k / 63k. The completed 90k
S11-W24 GT arm is a **different, later run** (`runs/s11_w24_gt`, launched 2026-09-04).

### 2. Same-seed reproducibility — it holds in one case and fails in the other

I checked both same-seed pairs directly rather than trusting either claim.

* **B0V3 seed 0, two runs four days apart** (`b0v3/B0V3_seed0_20260830` vs
  `b0v3_s0_clean/B0V3_seed0_20260903`, 23 common validation points):
  **max |Δ denoise PSNR| = 0.000000000 dB, Δ loss = 0.000e+00 at every point.** Bitwise
  reproducible, exactly as `all_models_vs_teacher.tex` claims — even across the Aug-30 → Sep-3
  code change (the intervening `src/` diff adds only default-off options: `use_reparam_oriented`,
  `use_decoder_freq_mining`, `task_weights=None`).
  **Consequence: the seed-to-seed differences above are genuine cross-seed spread, not run noise.**

* **S11-W24 seed 0, orphan vs completed run** (21 common validation points):
  **they do not agree at any iteration.** The orphan is systematically higher —
  +0.078 dB mean3 at 15k, +0.183 at 30k, +0.161 at 45k, +0.142 at 60k, **+0.288 at 63k**
  (dehaze **+0.626**, derain +0.190, denoise +0.048).

The reconciliation is that determinism survives a clean restart on the same host but **not a
cross-host resume**. This matters directly: the published −1.3663 w24 GT-only row comes from the
non-reproducing branch, and the completed arm at the *same* iteration 63k reads mean3 31.5805,
0.288 dB lower.

### 3. S11-W32: did not finish, and was the only unstable arm

History recovered from inside `/tmp/s11_w32.pth` — 21 records, 3,000 … 63,000, **no record beyond
63,000**. `scripts/stop_at_63k.sh` states the intent in its own header: *"63,000 — the iteration
where S11-W24 and S11-W32 were stopped, so all three share an LR trajectory."*

| iter | w32 `max_grad_norm` | w32 `clamp_max_preclamp` | w24 `max_grad_norm` | w24 `clamp_max_preclamp` | w32 dehaze |
|---:|---:|---:|---:|---:|---:|
| 12,000 | 7.68 | 147.09 | 2.23 | 8.88 | 27.12 |
| 15,000 | 10.81 | 340.85 | 0.70 | 9.74 | 27.32 |
| 18,000 | 23.30 | 435.48 | 1.04 | 9.94 | 27.48 |
| 21,000 | 1.54 | 9.20 | 2.70 | 10.76 | 27.68 |
| 24,000 | 0.96 | 9.65 | 1.35 | 27.37 | 27.29 |
| **27,000** | **208.96** | **3,278.97** | 0.50 | 10.74 | **27.16** |
| 30,000 | 9.81 | 702.54 | 0.82 | 10.73 | 27.71 |
| 39,000 | 5.65 | 322.60 | 0.67 | 10.92 | 27.88 |
| 63,000 | 0.41 | 11.31 | 1.03 | 10.95 | 28.61 |

`nonfinite_skips` stayed at 0 throughout and the excursion did resolve — `plan.md` is right that it
was "a transient excursion, not a runaway". But two things it does not say:

1. **w32's terminal `clamp_engage_rate` is 1.42 %, against w24's 0.40 %** — 3.5x more clamping at
   the end of training, so the `affine_clamp` bound of 8.0 is materially more binding at width 32.
2. **The dehaze regression is co-located with the excursion** (27.68 → 27.29 → 27.16 across
   21k–27k). The "resolved LOSS on dehaze" that the KILL rests on is the one task whose curve
   moves during the instability.

Combined with Q4 (LR never retuned) this makes the w32 GT-only number unusable as evidence about
capacity: an under-trained (70 % of schedule) model at an untuned LR that visibly destabilised on
the task the conclusion is drawn from.

### 4. The w32-vs-w24 difference against the noise

| task | w24 @63k | w32 @63k | Δ |
|---|---:|---:|---:|
| denoise | 30.7321 | 30.7547 | +0.0225 |
| derain | 35.8964 | 36.0817 | +0.1853 |
| dehaze | 29.2391 | 28.7659 | **−0.4732** |
| **mean3** | 31.9559 | 31.8674 | **−0.0885** |

A single-draw difference has SE = σ·√2 = 0.284 dB with the pooled σ = 0.2009. **|Δ|/SE = 0.31.**
The dehaze −0.473 is likewise inside the *re-audited* dehaze floor: `reports/dehaze_floor_reaudit.json`
(2026-09-06) gives dehaze `single_draw_90k = 0.622`, `band95 = 1.301`. **S11-W32 is not measurably
worse than S11-W24.** This part of the existing record is correct and I confirm it.

### 5. The recorded capacity conclusion, verbatim

**`reports/all_models_vs_teacher.tex`, lines 165–173** (introduced by commit `bd39225`,
2026-09-04, "two-agent review applied … restated as capacity buys nothing measurable"):

> \item \textbf{Among GT-only arms, 7.45M matches 29.46M.} Every \emph{GT-only} arm from
> 7.45M to 29.46M lies within $0.168$\,dB, inside the $0.02$--$0.63$\,dB \emph{cross-seed}
> spread, so \textbf{no ranking between them is supportable}. What survives is the negative
> result that matters for deployment: \textbf{quadrupling capacity buys no measurable
> quality}. Distillation is a different matter --- S11-W24-KD clears every GT-only arm by
> $0.41$\,dB of mean gap.

**`reports/two_paper_plan.md` §B, "CORRECTION — 'capacity turns over' is NOT supported, and is
retracted"**:

> **What survives, and it is the claim that matters for deployment:** quadrupling capacity
> buys **no measurable quality**, so 7.45M is the right choice. That is a clean negative
> result; the ranking was never supportable.

**`reports/negative_results.md`, A8** — this one *does* carry the scope note:

> **Important scope note:** this sweep was **GT-only**. Capacity *with KD* was never tested
> here, and when it later was (w24 + KD), it produced the largest effect in the project.

**`reports/committee_review_2026-09-03.md:26`** (the strongest and now-superseded form):

> - **Capacity is dead** (S1.1 turns over at ~16M; w32 at 29.46M — larger than the teacher — is net worse).

**Was it based on GT-only arms only? Yes — and it is wrong on its own terms.** Three defects:

1. **The 0.168 dB range is the seed-1 artefact.** 0.168 = 31.9559 (w24 @63k) − 31.7876
   (B0V3 **seed 1**). Substitute the same-seed control and the GT-only width step is
   **+0.4985 dB**; against the B0V3 3-seed mean it is **+0.4004 dB**. Commit `91bfe35`
   (2026-09-05, one day *after* the caption was written) says exactly this:
   *"'Capacity buys nothing measurable without KD' is **WITHDRAWN**. At GT-only, width 24 beats
   width 16 by +0.498 dB mean."* **The withdrawal never reached the PDF, which was regenerated
   twice afterwards (`b244ad6`, `e0db863`) without picking it up**, because
   `scripts/compare_all.py` reads `clean_eval_rescore.json` and `s11_test_eval.json` but
   **never `arm_rescores.json`**.
2. **"Every GT-only arm from 7.45M to 29.46M lies within 0.168 dB" is contradicted by its own
   table.** S11-W16-DEEP is a GT-only arm at 14.47M in that same table at mean3 31.0949 —
   **0.861 dB** away, five times the quoted range. (It is a 33k checkpoint, so it should have been
   excluded from the claim, not silently kept in the table the claim summarises.) The same table
   also lists B0V3 seed 0 (31.400) and seed 2 (31.305), both GT-only at 7.45M, both outside 0.168.
3. **The "0.02–0.63 dB cross-seed spread" it is compared against is the per-task *range* of a
   different arm** (S11-W24-KD's three seeds: denoise 0.022 / derain 0.164 / dehaze 0.632), used as
   if it were a band on a *mean3* difference.

**What I would say instead, and can defend:** at GT-only, w16 → w24 (2.2x params) buys
**+0.40 to +0.50 dB mean**, roughly 2–2.5x the pooled cross-seed SD of 0.201 — a real but modest
effect. w24 → w32 (1.8x more) buys **−0.09 ± 0.28 dB — nothing**, from an arm that ran 70 % of its
schedule at an untuned LR after a gradient excursion. **The honest statement is that capacity
saturates somewhere between 16.6M and 29.5M, not that "quadrupling capacity buys nothing."**

### 6. Further source-disagreements found while auditing

* **The `.txt` table and the `.tex`/PDF disagree on the flagship row.** `all_models_vs_teacher.txt`
  gives S11-W24-KD 3-seed mean 30.945 / **36.143** / **30.006** / 32.365, gap **−0.957**; the
  `.tex` gives 30.945 / **36.141** / **29.998** / 32.362, gap **−0.960**. The `.txt` averages the
  three `metrics.json` in-training values; the `.tex` averages the three `arm_rescores.json`
  re-scores. Both are internally correct; they are simply **two different sources for the same row
  in two artefacts generated two minutes apart**. I trust the `.tex`/re-score version — it is
  final-weight, raw-weight, one scoring path for all three seeds.
* **`plan.md`'s consistency check "test-set numbers sit 0.10–0.15 dB below in-training" is false
  for dehaze.** For the w24 orphan @63k, re-score dehaze 29.2391 vs in-training 28.8537 —
  **+0.385 dB above**, opposite sign and 2.5x the stated magnitude. For the completed w24 GT arm
  the two agree to 0.007 dB. The EMA-vs-raw explanation offered there does not fit the data.
* **`train.seeds` in every snapshot `config.yaml` reads `[0]`**, including in the seed-1 and seed-2
  runs. It is not evidence of the seed. Only `seed.txt` and the run-directory name are.
  `runs/s11_w16_deep/...` has **no `seed.txt` at all**.
* **Duplicate row.** `all_models_vs_teacher.txt` lists "B0V3" and "S11 b0v3 7.45M GT-only" as two
  rows with identical numbers (30.649 / 35.547 / 29.167). They are the same seed-1 checkpoint
  scored once, entering the table through two different JSON files — it should not read as two
  independent data points.
* **Status column wrong on two rows.** `B0V3 seed0 (paired control)` and `B0V3 seed2 (control)` are
  marked `RUNNING @90k/90k`; both have `metrics.json` with `"iterations": 90000` and finished on
  2026-09-03.

### 7. Eval-regime classification, per task (the leak trap)

Confirmed from each run's own snapshot config, not from dates:

* **Leaked on derain + dehaze, clean on denoise:** `b0v3` (both seed dirs) and `b0v3_kd_feat`.
  Their `val_tasks` read `test/derain/demo`, `test/dehaze/demo`. Their `metrics.json` derain/dehaze
  are therefore **not usable**; the table uses `clean_eval_rescore.json` re-scores instead, which
  re-evaluate the same `last.pth` on `rain100L` / `sots_clean`. Correctly handled.
* **Clean on all three tasks:** `b0v3_s0_clean`, `b0v3_s2`, `s11_w24_gt`, `s11_w24_kd{,_s1,_s2}`,
  `s11_w16_deep`, and the `/tmp` orphans w24 / w32 / w16-deep (verified inside the checkpoint
  `config` dicts — the S1.1 configs were generated 2026-09-01, after the 2026-08-31 leak fix).
* The scoring path is stable across the two re-score files: `scripts/rescore_clean.py` has exactly
  **one commit** (`9ed2082`, 2026-08-31) and `data/test/dehaze/sots_clean/` has not been touched
  since 2026-08-05, so `clean_eval_rescore.json` (Aug 31) and `arm_rescores.json` (Sep 5–7) are
  mutually comparable.

### 8. One more thing the 2x2 in `91bfe35` gets wrong

That note certifies "all outside floor" using the **51k–69k floors** (denoise 0.066, derain 0.108,
**dehaze 0.203**). The dehaze floor was re-audited on 2026-09-06 (`reports/dehaze_floor_reaudit.json`,
commit `ba12ec2`, *"most of our own dehaze claims do not survive"*) to
**σ = 0.469, single-draw 0.622, band95 = 1.301**. Under the re-audited floor:

| effect (dehaze) | value | vs old floor 0.203 | vs re-audited 0.622 |
|---|---:|---|---|
| width, GT-only (w24 − w16 s0) | +0.743 | 3.7x — "outside" | **1.2x — inside the 95 % band** |
| KD at w16 | +1.440 | 7.1x | 2.3x (band95 1.301 — marginal) |
| KD at w24 | +1.325 | 6.5x | 2.1x (marginal) |

Dehaze supplies +0.248 of the +0.498 dB GT-only width effect, so **the width effect is only ~2.5x
the pooled cross-seed SD, and its largest single component no longer clears its own re-audited
floor.** It is still the best-supported capacity result we have, but it is not the "all three tasks
outside floor" result the note records.

---

## NUMBERS THAT COULD NOT BE VERIFIED

1. **The seed of S11-W32 and of the 63k S11-W24 orphan — UNVERIFIED.** No `seed.txt`, no run
   directory, no `train.log`. The checkpoint's `config.train.seeds` reads `[0]`, but that field
   reads `[0]` in the seed-1 and seed-2 runs too, so it is not evidence. Commit `9bd9274` asserts
   "same seed" for the S1.1 sweep; that is a plan statement, not an artefact.
2. **The host S11-W32 ran on — UNVERIFIED.** `plan.md` says the sweep was "halted 2026-09-01 …
   when qbits was taken" and later resumed, but no `env.txt`, `train.log` or `resumes.jsonl`
   survives for it, and `/tmp/s11_w{24,32}_resume.log` referenced in `plan.md` are gone. I did not
   go to qbits (outside this audit's access grant).
3. **The seed of S11-W16-DEEP — UNVERIFIED.** `runs/s11_w16_deep/S11-W16-DEEP/...` has no
   `seed.txt`; it is the only run directory in this set missing one.
4. **A w32 number at 90,000 iterations — DOES NOT EXIST.** The arm was stopped at 63,000. Any
   statement of the form "w32 at matched budget" is unavailable, and no w32 checkpoint beyond 63k
   exists anywhere I could find on devon.
5. **Any KD variant at w32 — DOES NOT EXIST.** Confirmed: no `s11_w32_kd` config, run, checkpoint
   or log. The capacity x distillation interaction is measured at exactly two widths, n=1 per cell
   except the w24+KD cell.
6. **A cross-seed SD for S11-W24 GT-only, S11-W32 GT-only, or B0V3-KD-FEAT — UNVERIFIED.** All are
   n=1. Every σ used in this document comes from the two arms that do have three seeds
   (S11-W24-KD, B0V3 GT-only) and is *transferred* to the single-seed arms. That transfer is an
   assumption, not a measurement.
7. **`+0.562 dB` as a recorded quantity — NOT FOUND IN THE REPO.** It reproduces arithmetically
   (32.5176 − 31.9559 = +0.5617) but appears in no file, commit message or report. The only
   `+0.562` in the tree is an unrelated dehaze figure in `reports/kd_lit_review/review.md:215`.
8. **Whether `runs/s11_w16_deep` (90k) was supposed to be stopped at 63k.** `scripts/stop_at_63k.sh`
   was written to stop it at 63,000; `/home/minura/w16d_stopper.log` exists but the run reached
   90,000. The two are inconsistent and I could not establish which was intended. It does not
   affect any conclusion here — the *published* w16-deep row uses the 33k orphan, not this run.
9. **The `0.02–0.63 dB` band quoted in the `.tex` caption** — I can reconstruct it as the per-task
   range of S11-W24-KD's three seeds, but the document does not say so, and I could not find a
   script or note that defines it. Treat the reconstruction as inference, not verification.

---

*Audit performed read-only. No training was started or stopped; both GPUs were idle throughout and
remain so. No existing file was modified. `pkill` was not used. Nothing was installed into any
conda environment (`/home/minura/venvs/sots-audit/bin/python`, which is a symlink to the
`adair-distill` interpreter, was used read-only for `json` and `torch.load(map_location="cpu")`).*
