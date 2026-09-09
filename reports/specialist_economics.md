# Specialist economics — do specialists generalise, and what does misrouting cost?

*Inference only, no training. Run 2026-09-09 on devon, alongside the two live arms
(S22-DR1T-W24, S21-DLW), which were not touched. Locked harness `src/eval/evaluate.py`
with `ADAIR_DEFAULT`. All numbers below were computed in this session from checkpoints
on disk; none are quoted from an earlier report except where explicitly marked as a
cross-check.*

---

## VERDICT

1. **Specialists generalise.** The derain specialist's advantage over the generalist does
   *not* collapse as rain angle departs from vertical — it **grows**, from +0.6/+1.2 dB on
   near-vertical rain to +3.5/+5.2 dB at 45°. Replicated across three independently trained
   specialists. The "it memorised 200 images" hypothesis is rejected.
2. **But misrouting costs 10.9–14.6 dB**, because a specialist fed the wrong degradation
   does *nothing*: it lands within ±0.7 dB of the untouched input on every off-task set.
3. **Break-even classifier accuracy is 90.9%** at matched width (w16 vs w16), and **97.7%**
   for the system we would actually ship (w24 generalist). The whole oracle prize is only
   **+1.15 dB**, against ~11 dB per mistake.
4. My own 9-statistic classifier, refit on these test images, reaches 77.1–93.1% — and its
   **derain recall is 69.0%**, the worst of the three, on the one task that has a deficit.
5. So the specialist-plus-classifier system **loses 0.44 dB (best case) to 2.55 dB (as shipped)**
   against the all-in-one. **Do not ship three specialists behind a degradation classifier.**
6. Strongest reason the specialist argument is wrong: **the deficit is derain-only** — the
   generalist is already 0.35 dB *ahead* of the teacher on dehaze and 0.30 dB behind on
   denoise — so specialisation buys almost nothing on two of three tasks while exposing all
   three to an ~11 dB routing cliff.

---

## 0. Provenance and method

**Teacher reproduction (the gate on everything below).** `weights_stable/models/adair3d.ckpt`
through this session's harness:

| | denoise | derain | dehaze |
|---|---:|---:|---:|
| measured here | 31.2534 | 38.6412 | 30.0719 |
| CLAUDE.md reference | 31.2534 | 38.6412 | 30.0719 |

Exact to 4 dp on all three. (denoise = mean over σ=15/25/50: 34.1166 / 31.4568 / 28.1869.)

**Second, independent check.** The three-seed multi-task control on clean `rain100L`
measured here: 36.2236 / 36.0589 / 36.1457 → **mean 36.1428, sample SD 0.0824**.
`reports/derain_arm_design.md` records mean 36.1428, SD 0.0824. Reproduced without
being consulted first.

**RAW vs EMA.** `Trainer.validate()` swaps EMA weights in (`trainer.py:652`, `:697`)
before calling the harness, so **every number any run reports is an EMA number**. I used
**EMA** throughout for comparability, and verified it: S11-W24-KD s0 EMA gives 33.7950 /
31.1575 / 27.9228 / 36.2236 / 30.4243, matching its own `history.json` to 4 dp. At 90k the
choice is immaterial (RAW differs by ≤0.05 dB; relative L1 between EMA and raw is 1.9e-4),
but it matters for the early-stopped `best.pth` checkpoints, where the gap reaches 0.12–0.16.

**Leak audit, per task, per run.** Every arm used below has
`val_tasks = {denoise: test/denoise/bsd68, derain: test/derain/rain100L, dehaze: test/dehaze/sots_clean}`
— all clean. The old `M-DEHAZE*` / `M-DERAIN*` arms instead set the **singular** `val_root:
test/{dehaze,derain}/demo`, i.e. they *were* trained against a leaked-regime validation set;
they are marked `(demo-val)` below and **re-scored here on the clean sets**, so their numbers
in this document are clean. Note the leak scanner in `scripts/` keys on `val_tasks` and
therefore reports these runs as clean — a false negative worth knowing about.

**Disjointness, verified rather than assumed:**

* `data/test/derain/rain100L` vs `data/Train/Derain`: **0 of 200** content hashes shared, on
  both inputs and targets — despite identical filenames (`rain-001.png` in both). A
  name-based check would have concluded the opposite.
* `data/test/dehaze/sots_clean` vs the dehaze training pool: **0 of 417** clear-source stems,
  0 hazy filenames shared.
* `data/test/dehaze/demo`: all 150 clear stems live in `Train/Dehaze/clear`, but **0 of its
  150 hazy files appear in `reports/dehaze_train_list.txt`**. So the demo set is genuinely
  held out by file; its inflation is a distribution effect (OTS-matched and easier), not
  literal train-on-test. That is a narrower claim than "carved from training data".
* Minor: `rain100L` has 100 targets but only **99 unique** — `rain-003` and `rain-004` share
  a clean image.

**Correction to the brief.** It says "only derain specialists exist … no denoise-only or
dehaze-only arm has ever been run." Scanning all 67 run configs on disk:

| training task set | runs |
|---|---:|
| denoise+derain+dehaze | 38 |
| **dehaze only** | **22** |
| **derain only** | **7** |
| unlabelled (early B0) | 7 |

**Dehaze-only specialists do exist** (22 of them, all w16 — `runs/1p5b/M-DEHAZE-*`,
`runs/demo_dehaze*`). They are older (2026-08-05 to 08-28) and all validated on the leaked
demo root, which is presumably why they were forgotten. **No denoise-only arm has ever been
run** — that part is correct, and it is the one genuinely missing row of the matrix.

---

## 1. EXPERIMENT A — do specialists generalise, or memorise 200 images?

### 1.1 What the angle sets actually are — read this before the numbers

`scripts/build_rain_angles.py` synthesises rain with `add_rain` (Himeth's
`scripts/distill/degradations.py`) onto the **Rain100L test targets**, at 0/22.5/45/67.5/90°.
Measured on all 100 images per set:

| set | mean\|rain\| | p99 | dominant streak | orientation coherence | corr(energy, luminance) | targets == rain100L |
|---|---:|---:|---:|---:|---:|---:|
| `rain100L` | 5.691 | 66.9 | 88.9° | 0.796 | −0.111 | — |
| `a0000` | 1.680 | 49.1 | 90.0° | 1.000 | −0.282 | 100/100 |
| `a0225` | 1.734 | 46.4 | 62.4° | 1.000 | −0.274 | 100/100 |
| `a0450` | 1.769 | 48.7 | 45.0° | 1.000 | −0.239 | 100/100 |
| `a0675` | 1.548 | 43.9 | 27.6° | 1.000 | −0.230 | 100/100 |
| `a0900` | 1.492 | 46.6 | 0.0° | 1.000 | −0.216 | 100/100 |

(90° = vertical streaks, 0° = horizontal. Coherence 1.000 = a single orientation.
Intermediate angles read a few degrees compressed toward 45° — a structure-tensor bias from
the pre-rotation anisotropic blur — but the sweep is monotone and spans the full 90°.)

**Three findings that constrain how these sets may be used:**

1. **`a0000` is NOT `rain100L`.** 0 of 20 inputs are byte-identical, and the rain layers
   differ in kind: `rain100L` carries **3.4× the rain energy** (5.691 vs 1.68) and a
   luminance correlation of −0.111 against the a-sets' −0.22/−0.28. That −0.28 is the
   screen-composite signature `add_rain_additive`'s own docstring documents as
   *out of Rain100L's distribution* (it quotes −0.466 vs −0.085 at its own block size).
   So `a0000` is a different rain **renderer**, not the native set with the angle held at 0.
2. **Consequently PSNR is not comparable across columns.** The do-nothing floor is 25.52 dB
   on `rain100L` and 29.4–30.4 dB on the a-sets: the synthetic rain is ~4 dB easier to start
   with. Only *differences between two models on the same set* are meaningful, and that is
   how every number below is read.
3. **The sweep is nonetheless valid as an angle experiment.** Within `a0000…a0900` the
   renderer, energy, clean targets and image content are held fixed and only the angle
   moves; the targets are pixel-identical to the `rain100L` targets (100/100), which are
   content-disjoint from training. So the experiment is not void — but it tests
   generalisation across **rain angle and renderer**, on the **same 100 scenes**. It does
   not test generalisation to new content. See §5.

### 1.2 The result

Specialist minus generalist, dB. Positive = specialist better. Read **down** each column.

**vs the w24 multi-task generalist (S11-W24-KD s0, 90k):**

| derain specialist | `rain100L` | 0° vert | 22.5° | 45° | 67.5° | 90° horz | a-mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| DERAIN-ONLY-KD w16, peak 45k | +0.939 | +0.771 | +0.391 | **+3.476** | +2.389 | +2.296 | +1.865 |
| DERAIN-ONLY w16 s0, peak 24k | +0.895 | +0.932 | +0.445 | **+3.767** | +2.595 | +2.437 | +2.035 |
| DERAIN-ONLY w16 s1, peak 27k | +0.866 | +0.913 | +0.332 | **+3.891** | +2.504 | +2.505 | +2.029 |
| DERAIN-ONLY w16 s1, final 90k | +0.111 | +0.345 | −0.507 | +3.787 | +1.504 | +1.971 | +1.420 |
| S22-DR1T-W24, 18k (live) | +1.109 | +1.082 | +0.874 | +2.680 | +2.793 | +2.673 | +2.021 |

**vs the width-matched w16 generalist (S11-W16-DEEP, 90k):**

| derain specialist | `rain100L` | 0° vert | 22.5° | 45° | 67.5° | 90° horz | a-mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| DERAIN-ONLY-KD w16, peak 45k | +1.449 | +1.178 | +0.646 | **+4.737** | +1.408 | +3.543 | +2.302 |
| DERAIN-ONLY w16 s0, peak 24k | +1.405 | +1.338 | +0.700 | **+5.028** | +1.614 | +3.683 | +2.473 |
| DERAIN-ONLY w16 s1, peak 27k | +1.375 | +1.319 | +0.587 | **+5.152** | +1.523 | +3.752 | +2.467 |
| S22-DR1T-W24 w24, 18k (live) | +1.619 | +1.489 | +1.129 | +3.941 | +1.813 | +3.919 | +2.458 |

**The pre-registered read resolves to "learning deraining."** The advantage is smallest at
the *native* orientation (+0.39/+0.65 at 22.5°, +0.77/+1.18 at vertical) and largest as far
from it as the sweep goes. It does not decay off-distribution; it strengthens. That is the
opposite of the memorisation signature.

The same conclusion in restoration-gain terms (PSNR over the do-nothing floor), which is the
only quantity comparable *across* sets:

| model | `rain100L` | 0° | 22.5° | 45° | 67.5° | 90° |
|---|---:|---:|---:|---:|---:|---:|
| identity (reference) | 0 | 0 | 0 | 0 | 0 | 0 |
| teacher AdaIR | 13.118 | 5.550 | 7.790 | 2.453 | 6.735 | 4.583 |
| generalist w24 | 10.700 | 7.467 | 8.287 | **1.608** | 5.681 | 4.871 |
| generalist w16 | 10.191 | 7.061 | 8.033 | **0.347** | 6.662 | 3.624 |
| specialist w16 (peak 45k) | 11.639 | 8.239 | 8.678 | **5.084** | 8.069 | 7.167 |
| specialist w24 (18k, live) | 11.809 | 8.550 | 9.161 | 4.289 | 8.474 | 7.543 |

The generalists **fall apart on 45° rain** — the w16 generalist recovers 0.35 dB, i.e. it is
within rounding of not restoring at all — while the specialists still recover 4.3–5.5 dB.
Off-axis rain is where the multi-task model's derain capability is thinnest.

**Robustness of this claim.** Three independently trained specialists (two GT-only seeds and
one KD arm, different iteration counts) give a-mean advantages of +2.035, +2.029 and +1.865 —
a spread of 0.17 dB across arms. The effect is 10–30× the derain reproducibility floor
(0.108–0.192 dB depending on window). It is not a single-checkpoint draw.

**Peak vs final — the checkpoints exist and I used them.** No intermediate checkpoints are
saved, but every run keeps `best.pth` alongside `last.pth`, and `best.pth` *is* the peak:

| specialist | peak | final | decay |
|---|---:|---:|---:|
| DERAIN-ONLY w16 s0 | 37.1190 (24k) | 36.9926 (39k) | −0.126 |
| DERAIN-ONLY w16 s1 | 37.0896 (27k) | 36.3348 (90k) | **−0.755** |
| DERAIN-ONLY-KD w16 | 37.1628 (45k) | 37.1200 (90k) | −0.043 |

This confirms the brief's "peaked at 27,000 and declined to 36.33 by 90k" exactly, for the
GT-only seed-1 arm. Note the KD arm barely decays — distillation appears to suppress the
late over-fitting, which is itself evidence *against* pure memorisation.

**Two caveats I will not bury.** (a) The teacher is *not* a ceiling on these sets: its a-mean
advantage over the w24 generalist is **−0.161 dB**, and at vertical it is 1.92 dB *behind*
the student. The a-sets are off-distribution for the teacher too, so "specialist beats
teacher on a-sets" would mean nothing and is not claimed. (b) Every model dips at 45°,
including the teacher — some of that column is a rendering artefact of bilinear rotation at
exactly 45°, not pure angle difficulty. The *ordering* at 45° is still informative; the
magnitude there should be treated as the weakest cell in the table.

---

## 2. EXPERIMENT B — the misrouting cost matrix

Every model on all three clean sets. `d-` columns are relative to the w24 generalist.

| model | denoise | derain | dehaze | d-denoise | d-derain | d-dehaze |
|---|---:|---:|---:|---:|---:|---:|
| **teacher adair3d** | 31.2534 | 38.6412 | 30.0719 | +0.295 | +2.418 | −0.352 |
| **GEN S11-W24-KD s0 90k** | 30.9584 | 36.2236 | 30.4243 | — | — | — |
| GEN S11-W24-KD s1 | 30.9398 | 36.0589 | 29.8023 | −0.019 | −0.165 | −0.622 |
| GEN S11-W24-KD s2 | 30.9366 | 36.1457 | 29.7927 | −0.022 | −0.078 | −0.632 |
| GEN S11-W24-GT s0 | 30.7383 | 35.9290 | 29.0398 | −0.220 | −0.295 | −1.385 |
| GEN S11-W16-DEEP 90k | 30.6448 | 35.7142 | 28.5024 | −0.314 | −0.509 | −1.922 |
| GEN B0V3 w16 s0 90k | 30.5877 | 35.3310 | 28.2815 | −0.371 | −0.893 | −2.143 |
| GEN DERAIN-W50 w16 90k | 30.5551 | 35.7884 | 28.4940 | −0.403 | −0.435 | −1.930 |
| GEN S21-DLW w24 18k (live) | 30.5066 | 34.6262 | 28.0576 | −0.452 | −1.597 | −2.367 |
| **SPEC DERAIN-ONLY-KD w16 peak45k** | 20.0516 | **37.1628** | 15.8863 | **−10.907** | +0.939 | **−14.538** |
| SPEC DERAIN-ONLY-KD w16 90k | 19.4564 | 37.1200 | 15.8807 | −11.502 | +0.896 | −14.544 |
| SPEC DERAIN-ONLY w16 s0 peak24k | 20.0071 | 37.1190 | 15.8822 | −10.951 | +0.895 | −14.542 |
| SPEC DERAIN-ONLY w16 s1 peak27k | 20.0586 | 37.0896 | 15.8875 | −10.900 | +0.866 | −14.537 |
| SPEC DERAIN-ONLY w16 s1 90k | 19.9714 | 36.3348 | 15.9018 | −10.987 | +0.111 | −14.522 |
| **SPEC S22-DR1T-W24 18k (live)** | 20.0358 | **37.3327** | 15.8979 | −10.923 | **+1.109** | −14.526 |
| SPEC M-DERAIN w16 (demo-val) | 19.9805 | 36.4476 | 15.8875 | −10.978 | +0.224 | −14.537 |
| SPEC M-DERAIN-KD w16 (demo-val) | 19.9804 | 36.6698 | 15.8914 | −10.978 | +0.446 | −14.533 |
| **SPEC M-DEHAZE-KD-FEAT w16 (demo-val)** | 19.3944 | 24.0076 | **29.9042** | −11.564 | −12.216 | −0.520 |
| SPEC M-DEHAZE-KD w16 (demo-val) | 19.3151 | 23.8879 | 29.3467 | −11.643 | −12.336 | −1.078 |
| SPEC M-DEHAZE w16 (demo-val) | 19.2345 | 23.7789 | 28.2529 | −11.724 | −12.445 | −2.171 |
| SPEC M-DEHAZE-ECA w16 (demo-val) | 19.0539 | 23.5067 | 27.8587 | −11.905 | −12.717 | −2.566 |
| **IDENTITY (do nothing)** | 20.1221 | 25.5234 | 15.8599 | −10.836 | −10.700 | −14.564 |

### 2.1 The diagonal — the benefit

**Width matters, and it flips the dehaze conclusion.** Against the **w24** generalist the
dehaze specialist *loses* (−0.520). Against a generalist of **its own width** it wins:

| task | w16 generalist | w16 specialist | benefit |
|---|---:|---:|---:|
| denoise | 30.6448 | *no arm exists* | — |
| derain | 35.7142 | 37.1628 | **+1.449** |
| dehaze | 28.5024 | 29.9042 | **+1.402** |

So at matched capacity, specialisation is worth ~**+1.4 dB** on both tasks where a specialist
exists. The apparent dehaze failure was a width artefact and should not be reported as
evidence against specialisation.

### 2.2 The off-diagonal — the cost

**A misrouted specialist does nothing.** Compare each off-diagonal entry to the identity row:

| specialist | on denoise | vs identity (20.1221) | on derain | vs identity (25.5234) | on dehaze | vs identity (15.8599) |
|---|---:|---:|---:|---:|---:|---:|
| derain (peak 45k) | 20.0516 | **−0.071** | — | — | 15.8863 | **+0.026** |
| derain (w24, 18k) | 20.0358 | −0.086 | — | — | 15.8979 | +0.038 |
| dehaze (KD-FEAT) | 19.3944 | −0.728 | 24.0076 | **−1.516** | — | — |

Every off-diagonal sits within 0.09 dB of "leave the image alone", except the dehaze
specialist, which actively *damages* rainy images by 1.52 dB. Specialists have not learned a
harmful transform for other degradations — they have learned nothing at all for them, which
for accounting purposes is the same thing.

The cost that matters is **relative to the generalist you gave up**:

| image is | generalist would score | wrong specialist scores (mean) | **cost of one misroute** |
|---|---:|---:|---:|
| denoise | 30.6448 | 19.7230 | **−10.92 dB** |
| derain | 35.7142 | 24.7655 | **−10.95 dB** |
| dehaze | 28.5024 | 15.8731 | **−12.63 dB** |

(w16 matched-width generalist; against the w24 generalist the costs are −11.24, −11.46, −14.55.)

---

## 3. Break-even

### 3.1 The one row that does not exist

There has never been a denoise-only arm. Its row is **stated as an assumption, chosen to
favour the specialist case**: diagonal = the *teacher's* denoise score 31.2534 (a ceiling no
student of ours has reached — the best generalist is 30.9584), off-diagonal = the identity
floor, which is empirically what the two real specialists do off-task. §3.4 shows the verdict
does not depend on this.

### 3.2 Matched width (w16 vs w16) — the clean comparison

Routing matrix, dB:

| specialist \ image is | denoise | derain | dehaze |
|---|---:|---:|---:|
| denoise-specialist *(assumed)* | *31.2534* | *25.5234* | *15.8599* |
| derain-specialist | 20.0516 | **37.1628** | 15.8863 |
| dehaze-specialist | 19.3944 | 24.0076 | **29.9042** |
| **GENERALIST** | 30.6448 | 35.7142 | 28.5024 |

**Oracle routing (a perfect classifier):** denoise +0.609, derain +1.449, dehaze +1.402 →
**mean +1.153 dB.** That is the entire prize, and it already includes the invented denoise
specialist.

**Break-even accuracy** (errors split evenly between the two wrong models):

| task | break-even accuracy |
|---|---:|
| denoise | 94.7% |
| derain | 88.3% |
| dehaze | 90.0% |
| **OVERALL** | **90.9%** |

### 3.3 The classifier, refit here rather than transferred

I refit the 9 statistics (3 channel means, 3 channel SDs, mean |dx|, mean |dy|, dark-channel
mean) on the actual test images — 728 of them: 204 denoise (BSD68 × σ15/25/50 through the
same dataset builder the models see), 100 derain, 424 dehaze.

Nearest-centroid leave-one-out, the protocol `reports/channel_routing.md` used:
**82.4% overall** — close to the 84.9% quoted there, so the transfer was fair.
Class-balanced (100 per class, 20 resamples): **77.1% ± 1.2%**. A stronger multinomial
logistic model at 10-fold CV reaches **93.1%** overall / 86.9% balanced.

Confusion, P(routed to | true), logistic — the best classifier I could build:

| true \ routed to | denoise | derain | dehaze |
|---|---:|---:|---:|
| denoise | **0.9265** | 0.0588 | 0.0147 |
| **derain** | 0.1800 | **0.6900** | 0.1300 |
| dehaze | 0.0024 | 0.0071 | **0.9906** |

**Derain is the hardest class to detect, in every classifier I tried** (0.650 nearest-centroid,
0.690 logistic) — and it is the only task with a real interference deficit. That coincidence
is what kills the design.

### 3.4 Expected quality of the deployed system

Matched width (w16), using the measured confusion matrices:

| classifier | denoise | derain | dehaze | **overall** |
|---|---:|---:|---:|---:|
| nearest-centroid, balanced (77.1%) | −2.038 | −2.832 | −0.140 | **−1.670 dB** |
| nearest-centroid, natural (82.4%) | −1.885 | −2.913 | −0.185 | **−1.661 dB** |
| logistic (93.1%) | −0.225 | **−2.357** | **+1.269** | **−0.437 dB** |

As shipped (w24 generalist, best specialists on disk): oracle prize collapses to **+0.295 dB**,
break-even rises to **97.7%**, and the measured systems lose **−1.313 to −2.548 dB**.

Note the logistic row: dehaze *gains* +1.27 dB because it is detected at 99.1% recall, and
denoise is nearly free at −0.22. **The whole loss is the derain row**, at 69% recall.

**Sensitivity to the invented denoise specialist** (matched width):

| assumption | oracle gain | break-even |
|---|---:|---:|
| diagonal = generalist, off-diag = identity | +0.950 | 92.4% |
| diagonal = teacher, off-diag = identity *(used above)* | +1.153 | 90.9% |
| diagonal = teacher **+1.0 dB**, off-diag = identity | +1.486 | 88.6% |
| diagonal = teacher, off-diag **as good as the generalist** (absurd) | +1.153 | 87.0% |

Break-even stays in 87–92% across the whole range, and the best measured classifier gives
69% on derain. **The conclusion is insensitive to the missing row.**

### 3.5 The derain row alone — no assumptions anywhere

| generalist | specialist | benefit if right | cost if wrong | break-even derain recall | measured |
|---|---|---:|---:|---:|---:|
| w16 | DERAIN-ONLY-KD w16 | +1.449 | −10.949 | **88.3%** | 69.0% |
| w16 | S22-DR1T-W24 (18k) | +1.619 | −10.949 | **87.1%** | 69.0% |
| w24 | DERAIN-ONLY-KD w16 | +0.939 | −11.458 | **92.4%** | 69.0% |
| w24 | S22-DR1T-W24 (18k) | +1.109 | −11.458 | **91.2%** | 69.0% |

**You need 87–92% recall on rain and you have 69%.** The gap is ~20 points, not 2.

---

## 4. WHAT THIS MEANS FOR THE THESIS

**Keep the interference claim — it is now much better supported.** At matched width the
specialist beats the generalist by +1.449 dB on derain with **less than half the parameters
of the w24 generalist** (7,447,331 vs 16,632,387), and the advantage survives a 90° rain-angle
sweep and a change of rain renderer. Task interference, not capacity, is the right diagnosis.
The angle sweep is a genuinely novel measurement — no all-in-one paper reports one — and it
answers the obvious referee objection about 200 training images.

**Drop the three-specialist deployment argument.** The economics do not work, and now we can
say why with numbers instead of hand-waving:

* the prize is small — **+1.15 dB with a perfect classifier**, and only +0.30 dB against the
  w24 model we would actually ship;
* the penalty is ~**11 dB per misroute**, because a misrouted specialist is worth nothing;
* the asymmetry demands **90.9% accuracy** and trivial input statistics deliver 77–93%
  overall but **69% on rain**;
* and the deficit is derain-specific anyway — the generalist is already **+0.35 dB ahead of
  the teacher on dehaze** and only 0.30 dB behind on denoise. There is nothing to win on two
  of three tasks.

**The storage argument was also overstated in the brief.** Three w16 specialists are
22.3 M parameters against the w24 generalist's 16.6 M — **1.34×, not 3×**. (Three *w24*
specialists would be 3.0×.) That makes the design cheaper than assumed, and it still loses.

**What to do instead.** The measurement points somewhere specific: the routing decision is
cheap and mostly accurate, and the failure is entirely the ~11 dB cliff behind a wrong
decision. Two directions keep the interference win without the cliff, and neither needs new
storage:

1. **Condition the single generalist on the predicted degradation** rather than switching
   models. A wrong label then costs whatever a mis-conditioned generalist costs — bounded
   well below 11 dB, because the shared weights still do the work. `b0v2_kd_feat_cond`
   already exists as a starting point.
2. **Route with a fallback**: use a specialist only when the classifier is confident, else
   the generalist. Because dehaze and denoise are detected at 93–99% and rain at 69%, a
   confidence gate would capture most of the dehaze/denoise gain and simply decline to
   specialise on the ambiguous rain images.

I have **not** measured either — they are training experiments, and this brief was
inference-only. Flagging them as the next arm, not as a result. Given this project's record
with "measure a mechanism, install it in the student", option 1 should be treated as a
hypothesis with a pre-registered bar, not a plan.

---

## 5. WHAT I COULD NOT VERIFY

* **Content generalisation is untested.** The a-sets reuse the same 100 Rain100L scenes as
  `rain100L`. I showed the specialist survives a change of rain *angle* and rain *renderer*;
  I did **not** show it survives new image content. A specialist that memorised the 200
  RainTrainL scenes would still be caught by this design only if the memorisation were
  rain-specific rather than content-specific. **The memorisation hypothesis is rejected for
  rain appearance, not for scene content.** Building an angle sweep on non-Rain100L clean
  images would close this, and is cheap.
* **No denoise-only specialist exists.** Its entire row is assumed. §3.4 shows the verdict is
  robust across a wide range of assumptions, but the row is not measured and is printed in
  italics everywhere it appears.
* **The dehaze specialists are not iteration- or era-matched.** They are w16 arms from
  2026-08-05/08-28, selected on the leaked demo root. Their *scores here* are clean (I
  re-scored them on `sots_clean`, verified disjoint), but their *training stopped* on a
  leaked signal, so they may be under- or over-trained relative to a fair specialist. The
  +1.402 dB matched-width dehaze benefit should be treated as indicative, not final.
* **S22-DR1T-W24 is a live run at 18,000 iterations**, snapshotted mid-training. Its numbers
  will change. Nothing in the verdict rests on it — the completed w16 specialists carry the
  argument, and S22 only strengthens it.
* **No reproducibility floor exists for the a-sets.** The floors in CLAUDE.md were measured
  on `rain100L`. I lean on three-arm replication (spread 0.17 dB on the a-mean) instead of a
  measured floor. The 45° column in particular carries a rendering artefact of unknown size.
* **The 84.9% figure could not be reproduced exactly**, only corroborated: I get 82.4% with
  the same nearest-centroid LOO protocol on these test sets. The original was computed on a
  different image population (`reports/channel_routing.md` §3.3), which I did not reconstruct.
* **`build_rain_angles.py` seeds from Python's `hash()` of a string**, which is randomised
  per process unless `PYTHONHASHSEED` is set — so its docstring's claim of a stable,
  order-independent seed is wrong and the sets are **not** regenerable bit-for-bit. It does
  not affect this analysis (I used the files on disk, and all models saw identical inputs),
  but the sets should be treated as fixed artefacts, not as a reproducible recipe.
* **Latency and device-memory claims are quoted from the brief, not measured here.** The
  "1× latency, 1× device memory, 98–101 MB QNN-dominated peak" argument for specialists is
  outside this document's scope; I neither confirmed nor challenged it. Note that it assumes
  one degradation per session — a stream with mixed degradations would force model swaps,
  whose cost is unmeasured.

---

### Artefacts

Scripts (copied to `scripts/spec_diag/`): `spec_probe.py`, `spec_scan_arms.py`,
`spec_matrix.py`, `spec_matrix2.py`, `spec_identity.py`, `spec_diag2.py`, `spec_analyze.py`,
`spec_breakeven.py`, `spec_angle.py`.
Raw results: `/tmp/spec_matrix_results.json`, `/tmp/spec_identity.json`, `/tmp/spec_diag2.json`.
