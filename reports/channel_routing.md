# Is MDTA's channel routing load-bearing, and is our SCA the limitation?

Causal ablation of AdaIR's MDTA attention on `weights_stable/models/adair3d.ckpt`,
plus structural measurements of the teacher's attention matrices and the student's
SCA vectors. Run 2026-09-08/09 on devon. All numbers below were produced by the
locked `src/eval/evaluate.py` harness on full, leak-free sets
(`bsd68` n=68 x3 sigmas, `rain100L` n=100, `sots_clean` n=424 — no subsampling
anywhere in the ablation).

---

## VERDICT

1. **Routing is load-bearing and the hypothesis is CONFIRMED**, by ~30x its
   pre-registered bar. Replacing MDTA's attention with the *best possible*
   diagonal gate — identity routing with the true per-channel output magnitudes
   handed to it for free — costs the teacher **15.15 dB on derain**
   (38.641 -> 23.489), 12.80 on denoise, 7.17 on dehaze.
2. The single number that establishes it: the diagonal-gate output direction has
   **median cosine 0.065** with what MDTA actually emits. A C-vector gate is
   ~94% orthogonal to the operation it would be replacing.
3. The routing is **task-conditional and almost entirely static**: one fixed
   C x C matrix per task, zero content dependence, recovers **71.6%** of the
   derain loss (34.333); the **wrong** task's matrix scores **22.002**, *below*
   the no-routing floor. A single task-agnostic matrix recovers only 21.5%.
4. **Build**: a 3-way task-gated static 1x1 mixing conv, at the half- and
   full-resolution *decoder* stages (not the bottleneck). Costs ~7k parameters
   per site and **zero new ONNX op types**. Do **not** build softmax attention.
5. **Caveat that belongs in the verdict**: this is an inference-time ablation of
   a network *trained with* routing. It proves the mechanism exists, is
   task-specific and is architecturally placeable. It does **not** predict how
   many dB adding it to the student buys — that needs the arm.

---

## 0. Methodology — why the pre-registered conditions had to be repaired

The pre-registered plan named four conditions. Two of them turned out to be
degenerate or misleading, and saying so is load-bearing for reading the table.

**(a) "diagonal-only, renormalise each row to sum to 1" IS the identity matrix.**
MDTA's A is row-stochastic (softmax over `dim=-1`). Keeping only `diag(A)` and
renormalising the row to sum 1 leaves exactly `1.0` on the diagonal. Proven
algebraically and confirmed numerically (`routing_smoke.py`: max deviation from I
= `0.000e+00`) and end-to-end: `diag_renorm` and `identity` produce **byte-identical
PSNR on all five splits** (5.8509 / 5.9469 / 6.1158 / 5.8309 / 4.5983). They are
one condition, not two. A corollary worth stating: *MDTA's attention matrix cannot
scale channels at all* — its rows always sum to 1 — so 100% of its content
dependence is routing.

**(b) Row-mass preservation is NOT magnitude preservation.** This is the FMoM trap
(gates->1.0 = -20.236 dB vs gates->own-mean = -0.654 dB) repeating in a new
disguise. Every pre-registered condition preserves each row's mass, yet the
measured norm of the attention output `||A'v|| / ||Av||` was:

| condition | row mass preserved | actual output norm ratio (median over 44 modules) |
|---|---|---|
| identity / diag_renorm | yes | **8.66x too large** (max 61x) |
| diag_scaled | yes (total mass) | **9.37x too large** |
| row_mean | yes | **0.43x — 2.3x too small** |
| shuffle | yes | 0.74x |

The reason: A is close to uniform, so `A@v` is close to a channel-*mean*, which
for decorrelated channels is ~sqrt(C) smaller than any single `v_i`. So the naive
conditions measure a scale shock (identity: **-32.8 dB** on derain), exactly the
error the FMoM precedent warned about.

**(c) The repair.** Every surrogate output is rescaled, per output channel, to the
norm the unmodified attention would have produced:

```
o_f = A @ v ;  o_m = A' @ v ;  out = o_m * ||o_f[i,:]|| / ||o_m[i,:]||
```

This preserves the pathway's magnitude *exactly* and changes only the **direction** —
which mixture of channels each output channel receives. These are the `_nm`
conditions and they are the ones to read. `identity_nm` is a *strictly better than
SCA* diagonal gate: it has no routing but is handed oracle per-channel gains.
(`diag_scaled_nm` is algebraically the same thing — the diagonal scale cancels
under per-row norm matching — and reproduces it to 4 decimal places, 21.5122 on
every split. Kept as an executed consistency check.)

**Patch faithfulness.** `Attention.forward` is monkeypatched, not reimplemented in
place: in `full` mode the patched teacher's output is **bit-exact** against the
unpatched teacher (`max|diff| = 0.0`), and `full` reproduces the project's
reference teacher numbers to 4 decimals — **31.2534 / 38.6412 / 30.0719**,
identical to the 2026-09-03 values in CLAUDE.md. Nothing downstream is trusted
without that.

---

## 1. The ablation table

44 MDTA modules patched (all of them), teacher frozen, full clean sets.
`d_*` = delta vs `full`. `cos` = median over modules of the cosine between the
true and surrogate attention-output direction (the quantity the ablation destroys);
for the non-magnitude-matched rows the same column is instead the norm ratio, and
is flagged.

### 1a. Magnitude-matched (the real experiment)

| condition | what it preserves | denoise | derain | dehaze | mean | d_den | d_der | d_deh | cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **full** | — (baseline) | **31.2534** | **38.6412** | **30.0719** | **33.3222** | — | — | — | 1.000 |
| `static_task_nm` | per-task mean A, no content dep., oracle task label | 29.9074 | 34.3330 | 28.1493 | 30.7966 | -1.346 | **-4.308** | -1.923 | 0.859 |
| `static_glob_nm` | one dataset-mean A for all tasks | 24.6575 | 26.7395 | 22.2019 | 24.5330 | -6.596 | -11.902 | -7.870 | 0.806 |
| `row_mean_nm` | uniform mixing (all selectivity gone) | 19.3917 | 23.7910 | 25.0220 | 22.7349 | -11.862 | -14.850 | -5.050 | 0.556 |
| `shuffle_nm` | exact entry distribution, wrong pairing | 18.8485 | 23.5355 | 24.6620 | 22.3487 | -12.405 | -15.106 | -5.410 | 0.475 |
| **`identity_nm`** | **no mixing; oracle per-channel gains — THE SCA CONDITION** | **18.4535** | **23.4886** | **22.8985** | **21.6135** | **-12.800** | **-15.153** | **-7.173** | **0.065** |
| `diag_scaled_nm` | = identity_nm (executed check) | 18.4535 | 23.4886 | 22.8985 | 21.6135 | -12.800 | -15.153 | -7.173 | 0.065 |
| `static_wrong_nm` | per-task mean A of the **WRONG** task | 17.7197 | 22.0017 | 19.9977 | 19.9064 | -13.534 | -16.639 | -10.074 | 0.715 |

`static_*` rows above use mean matrices estimated from **24 TRAINING images per
task** (`data/Train/...`), so they cannot be accused of having seen the test
images they are scored on. A test-image-derived version was also run and agrees
closely (derain 34.643 vs 34.333; denoise_s15 33.34 vs 33.01) — the estimator is
not the story.

### 1b. Not magnitude-matched — reported to show the scale shock, not to be read as structure

| condition | denoise | derain | dehaze | norm ratio |
|---|---:|---:|---:|---:|
| `identity` (= `diag_renorm`) | 5.9712 | 5.8309 | 4.5983 | 8.66x |
| `diag_scaled` | 11.4520 | 10.5192 | 6.8083 | 9.37x |
| `row_mean` | 18.5581 | 23.7184 | 23.9291 | 0.43x |
| `shuffle` | 18.5433 | 23.6603 | 23.0936 | 0.74x |
| `static_glob` | 18.1136 | 25.8279 | 16.6737 | 0.73x |
| `static_task` | 27.9214 | 31.8303 | 27.6547 | 0.88x |

Reading `identity`'s -32.8 dB on derain as "routing is worth 33 dB" would be the
same mistake as the -20.236 dB FMoM number. The honest figure is **-15.15 dB**.

### 1c. Supplementary: the frequency block's cross-attention

`cca_identity` leaves all 44 MDTA modules untouched and sets the FreModule
`Chanel_Cross_Attention` matrices (9 modules) to I:

| condition | denoise | derain | dehaze |
|---|---:|---:|---:|
| `cca_identity` | 31.1876 (-0.066) | 38.2226 (**-0.419**) | 29.9081 (-0.164) |

The entire cross-attention inside AdaIR's frequency machinery is worth 0.42 dB on
derain, against MDTA routing's 15.15 dB — a factor of 36. **Consistent with
Himeth's independent AFLB result (-0.289 on derain)**; it does not contradict it,
and it is a different measurement (his ablates the whole AFLB, this ablates only
the cross-attention routing inside it).

### 1d. Decision rule

Pre-registered: *diagonal-only costing >0.5 dB on derain => routing is
load-bearing => hypothesis CONFIRMED.* Measured: **15.153 dB**, 30x the bar,
with magnitude held exactly constant. Confirmed.

---

## 2. Stage-wise ablation — the double dissociation

The whole-network conditions patch 44 sites at once, so a large drop could in
principle be 44 small compounding insults to a brittle frozen network. This
ablates `identity_nm` at **one stage at a time**, leaving every other module
untouched. Scored on `rain100L` (n=100, full) and `bsd68` sigma=25 (n=68, full);
dehaze omitted here for wall-clock only.

| stage ablated | #modules | denoise_s25 | d | derain | d |
|---|---:|---:|---:|---:|---:|
| — (baseline) | — | 31.4568 | — | 38.6412 | — |
| `encoder_level1` (full res, 48ch) | 4 | **17.8368** | **-13.620** | 31.9802 | -6.661 |
| `encoder_level2` (1/2, 96ch) | 6 | 31.3478 | -0.109 | 37.7389 | -0.902 |
| `encoder_level3` (1/4, 192ch) | 6 | 31.4021 | -0.055 | 38.1985 | -0.443 |
| `latent` (1/8, 384ch) | 8 | 31.4553 | **-0.002** | 38.4749 | **-0.166** |
| `decoder_level3` (1/4, 192ch) | 6 | 31.3135 | -0.143 | 35.6829 | -2.958 |
| `decoder_level2` (1/2, 96ch) | 6 | 31.1333 | **-0.323** | **25.1483** | **-13.493** |
| `decoder_level1` (full res, 96ch) | 4 | 24.5236 | -6.933 | 30.5564 | -8.085 |
| `refinement` (full res, 96ch) | 4 | 30.8347 | -0.622 | 33.7371 | -4.904 |

Two things this rules out and one it establishes:

* **Not brittleness.** The identical perturbation at `latent` costs derain 0.166 dB
  and denoise 0.002 dB. Deep, wide, "semantic" attention with 8 heads and 384
  channels — the place everyone would put a routing block — is essentially free.
* **Not a uniform sensitivity.** `decoder_level2` costs derain **13.493** and
  denoise **0.323**, a ratio of **42x**; `encoder_level1` costs denoise **13.620**
  and derain 6.661. The ordering flips between the two stages: a genuine double
  dissociation, from one manipulation applied identically.
* **Establishes**: the teacher's channel routing is *specialised per degradation
  and localised per stage*. Denoise routing lives at the full-resolution encoder;
  derain routing lives at the half-resolution decoder. That is the "different
  channel subspaces for different degradations" claim, measured causally.

---

## 3. Structural measurements

N = 119 images (denoise 39 = 13 each at sigma 15/25/50, derain 40, dehaze 40),
deterministic even-stride sampling over the sorted clean sets, real degradations.
Full per-module table in `reports/routing_diag/routing_struct.json`.

### 3.1 Off-diagonal mass — the hypothesis is not dead on structural grounds

| quantity | mean over 44 MDTA modules | range |
|---|---:|---|
| off-diagonal mass `1 - mean_i A_ii` | **0.9811** | 0.9784 – 0.9899 |
| uniform reference `1 - 1/C` | 0.9792 (C=48) / 0.9896 (C=96) | — |
| off-diagonal share of Frobenius energy | 0.979 – 0.990 | — |
| learned `temperature` (per module mean) | 0.718 | 0.392 – 1.199 |

MDTA is **not** a diagonal operator hiding behind a matmul: 98% of every row's
mass sits off the diagonal, essentially exactly the uniform value. The diagonal
is not privileged at all. (The learned temperature is below 1 everywhere, which is
*why* A sits near uniform: q,k are L2-normalised so the logits live in
`[-T, +T]`.) Nothing here kills the hypothesis, and the ablation agrees.

### 3.2 Effective rank

| quantity | mean | range |
|---|---:|---|
| participation ratio of A's singular values | **2.31** (of C=48 or 96) | 1.77 – 3.34 |
| singular values to reach 90% of A's energy | 1.24 | 1.0 – 1.95 |
| participation ratio of `A - uniform` | **5.03** | 3.01 – 7.13 |
| singular values to 90% of `A - uniform`'s energy | 2.32 | 1.29 – 3.35 |
| relative deviation from uniform, `||A-U||/||U||` | 0.292 | 0.165 – 0.483 |

A is **near rank-1 plus a rank-3-to-7 correction**. Read carefully, though: the
rank-1 part is the *uniform* matrix, which is a broadcast (every output channel
gets the same channel-mean), **not** a per-channel gate. That distinction is
measured, not argued: `row_mean_nm` — exactly the rank-1 uniform operator, with
magnitudes matched — scores 23.791 on derain while the diagonal `identity_nm`
scores 23.489. Both are ~15 dB below `full`, and the low-rank correction, worth
under 30% of A's Frobenius norm, carries essentially the whole 15 dB.

### 3.3 Task-conditional structure, with the adversarial control

Separability = trace-Fisher ratio `R` (between/within scatter, per d.o.f.) with a
200-draw label-permutation null, plus leave-one-out nearest-centroid accuracy
(chance = 0.333). Features are compressed by a centred economy SVD first, which is
*lossless* for both scatter traces and all pairwise distances, so the numbers are
not inflated by dimensionality. **Adversarial control**: every "resid" column is
computed after linearly regressing out 9 trivial per-image INPUT statistics — 3
channel means, 3 channel std devs, mean |dx|, mean |dy|, and the dark-channel mean.

| feature | R raw | LOO raw | R after removing input stats | LOO after | p (perm) |
|---|---:|---:|---:|---:|---:|
| **trivial input statistics** (9 dims) | 80.5 | **0.849** | — | — | 0.005 |
| teacher MDTA A (mean of 44 modules) | 99.1 | 0.973 | **7.29** | **0.599** | 0.005 (all 44) |
| teacher MDTA A (best module, `decoder_level1.3`) | 200.7 | 1.000 | 14.93 | **0.714** | 0.005 |
| **student SCA vector** (mean of 36 blocks) | 281.4 | 0.974 | **9.54** | **0.570** | 0.005–0.826 |
| **student SCA vector** (best, `decoders.2.1`, C=48) | 1000.3 | 1.000 | 33.78 | **0.698** | 0.005 |

**The control bites, and it must be reported that way.** Raw separability is
almost entirely a confound: 9 trivial input statistics already classify the task
at 84.9% LOO, and both the teacher's attention (R 99 -> 7.3) and the student's SCA
(R 281 -> 9.5) lose ~93–97% of their apparent separability once those statistics
are regressed out. Anyone quoting the raw numbers would be quoting brightness and
contrast.

What survives is nonetheless real: after the control, every one of the 44 MDTA
modules is still task-separable at p = 0.005 (the floor for 200 permutations),
with LOO 0.599 mean / 0.714 best against 0.333 chance. So MDTA routing carries
task information **beyond** what the input statistics predict — a genuine but
modest effect, and much smaller than the raw numbers suggest.

**Diagonal vs off-diagonal.** Splitting A and repeating the residualised analysis:
diagonal entries only give mean LOO **0.593**; off-diagonal entries only give
**0.599**. They are the same. The diagonal of MDTA is as task-informative as the
off-diagonal. So *detecting* the task does not require routing.

### 3.4 The student's ceiling — it can tell them apart, it cannot act on it

This is the case the brief asked to be distinguished explicitly, and it is the
second one.

* The student's SCA vectors are **as task-separable as the teacher's attention
  matrices**, after the same adversarial control (0.570 mean / 0.698 best LOO vs
  the teacher's 0.599 / 0.714). The most separable sites — `decoders.2.1` (C=48,
  half resolution) and `decoders.3.0` (C=24, full resolution) — sit at exactly the
  resolutions where the teacher's routing is derain-critical (Section 2).
* Degrees of freedom, for the widths actually involved (StudentV3 w24, 16,632,387
  parameters, S11-W24-KD seed0 EMA @90k; SCA acts on `dw//2 = c`):

  | site | C | diagonal gate d.o.f. per input | full C x C mixing | ratio |
  |---|---:|---:|---:|---:|
  | `encoders.0` / `decoders.3` | 24 | 24 | 576 | 24x |
  | `encoders.1` / `decoders.2` | 48 | 48 | 2,304 | 48x |
  | `encoders.2` / `decoders.1` | 96 | 96 | 9,216 | 96x |
  | `encoders.3` / `decoders.0` | 192 | 192 | 36,864 | 192x |
  | `middle_blks` | 384 | 384 | 147,456 | 384x |

  For reference the teacher's MDTA is block-diagonal across heads, so at dim=384
  it is 8 blocks of 48x48 = 18,432 content-dependent values, not 147,456 — but
  still 48x a diagonal gate's 384.

**So the finding is not "the student cannot tell the tasks apart."** It can, at
least as well as the teacher's attention can. It has a C-dimensional read-out of
a distinction that requires a C x C action, and a diagonal gate cannot express
that action: measured cosine 0.065 between the diagonal direction and MDTA's
actual output. That is the bottleneck.

---

## 4. IF THIS IS RIGHT, WHAT BLOCK DO WE BUILD

The strongest result for design is not the 15 dB — it is that **the useful routing
is static and task-selected**. A per-task, content-*independent*, fixed C x C
matrix recovers most of what full content-dependent attention does:

| task | full | identity_nm (no-routing floor) | static_task_nm | recovered |
|---|---:|---:|---:|---:|
| derain | 38.641 | 23.489 | 34.333 | **71.6%** |
| denoise | 31.253 | 18.454 | 29.907 | **89.5%** |
| dehaze | 30.072 | 22.899 | 28.149 | **73.2%** |

and the task identity is doing the work, not the mere presence of a matrix:
`static_wrong_nm` (the same construction with a deranged task->matrix map) scores
**22.002** on derain, i.e. **12.33 dB below** `static_task_nm` and 1.49 dB *below*
having no routing at all. A single task-agnostic matrix (`static_glob_nm`,
26.740) recovers only 21.5% of derain and is *worse than no routing* on dehaze.

**The block: a 3-way task-gated static 1x1 mixing convolution.**

```
g = Sigmoid(Conv(Relu(Conv(GlobalAveragePool(x)))))          # 3 gates in (0,1)
y = g0 * Conv1x1_denoise(x) + g1 * Conv1x1_derain(x) + g2 * Conv1x1_dehaze(x)
```

* **ONNX op types used**: `GlobalAveragePool`, `Conv`, `Relu`, `Sigmoid`, `Mul`,
  `Add`. All six are already in the deployment allowlist. **Zero new op types.**
  No `Softmax` (gates are independent sigmoids, deliberately — normalising would
  need `Div`, which is *not* on the allowlist), no matmul attention, no
  value-dependent gather, no hard task switch (a `Where`/`Gather` select would
  break the allowlist; the soft blend does not).
* **Placement**, from Section 2, by resolution rather than by stage index (the
  student has one more level than AdaIR): the half-resolution decoder stage
  (`decoders.2`, C=48 — the analogue of AdaIR's derain-critical `decoder_level2`)
  and the full-resolution stages (`encoders.0` / `decoders.3`, C=24 — the
  denoise-critical `encoder_level1` analogue). **Do not put it at the
  bottleneck** — `latent` routing is worth 0.166 dB on derain and 0.002 dB on
  denoise, and `middle_blks` is where its C x C cost would be 147,456 per matrix.
* **Cost**: 3 x C^2 per site = 6,912 params at C=48 and 1,728 at C=24. Three sites
  is **~10.4k parameters**, 0.06% of the student's 16.63M. Runtime is three 1x1
  convs at those widths; they cannot be folded at export because the gates are
  per-image, so budget them as such.
* **What NOT to build**: content-dependent attention. The step from a per-task
  static matrix to full per-image attention is worth 4.31 dB on derain
  (34.333 -> 38.641) but costs a softmax and a matmul that the allowlist forbids
  outright. The cheap 71.6% is allowlist-clean; the expensive 28.4% is not.
* **Pre-register the arm honestly.** The teacher ablation does not predict the
  student's gain. The student's derain gap to the teacher is **2.418 dB**
  (S11-W24-KD seed0: 36.224 vs 38.641), against a derain reproducibility floor of
  0.108 in the 51k–69k window — so the arm needs to beat its iteration-matched
  control by well over 0.108 dB on derain to mean anything, and the honest prior
  from this report is only that the mechanism exists and is placeable.
* One free consequence worth checking before building anything: the gating head
  above is a degradation classifier, and `StudentV3` already has one
  (`use_task_film` / `TaskFiLM.classify`). The new claim here is not that the
  student needs to know the task — Section 3.4 says it already does — it is that
  the *action* must be a C x C mix rather than a C-vector scale. An arm that only
  adds FiLM would test the wrong half.

---

## WHAT I COULD NOT VERIFY

* **The premise numbers I was handed.** "Dehaze writes 89.5% of the encoder
  gradient and derain 3.5%" and "all pairwise task-gradient cosines within ~2 SE
  of zero" — I did not re-derive these and found no file in `reports/` or
  `cvpr2027/evidence/` containing them. **UNVERIFIED** by me; they came from the
  coordinating session's brief. (The other two premises *are* sourced: the 1.967 dB
  task-sharing penalty is in `cvpr2027/evidence/student_vs_teacher_bottleneck.md`,
  with the caveat already recorded in `reports/derain_arm_design.md` that the
  reproducible value is **1.961** and that the GT-only equivalent is only
  **1.033**; the teacher-side specialist advantage is 0.24–0.31 dB, matching the
  0.26 quoted.)
* **Whether any of this transfers to the student.** Every causal number here is an
  inference-time ablation of a *frozen teacher that was trained with routing*. A
  network trained *without* routing can compensate elsewhere — indeed ours does:
  StudentV3 is pure-SCA and reaches 36.224 on derain, 2.4 dB off the teacher, not
  15 dB. Nothing here measures what a diagonal-gate network can reach; it measures
  what MDTA's routing carries.
* **`shuffle_nm` is a single random draw** of the per-row permutation (fixed seed,
  deterministic, but one realisation). Its value sits between `identity_nm` and
  `row_mean_nm` and no conclusion rests on it.
* **The `static_*` mean matrices are 24-image estimates per task.** Train-derived
  and test-derived versions agree to ~0.3 dB on derain, so the estimator is not
  the limiting factor, but I did not run an estimator-size sweep.
* **`static_task_nm` uses oracle task labels.** It is an upper bound on a
  task-gated block; a real gate must classify. Given Section 3.4 the classification
  looks easy, but it is not measured here end-to-end.
* **Stage-wise ablation omits dehaze** (wall-clock only). Denoise there is
  sigma=25 alone, not the 3-sigma average.
* **No seed/repeat variation exists to quote.** The teacher is a fixed checkpoint
  and the harness is deterministic, so these are exact re-runs, not draws — the
  reproducibility-floor tables do not apply to them. They *do* apply to any
  student arm this report motivates.

---

### Provenance

* Scripts (kept): `scripts/routing_diag/routing_{ablate,ablate2,ablate3,ablate4,struct,smoke,meanA_train,timing}.py`
* Raw results + logs: `reports/routing_diag/routing_*.{json,log}`
* Teacher: `weights_stable/models/adair3d.ckpt`, resolved via
  `src.utils.config.teacher_checkpoint("all_in_one")`, loaded by
  `src.models.teacher_wrapper.load_teacher` (28,784,824 params, epoch 149).
* Student: `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth`,
  iteration 90,000, **EMA** weights (the trainer validates on EMA), 16,632,387 params.
  Its `config.yaml` eval roots are `bsd68` / `rain100L` / `sots_clean` — leak-free.
* Interpreter: `/home/minura/venvs/sots-audit/bin/python` (torch 2.5.1+cu124,
  numpy 2.4.6, skimage 0.24.0). No package was installed into any conda env.
* Nothing outside `reports/channel_routing.md`, `reports/routing_diag/` and
  `scripts/routing_diag/` was created or modified.
