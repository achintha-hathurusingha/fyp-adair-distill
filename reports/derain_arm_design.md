# Designing the next derain arm — ranked shortlist

Written 2026-09-08 on devon. Every number below was re-derived from the artefact that owns it
(`metrics.json`, `config.yaml`, `seed.txt`, `arm_rescores.json`, the checkpoints themselves) or
measured fresh on CPU today. Where I could not verify a briefed number I say so rather than
carrying it forward. Live runs (`S11-W32-KD` devon PID 545419, `S11-W24-KD-LONG` qbits) were not
touched; all new compute was CPU-only in `/home/minura/venvs/sots-audit`.

Helper scripts written for this document (agent-prefixed, per the collision rule):
`/tmp/derainarm_gradconflict.py`, `/tmp/derainarm_gradgroups.py`; raw output
`/tmp/derainarm_gradconflict_gt.json`, `/tmp/derainarm_gradgroups.json`, `/tmp/derainarm_gc20.log`,
`/tmp/derainarm_gg.log`. Those live in `/tmp` and will not survive a reboot.

---

## VERDICT

**Run `S21-DLW`: a per-task RECONSTRUCTION LOSS weight of 4.0 on derain, sampler untouched
(`data.task_weights` absent), everything else byte-identical to `S11-W24-KD`.** It must reach
**derain >= 36.44 dB on clean `rain100L` at 90k — i.e. >= +0.30 dB over the 3-seed control mean of
36.1428** — while `mean3` does not fall by more than 0.20 dB.

The reason is a measurement I made today rather than an argument from the literature. Deraining is
not losing a tug-of-war with the other tasks; **it is not in the room.** Per-task gradients on the
`S11-W24-KD` checkpoint are near-ORTHOGONAL (every pairwise cosine within ~1.5 SE of zero, in every
module group), but their MAGNITUDES differ by up to 54x, and the imbalance is worst exactly where
the shared representation is built: in the encoder stack the dehaze gradient is **25x** derain's,
and in `intro` it is **54x**. Derain contributes **3.5 % of the encoder update by norm** and under
1 % by energy. Gradient surgery has nothing to repair; **gradient magnitude does**, and correcting
it is a loss-only change with **zero deployment cost — no parameters, no MACs, no new ONNX ops.**

---

## 0. Three corrections to the brief, established at source

**(a) S13-DW is a SAMPLER weight, not a loss weight — and there is no loss-weight mechanism in the
codebase at all.** `diff` of the two run configs returns exactly four added lines,
`data.task_weights: {denoise: 1.0, derain: 2.0, dehaze: 1.0}` (plus arm name / description /
`config_source`). `grep -rn task_weights src/ scripts/ configs/` shows the key is consumed only by
`src/train/train.py:1026` -> `src/data/build.py:507` -> `src/data/sampler.py`. Grepping for
`loss_weight`, `per_task_loss`, `task_loss` and `loss_weights` across `src/` returns **nothing**. So
"derain loss weight 2.0" has never been run; what ran was "derain gets 8 of 16 batch slots instead
of ~5.33". This matters, because the two are different interventions with different side effects,
and the one that was never tried is the better-motivated one.

**(b) S13-DW is not n=1 — the same intervention was already replicated at w16, and its recorded
"FAIL" verdict rests on the withdrawn B0V3 seed-1 comparator.** `DERAIN-W50` differs from
`B0V3` seed 0 (fresh) by exactly the same four `task_weights` lines; both seed 0, both 90k, both
clean eval roots (`rain100L` / `bsd68` / `sots_clean`). Paired at that seed:

| arm pair (same seed, same iteration, clean both sides) | denoise | derain | dehaze | mean3 |
|---|---:|---:|---:|---:|
| `DERAIN-W50` − `B0V3` s0 fresh (w16, GT-only) | −0.0326 | **+0.4575** | +0.2125 | +0.2125 |
| `S13-DW` − `S11-W24-KD` s0 (w24, +KD) | −0.0343 | **+0.3436** | −0.8929 | −0.1945 |
| `S13-DW` − `S11-W24-KD` 3-seed mean | −0.0208 | **+0.4244** | −0.4751 | −0.0238 |

`plan.md:3170-3200` records `DERAIN-W50` as **"FAILS both conditions"** on a derain gain of
**+0.050** and a dehaze cost of **−0.673**. Both figures come from comparing a 60k treatment
checkpoint against **`B0V3` seed 1 @90k** — not iteration-matched, and against the run this project
formally withdrew as a dehaze outlier on 2026-09-05 (`91bfe35`). Seed 0 vs seed 0 at 90k the arm
gains **+0.4575 on derain and +0.2125 on dehaze**. The recorded conclusion —
*"Dilution's benefit does not interpolate ... partial reweighting buys nothing while still paying
the cost on the other tasks"* — **does not survive the correct control and should be treated as
withdrawn.** (Someone had already spotted part of this: the comment in
`configs/train/s14_dwf.yaml:58-60` quotes the arm at "+0.460 dB".)

So derain sampler-reweighting is the only intervention in this project with **two independent
same-seed positives at two widths and two regimes** (+0.457 w16 GT, +0.344 w24 KD). It is far
stronger evidence than "our only positive, n=1" implies.

**(c) Fact 5 is misquoted in the brief, and the coincidence is dangerous.** `cascade_order.md:220`
states outright: *"The linear band oracle measured here is applied to the degraded input."* The
derain row at patch 16 reads `gain vs degraded = 3.481`, `1-band spatial = 2.241`. That 3.48 is the
oracle's gain over the **rainy input**, not a student-teacher gap. It is numerically almost
identical to the 3.482 dB w16 derain gap by **coincidence**, and the brief's phrasing ("captures
2.24 of 3.48 dB on derain", framed as headroom on the gap) merges two different quantities. The
qualitative claim — derain headroom is more spatial than band-shaped — stands; the arithmetic must
not be reused as if it decomposed the gap.

---

## 1. Facts 1-7, checked

| # | briefed claim | verdict | what the source actually says |
|---|---|---|---|
| 1 | task-sharing costs 1.967 dB derain (multi 35.159 vs single 37.126, w16/KD/90k) | **PARTLY CONFIRMED — value 1.961, and it is one of two very different numbers** | `DERAIN-ONLY-KD` seed0 `metrics.json` @90k: **37.12001** (clean roots, confirmed in its `config.yaml`). `B0V3-KD-FEAT` seed0 clean re-score: **35.1590**. Difference **1.9610**. I cannot source **37.126**. The GT-only equivalent at 90k is much smaller: `DERAIN-ONLY-W16` seed1 **36.3348** minus `B0V3` 3-seed clean mean **35.3018** = **+1.033**. |
| 2 | specialist advantage is not exposure (ratios 1.00/0.33/0.33) | **CONFIRMED for the TEACHER, FALSE for our own students** | `checkpoint_audit.md:87` and `cvpr2027/evidence/specialist_exposure_audit.md` are about AdaIR's released checkpoints. Our own single-task derain arms use `mixed_task: true` with ONE task, so `BalancedTaskBatchSampler` gives them **16/16 slots against the multi-task 5.33/16 — 3.0x MORE derain exposure, not less.** The 1.96 dB in fact 1 is therefore interference **plus** 3x exposure, not interference alone. |
| 3 | S13-DW is a derain loss weight 2.0, +0.429, only durable positive, n=1 | **MECHANISM WRONG, NUMBER CONFIRMED, n=1 WRONG** | See 0(a) and 0(b). +0.429 reproduces as **+0.4244** against the now-3-seed control mean (the note used a 2-seed control). |
| 4 | derain gap by radial band 20.1/55.1/15.5/7.9/1.3/0.1 % | **CONFIRMED, on the right checkpoint** | `scripts/error_spectrum.py:42` loads `runs/s11_w24_kd/*/*/last.pth` — our best student, not the w16 one. Parseval-exact. Caveat the source carries: **24 `rain100L` images, top-left 128x128 crops**, 6 equal-width radial bins. The two lowest bins occupy ~11 % of the frequency plane and hold 75.2 % of the excess. |
| 5 | per-patch oracle captures 2.24 of 3.48 dB on derain | **ARITHMETIC CONFIRMED, FRAMING WRONG** | See 0(c). Baseline is the degraded input. |
| 6 | AFENet ~69 % of DCT error in lowest of three bands | **UNVERIFIED HERE, and already downgraded in-repo** | No web access. `cvpr2027/evidence/factcheck_freq_report.md:136` grades it *"C as to content, O as to framing"*: the 69 % is **read off a bar chart**, and it measures **degradation energy (rainy vs clean)** while ours is **residual model error (student vs teacher)** — *"convergence, not duplication."* Do not cite it as corroboration. |
| 7 | mixed_task, accum 2, batch 16, patch 128 — how are tasks mixed? | **CONFIRMED, and it is the good case for us** | `BalancedTaskBatchSampler` holds the mix fixed **inside every micro-batch**: 3 tasks / 16 slots gives `base=5, extra=1` rotated, so **5/5/6 every batch, mean 5.333 each**. With `task_weights` 1/2/1 the quotas become **exactly 4 denoise / 8 derain / 4 dehaze**. Batches are grouped by task and **not shuffled within the batch**, and every sample carries `{"task": TASK_IDS[task]}` provenance. |

### What fact 7 means for implementability (the decisive constraint)

`src/train/trainer.py` **already slices a micro-batch by task id** — `_provenance["task"]` builds
`kd_mask` for `distill.kd_tasks` (trainer.py:855-877). So:

* **Per-task LOSS weighting is nearly free**: three masked reductions off the *same* forward pass,
  ~15 lines in `trainer.py`. No extra forward, no extra backward, no change to data presentation.
* **Per-task GRADIENTS are not**: PCGrad/CAGrad need three separate `backward()` calls per
  micro-batch (or three forwards under `create_graph`), i.e. ~2.5-3x step time on a 10-16 h arm,
  plus a full-size gradient buffer per task (16.63 M floats x3). Implementable, but it is a real
  restructuring — and section 2 says there is nothing for it to fix.

---

## 2. NEW MEASUREMENT — do the task gradients actually conflict? (No.)

`S11-W24-KD` seed 0 `last.pth`, raw weights, `strict=True` load (0 missing / 0 unexpected), CPU,
8 threads, `eval()` mode, GT Charbonnier (`eps=1e-3`) only, patch 128, faithful
`MultiTaskTrainDataset` samples drawn from each task's own index range.

### 2a. Whole-network, 20 batches x 5 images per task

| pair | mean cosine | SD | SE | min | max |
|---|---:|---:|---:|---:|---:|
| denoise \| derain | **−0.1422** | 0.3502 | 0.078 | −0.699 | +0.600 |
| denoise \| dehaze | **+0.0669** | 0.2181 | 0.049 | −0.582 | +0.432 |
| **derain \| dehaze** | **+0.0448** | 0.2239 | 0.050 | −0.377 | +0.383 |

| task | mean grad norm | SD |
|---|---:|---:|
| denoise | 0.05815 | 0.03821 |
| derain | 0.08009 | 0.01024 |
| **dehaze** | **0.47281** | 0.22998 |

**No pair is significantly negative.** The only negative mean, `denoise|derain` at −0.14, is 1.8 SE
from zero and swings from −0.70 to +0.60 across batches. The pair that matters for this document,
`derain|dehaze`, is if anything **positive**. Meanwhile the dehaze gradient is **5.9x** derain's
and **8.1x** denoise's in norm.

### 2b. By module group, 12 batches x 5 images per task — where the imbalance lives

| group | norm denoise | norm derain | norm dehaze | dh/dr | cos dn\|dr | cos dn\|dh | cos dr\|dh |
|---|---:|---:|---:|---:|---:|---:|---:|
| `intro` | 0.01039 | 0.00542 | 0.29211 | **53.9x** | +0.072±0.082 | +0.074±0.075 | −0.085±0.106 |
| `encoders` | 0.00898 | 0.00456 | 0.11573 | **25.4x** | +0.031±0.016 | +0.017±0.038 | −0.008±0.045 |
| `resample` | 0.01274 | 0.00702 | 0.12957 | 18.5x | −0.005±0.014 | −0.003±0.033 | +0.002±0.014 |
| `middle` | 0.00137 | 0.00253 | 0.03931 | 15.5x | −0.004±0.010 | −0.002±0.005 | +0.013±0.004 |
| `strip_pool` | 0.00043 | 0.00074 | 0.00683 | 9.2x | −0.006±0.005 | +0.009±0.005 | +0.017±0.008 |
| `decoders` | 0.00912 | 0.01929 | 0.06720 | 3.5x | −0.033±0.048 | −0.027±0.039 | +0.081±0.031 |
| `ending` | 0.03084 | 0.08029 | 0.27231 | 3.4x | −0.098±0.129 | −0.097±0.121 | +0.149±0.071 |
| `streak_gates` | 0.00299 | 0.00510 | 0.01162 | 2.3x | +0.111±0.068 | −0.015±0.040 | −0.023±0.064 |

**Every one of the 24 cosines is within ~2 SE of zero and not one is significantly negative.**
The tasks are effectively orthogonal everywhere in the network.

Share of the summed gradient norm, equal batch quotas:

| group | denoise | derain | dehaze |
|---|---:|---:|---:|
| `intro` | 3.4 % | **1.8 %** | 94.9 % |
| `encoders` | 6.9 % | **3.5 %** | 89.5 % |
| `middle` | 3.2 % | **5.9 %** | 91.0 % |
| `decoders` | 9.5 % | 20.2 % | 70.3 % |
| whole net | 9.5 % | **13.1 %** | 77.4 % |

Three things follow, and they are the design.

1. **Gradient surgery is answering a question we do not have.** PCGrad projects out the *negative*
   component of one task's gradient on another. Here that component is ~0 everywhere. **Rank it
   last.**
2. **The pathology is magnitude, not direction.** The shared encoder — the part that has to build
   one representation for three degradations — is written ~90 % by dehaze and ~3.5 % by derain.
   Derain is not being fought; it is being drowned out. And because the gradients are
   near-orthogonal, **up-weighting derain adds its direction without cancelling anyone else's** —
   which is precisely the regime where loss rebalancing works and gradient surgery does not.
3. **It explains fact 4.** The imbalance is worst in `intro` (54x) and `encoders` (25x) and mildest
   in `decoders`/`ending` (3.4x). Early, full-resolution, large-receptive-field layers are the ones
   that set low-frequency behaviour, and they are the ones derain has almost no vote in. That is
   the same place the error spectrum says 75 % of the derain gap lives.

**Caveat, stated plainly.** AdamW divides by `sqrt(v)`, so a persistently larger gradient does not
buy proportionally larger *steps*. What it buys is **direction**: the optimiser only ever sees the
summed gradient, and in the encoder that sum points where dehaze points. Magnitude dominance
therefore transfers to direction dominance even under Adam. Second caveat: GT Charbonnier only —
training also carries `1.0 x` response-KD and `0.01 x` feature-KD, which I did not include (the
teacher forward on CPU was not affordable alongside the live runs). The KD term is a Charbonnier
against a *different target*, not a different task mix, so I expect it to scale all three tasks
similarly, but that is an expectation, not a measurement. **UNVERIFIED.**

---

## 3. The structural fact nobody in the brief mentioned: derain has 200 images

Counted on disk under `data/`:

| task | unique training inputs | slots/batch | presentations @90k x accum 2 | **passes over the set** |
|---|---:|---:|---:|---:|
| denoise | 5,144 | 5.33 | 960,000 | 187 |
| **derain** | **200** | 5.33 | 960,000 | **4,800** |
| dehaze | 72,135 | 5.33 | 960,000 | **13.3** |

Derain is presented **361x** more often per unique image than dehaze, at equal batch share. This
reframes several things:

* The single-task derain arm **peaks at 27k and then declines** — `DERAIN-ONLY-W16` seed 0 and
  seed 1 both peak at exactly iteration 27,000 (37.135 / 37.090), and seed 1's 90k final is
  **36.3348**. That is textbook overfitting on 200 images, and it means the "37.1" single-task
  figures quoted around this repo are **mid-training peaks**, not 90k finals. Any dilution number
  built on them is peak-vs-final.
* So "give derain more steps" is close to exhausted. **Sampler** reweighting buys derain gradient
  share only by re-showing the same 200 images (S13-DW: 4,800 -> 7,200 passes) *and* by cutting
  dehaze from 13.3 to 10.0 passes over the task with the **least** unique coverage. That is very
  likely why S13-DW's dehaze moved −0.48 while `DERAIN-W50`'s (GT-only, weaker dehaze baseline)
  moved +0.21.
* **A loss weight buys the same gradient share with none of that**: data presentation stays
  byte-identical to the control. This is the single strongest argument for candidate 1 over
  candidate 3.

### And the teacher barely pays this cost at all

Measured through our own locked harness (`reports/pipeline_validation.md:196-203`), not taken from
the paper — and reproducing the AdaIR Table 14 rows the coordinator supplied, to two decimals:

| test set | all-in-one `adair3d` | specialist | delta |
|---|---:|---:|---:|
| denoise BSD68 sigma=25 | 31.46 | 31.72 | +0.265 |
| **derain Rain100L** | **38.64** | **38.89** | **+0.254** |
| dehaze SOTS-outdoor | 31.06 | 31.80 | +0.732 |

And our own per-image decomposition (`cvpr2027/evidence/specialist_exposure_audit.md:130-137`) is
harsher still on the derain row: *"the median is −0.023 dB ... the specialist is better on only
49 % of images ... the +0.254 mean is carried by a single image at +10.83 dB ... **there is no
derain specialist advantage to attribute**."*

**So the teacher gives up ~0.25 dB (mean) or ~0.02 dB (median) on derain to share weights across
three tasks. Our student gives up 1.03-1.96 dB at w16.** The problem is not that all-in-one
deraining is hard. It is that **our student handles task sharing 4-8x worse than the teacher
does**, and section 2 says the reason is that derain has almost no vote in the shared encoder.

---

## 4. RANKED CANDIDATES

Cross-seed reference for every bar below: `S11-W24-KD` at 90k on clean `rain100L`, 3 seeds,
re-derived from the three `metrics.json` files — **derain mean 36.1428, sample SD 0.0824**
(`capacity_audit.md` reports 0.0819 from the re-scores; they agree to 0.0005). Denoise SD 0.0118,
dehaze SD **0.3619**, pooled mean-gap SD 0.2009. For one treatment seed against the 3-seed control
mean, **SE = sqrt(SD^2 + SD^2/3) = 0.0951 dB on derain**; 2 sigma = 0.190, 3 sigma = 0.285. The
project's conservative late-window derain floor is 0.193 (used in the S13-DW note); `CLAUDE.md`
gives 0.108 for 51k-69k. **A bar of +0.30 dB clears 3 sigma on the 3-seed SD and 1.55x the
conservative floor.**

---

### 1. `S21-DLW` — per-task RECONSTRUCTION LOSS weight, derain 4.0 *(recommended)*

**Precise change.** New config block, `S11-W24-KD` otherwise byte-identical, **`data.task_weights`
deliberately absent**:

```yaml
loss:
  name: charbonnier
  eps: 1.0e-3
  task_weights:      # NEW KEY -- reduction weight, NOT a sampler weight
    denoise: 1.0
    derain:  4.0
    dehaze:  1.0
```

Requires ~15 lines in `src/train/trainer.py`: replace the single `self.criterion(pred, clean)`
reduction with three task-masked reductions combined as
`sum_t (w_t * n_t * mean_t) / sum_t (w_t * n_t)`, reusing the `_provenance["task"]` mask already
built for `kd_mask` at trainer.py:855-877. Apply to the GT term only in the first arm — leaving the
KD terms unweighted keeps one variable moving.

**Mechanism (facts 2, 4, 7 + section 2).** Section 2b measures derain at **3.5 % of the encoder
gradient and 1.8 % of `intro`'s**, against dehaze's 89.5 % / 94.9 %, with all cosines at zero.
Weight 4.0 quadruples derain's contribution to the summed gradient — taking it from ~0.5x denoise
to ~2x denoise in the encoder — **without touching a single sample of anyone's data**. Because the
gradients are orthogonal, that adds derain's direction rather than trading it against another
task's. It targets the encoder, which is where fact 4's low-frequency error is set.

**Deployment cost: ZERO.** No parameters, no MACs, no operators. It is a training-time reduction
weight; the exported graph is identical in structure to `S11-W24-KD` — 16,632,387 params,
9.3275 G MACs @256^2, 28 ONNX op types, 1347/1347 layers on NPU, 4.835 ms
(`reports/block_budget.md` section 1). **No re-profile needed and the >=97x claim is untouched.**

**Implementability against the real sampler: excellent, and better than the alternatives.** Batch
composition is fixed and known (4-6 samples per task, section 1 fact 7), provenance carries task
ids, and the trainer already masks by them. **One forward, one backward** — unlike PCGrad. The only
subtlety is normalisation: divide by `sum_t w_t*n_t`, not by `B`, or the effective LR rises with
the weight and the arm is confounded with a step-size change.

**Pre-registered bar (derain).** **>= 36.44 dB clean `rain100L` at 90k (>= +0.30 vs the 3-seed
control mean 36.1428).** That is 3.2 SE, and 1.55x the conservative 0.193 floor. Two-sided guard:
`mean3` must not fall by more than **0.20 dB** (1 pooled SD). Note dehaze cannot be adjudicated
below ~0.84 dB at n=1 (SD 0.3619, SE 0.418) — do not read a small dehaze move either way.

**Strongest reason it will fail.** Gradient norm is not influence. Adam's per-parameter `sqrt(v)`
normalisation partially launders scale, so a 4x loss weight may move the *converged* solution far
less than 4x — the honest prior is that it behaves like the sampler change (which bought ~1.5x
share for +0.42 dB) rather than proportionally. It also does nothing about the fact that derain has
**200 images and already overfits by 27k**: a louder gradient on a memorised set may buy training
loss and no test PSNR. And +0.30 dB, if achieved, closes only **12 % of the 2.42 dB gap**.

---

### 2. `S22-DR1T-W24` — a w24 single-task derain control *(diagnostic; run it concurrently)*

**Precise change.** `configs/train/derain_only_kd.yaml` with `model.width: 16 -> 24` (and the
`S11-W24-KD` arch block), i.e. `DERAIN-ONLY-KD` at our real capacity. Nothing else moves.

**Mechanism.** This does not move derain — it decides which of the other candidates is even
coherent. **Every single-task derain arm on disk is w16 / 7,447,331 params** — I counted the
parameters out of all four checkpoints (`derain_only` s0 stopped at 39k, `derain_only_s1` 90k,
`derain_only_kd` s0 90k, `derain_only_kd_s1` stopped at 3k). **There is no w24 single-task derain
run in this project.** So the 1.03-1.96 dB "task-sharing cost" is a w16 measurement being applied
to a w24 student, and the true w24 interference penalty is **unmeasured**. If it comes back near
the teacher's +0.25, the interference framing collapses and the gap is capacity/architecture; if it
comes back near 2 dB, candidate 1's ceiling is real and worth chasing further.

**Deployment cost: ZERO** (it ships nothing; it is a control).

**Implementability: trivial.** Single-task runs already work through `mixed_task: true` with one
task entry; the sampler gives 16/16 slots. ~7-10 h on devon by analogy with the completed arms
(`DERAIN-ONLY-KD` 6.2 h at w16; `S11-W24-KD` 10.2-16.2 h).

**Pre-registered bar.** Not a treatment, so no PSNR bar — but **pre-register the read**: report
BOTH the 27k peak (where both w16 seeds peaked, to the iteration) AND the 90k final, and compare
against `S11-W24-KD` at the **same iteration**. Declare the w24 interference penalty as
`single(90k) − 36.1428`. Pre-commit to that formula before looking.

**Strongest reason it will fail.** It is one seed, and the single-task regime's own floor
(`E|d| = 0.0778`, one-run 95 % band ±0.191, from the `DERAIN-ONLY` seed pair) is only tight in the
3k-39k window where it was measured — nobody has measured it at 90k, where the w16 arm was already
in overfitting decline. A single number could easily land 0.4 dB off and be over-read.

---

### 3. `S23-DW3` — push the sampler weight to derain 3.0

**Precise change.** `configs/train/s13_dw.yaml` with `data.task_weights.derain: 2.0 -> 3.0`
(shares 0.2 / 0.6 / 0.2 give quotas 3 denoise / 9 derain / 3 dehaze + 1 rotated). Pure config,
**no code change at all.**

**Mechanism (fact 3 as corrected, 0(b)).** The only intervention with two same-seed positives
(+0.457 w16 GT, +0.344 w24 KD). Raising the share further raises derain's slice of the summed
gradient further, and section 2b says that slice is what is scarce.

**Deployment cost: ZERO** — sampler-only, nothing reaches the graph.

**Implementability: perfect** — the mechanism already exists and is already validated
(`scripts/verify_sampler.py` asserts exactly the 1/2/1 quotas).

**Pre-registered bar.** Same primary: **>= +0.30 dB derain vs 36.1428.** Additionally, to be worth
running *at all* it must beat S13-DW's own +0.4244, so set the real bar at **>= +0.52 dB
(S13-DW + 1 SE)**; otherwise the honest conclusion is "2.0 was already the right value" and the run
was wasted.

**Strongest reason it will fail.** It cuts dehaze to 3/16 slots — **7.5 passes over 72,135 images**,
down from 13.3 — starving the task with the thinnest unique coverage, and S13-DW already moved
dehaze −0.48 at 4/16. It also pushes derain to ~9,600 passes over 200 images, well past the point
where the single-task arm was already declining. The plausible outcome is a small derain gain paid
for by a larger dehaze loss, i.e. `mean3` down — which is what happened at 2.0 (−0.024) and would
get worse. **This is the candidate most likely to trade rather than gain.**

---

### 4. `S24-DRT` — distil derain samples from the single-task derain teacher

**Precise change.** `distill.teacher_task` currently resolves one checkpoint via
`src/utils/config.py:52 teacher_checkpoint()`; `configs/paths.yaml:58-60` already registers
`derain: adair-single-derain.ckpt`, and the file exists in `weights_stable/models/`. A per-task
teacher needs the trainer to hold **two** frozen teachers and pick per-sample by
`_provenance["task"]` — ~30 lines, plus a second teacher forward (or a second cache) per step.

**Mechanism.** If the derain gap is the teacher's own task-sharing loss propagating into the
student, a specialist target should remove it.

**Deployment cost: ZERO** (teachers do not ship) — but **training cost is not zero**: a second
28.78 M-parameter fp32 teacher forward outside autocast, on the ~1/3 of samples that are derain.
`profile_step_cost.py` is quoted in `trainer.py:170-178` as attributing ~78 % of a step's wall
clock to the live teacher forward, so budget a materially longer arm unless the derain teacher's
outputs are pre-cached (`use_cached_teacher` exists and would be the sane route).

**Implementability: moderate** — `distill.kd_tasks` proves per-task KD masking already works; the
missing piece is only a second teacher instance.

**Pre-registered bar.** **>= +0.30 dB derain vs 36.1428.**

**Strongest reason it will fail — and it is close to disqualifying.** Our own harness measures the
derain specialist at **+0.254 dB mean over `adair3d`**, and our own per-image decomposition says
that mean is **one image at +10.83 dB**, with a **median of −0.023 dB** and the specialist winning
only **49 of 100** images. There is essentially no better derain target available. A student cannot
inherit an advantage the teacher does not have, so the expected effect is ~0 — and the ceiling is
+0.25 dB even if it transferred perfectly, which is **below the +0.30 bar**. Rank it fourth because
the mechanism is sound but the measured headroom is absent.

---

### 5. `S25-PCG` — PCGrad / gradient surgery *(ranked last, on today's measurement)*

**Precise change.** Three `backward()` calls per micro-batch on task-masked losses, project each
gradient off any other with which it has negative cosine, sum, step. New `train.grad_surgery: true`.

**Mechanism claimed.** Remove destructive interference between task gradients.

**Deployment cost: ZERO** at inference; **~2.5-3x training step cost** and three 16.63 M-float
gradient buffers.

**Implementability: the worst of the five, and fact 7 is the reason.** Mixed batches do not hand
you per-task gradients. You get them only by splitting the micro-batch and running three
forward/backward passes, which changes step time, memory, and (through `grad_clip: 1.0`, currently
applied to one summed gradient) the clipping semantics. That is a restructuring of the inner loop,
not a config key.

**Why it is last: there is nothing to fix.** Section 2 measured 24 pairwise cosines across 8 module
groups plus 3 whole-network pairs over 20 batches. **Not one is significantly negative.**
`derain|dehaze` — the pair that would have to be negative for this to help derain — is **+0.045
whole-network** and positive in 6 of 8 module groups. On a projection step this fires almost never,
and when it does it is on noise. **PCGrad would be a 3x-cost no-op.**

**Pre-registered bar.** If run anyway, it must clear **+0.30 dB derain**; but pre-register the
cheaper kill-switch first: instrument the projection rate for 500 steps and **abandon the arm if
fewer than 10 % of steps trigger a projection**, which today's cosines predict.

---

## 5. Recommended sequencing

1. **`S21-DLW` on devon when `S11-W32-KD` frees the GPU** — the only candidate whose mechanism is
   supported by a measurement made on our own checkpoint, and the only one that raises derain's
   gradient share **without** cutting another task's data.
2. **`S22-DR1T-W24` concurrently** (qbits if it is ever trustworthy, else queued) — it is the
   cheapest way to find out whether the whole interference framing survives at w24.
3. Because candidate 1 is loss-only, a **3-point sweep (derain 2 / 4 / 8) truncated at 30k** costs
   ~3 x 4 h and is readable against the 21k-33k derain floor of 0.160. Do that before committing a
   16 h 90k run to one weight — that is the cheapest de-risking available anywhere in this list.
4. Do **not** run `S25-PCG` without first re-running section 2's probe with the KD terms included.

---

## WHAT I COULD NOT VERIFY

1. **The value 37.126** (brief, fact 1). `DERAIN-ONLY-KD` seed 0's `metrics.json` says **37.12001**
   at 90k. The repo elsewhere carries **37.135** and **37.182**, both of which are **peaks**, and
   `plan.md:2411-2417` records that even 37.135 is wrong — *"re-scoring from the checkpoint gets
   37.119, not the 37.135 recorded above."* I do not know which number the brief used.
2. **The KD terms' effect on the gradient geometry.** My measurement is GT Charbonnier only.
   Training also carries `1.0 x` response-KD and `0.01 x` feature-KD. A CPU teacher forward was not
   affordable alongside the live runs. **The orthogonality and magnitude-imbalance findings are
   therefore established for the GT term only.**
3. **The status of `S13-DW` seed 1.** `two_paper_plan.md:1561-1595` records it launched on qbits on
   2026-09-07 into `runs/s13_dw_s1`. That directory does **not exist on devon**, and qbits refused
   my key (`Permission denied (publickey)` from devon). The brief says qbits is now running
   `S11-W24-KD-LONG`, which suggests the S13 replication either finished or was lost — **I could
   not determine which, and its result would directly bear on candidate 3.**
4. **AFENet's 69 %** (fact 6) — no web access; and the in-repo fact-check already downgrades its
   framing (see section 1). I did not rely on it anywhere in this document.
5. **Whether the dehaze gradient's dominance is intrinsic to haze or an artefact of the DCP prior /
   strip-pool branches.** `strip_pool` shows the same 9.2x ratio as the trunk, so it is not confined
   to the dehaze-specific machinery, but I did not ablate the DCP input to test it.
6. **The early-stopped architectural arms.** `S18-GCTX`, `S18B-GCTX` and `S16-NODCP` hold only
   **5 evaluations each, last at 15,000**; `S20-FCASCADE` has 12, last at **36,000**. Only
   `S17-W24-DFMG` reached 90k (derain **−0.192** vs control, and its own note says the block shipped
   with a layout bug). So "every architectural intervention came back null or negative" is, for four
   of five, a **15k-36k read against floors of 0.192 / 0.160** — I would not call those settled, and
   this document does not lean on them.
7. **`DERAIN-W50`'s per-task numbers are from `metrics.json`, not an independent re-score.** They
   agree with the re-scored values where both exist (`S11-W24-KD` derain: 36.2236 vs 36.22224), and
   its config's eval roots are clean, but `arm_rescores.json` has no `DERAIN-W50` row.
