# Project context — AdaIR distillation FYP

**"Distillation for Degradation Adaptive Mobile Image Restoration."** Read this
before doing anything. Everything below is measured, not assumed.

---

## 1. Infrastructure

| host | address | GPU | notes |
|---|---|---|---|
| **devon** | `minura@192.248.10.68` | RTX 4090, 24.5 GB | primary. Repo: `/home/minura/fyp-adair-distill` |
| **qbits** | `minura@192.248.10.67` | RTX 4080 SUPER, 16.4 GB | shared. **Often blocked** by another user's idle vLLM |

- SSH key: `/c/Users/User/Documents/FYP/Achintha`
- Conda env: `adair-distill` on devon (`~/miniforge3`), `fyp` on qbits
- **CPU pinning required on devon: `taskset -c 0-7,12-31`** (cores 8-11 unreliable)
- devon→qbits direct transfer key: `~/.ssh/devon2qbits` (much faster than
  relaying through Windows over the VPN — a 15.5 GB transfer took 28 min direct
  after repeated failures via the laptop)

### Hard-won environment gotchas
- **The Bash tool's cwd resets to the Windows path every call.** Always embed
  `cd` in the same command, and always operate on devon — the local Windows
  mirror `C:\Users\User\Documents\FYP\fyp-adair-distill` is **stale and unrelated**.
- **YAML is authoritative over CLI flags** in this repo (`--iters 40` was
  silently ignored; `total_iters: 90000` won).
- **Nested heredocs inside `ssh "..."` break.** The local shell expands `$VAR`
  and backticks before transmission. Write the script locally and `scp` it, or
  use `git commit -F file`. This bit three times.
- **`reports/*.png` is gitignored.** Commit the `.npz`/script, not the figure.
- Another user (`hirusha`) repeatedly leaves an **idle vLLM** holding ~14.8 GB at
  **0% utilisation** on qbits. We cannot kill it (different UID, no sudo). Fix to
  suggest: vLLM `--enable-sleep-mode` + `POST /sleep` frees 90%+ without stopping
  the server.

---

## 2. The one-paragraph story

AdaIR (ICLR 2025) is built on an adaptive frequency mask. We found the mask is
**mathematically zero at every resolution the model trains at** —
`h_ = (h // 128 * rate).int()` floors to 0 below 256px, and AdaIR trains at
128px. With an empty mask the FFT and inverse FFT cancel and the module
degenerates to `torch.abs()`. Repairing it changes restoration by **~0.00 dB**.
The paper's founding *observation* (degradations occupy different frequency
bands) is nonetheless **true** — but a plain CNN beats the spectral feature at
the task the spectrum was designed for.

---

## 3. Measured results that everything else rests on

### The noise floor
**0.035 dB** (mean |seed0 − seed1| over 51k–66k, two full independent seeds).
Early training is ~0.21 dB, collapsing as it converges. **Anything under
~0.07 dB is not a result.**

**The floor is per-task AND per-iteration — and a single-iteration reading is
itself a poor estimate.** |seed0 − seed1| for the two B0V3 seeds, per task:

| iter | mean | denoise | derain | dehaze |
|---:|---:|---:|---:|---:|
| 3,000 | 0.211 | 0.090 | 0.050 | **0.674** |
| 6,000 | 0.212 | 0.265 | 0.376 | **0.005** |
| 9,000 | 0.131 | 0.053 | 0.276 | 0.063 |
| 12,000 | 0.149 | 0.093 | 0.211 | 0.142 |
| 15,000 | 0.114 | 0.109 | 0.136 | 0.097 |
| 18,000 | 0.079 | 0.118 | 0.105 | 0.014 |
| **mean 3k–18k** | **0.149** | **0.121** | **0.192** | **0.166** |
| converged (51k–66k) | 0.035 | — | — | — |

**Read the dehaze column before using any single row.** It reads 0.674 at 3k and
0.005 at 6k. The noise level did not fall 130× in 3,000 iterations — a two-seed
|Δ| at one iteration is an estimator with enormous sampling variability. For two
draws E|X₁−X₂| = (2/√π)·σ ≈ 1.128σ with SD = √(2−4/π)·σ ≈ 0.853σ, so one
reading has a **coefficient of variation of 0.756** — confirmed by simulation
(n = 400,000: E 1.1283, SD 0.8533, CV 0.7563). The estimator is *noisier* than
the signal it is meant to bound.

**Use the windowed row (mean 3k–18k), not a single iteration.** That is how the
0.035 figure was always computed (averaged over 51k–66k); an earlier version of
this section quoted the 3k row alone as "the floor", which dropped the averaging
while keeping the number's authority. Even the windowed row is rough: adjacent
checkpoints share seeds and trajectories, so the effective n is well below 6.

Practical rule: **before ~30k, clear the windowed per-task floor** — denoise
0.121, derain 0.192, dehaze 0.166 — and treat any single-checkpoint lead as
provisional until it repeats across checkpoints.

### Does a shared eval set make a delta leak-neutral? Task-dependent. [measured]

Both B0V3-family arms validated on the **demo (leaked)** sets throughout and were
re-scored on the clean sets, so leaked − clean is known **per arm** at 90k:

| arm | task | leaked | clean | offset |
|---|---|---:|---:|---:|
| B0V3 GT-only | dehaze | 33.781 | 29.167 | 4.614 |
| B0V3-KD-FEAT | dehaze | 34.315 | 29.744 | 4.571 |
| B0V3 GT-only | derain | 36.129 | 35.547 | **0.582** |
| B0V3-KD-FEAT | derain | 36.241 | 35.159 | **1.082** |

**Dehaze — leak-neutral.** The two arms' offsets agree to **0.043 dB**. The KD
dehaze effect is +0.534 leaked, +0.577 clean. A shared-set dehaze delta survives
the leak.

**Derain — NOT leak-neutral, and the sign flips.** Offsets differ by **0.500 dB**:

| KD effect on derain | value | reading |
|---|---:|---|
| on the leaked set | 36.241 − 36.129 = **+0.112** | KD looks *helpful* |
| on the clean set | 35.159 − 35.547 = **−0.388** | KD is *harmful* |

The leak did not inflate a derain result — it **concealed a harmful one**. This
is why task-selective KD disabling derain is a *sign correction*, not a
re-ranking.

Mechanism consistent with the split: derain's leak was **total** (40/40 test
images byte-identical to training), dehaze's **partial** (150 stems among 417).
Total overlap leaves room for arms to memorise to differing degrees; partial
overlap dilutes it.

**Rule: "same set on both sides cancels" is neither a blanket defence nor a
blanket error — check it per task.** Caveats: n = 1 per arm, single seeds, B0V3
seed1 (90k) used so iterations match. Eval is not bit-deterministic — KD-FEAT's
leaked dehaze reads 34.315 in `history.json` vs 34.322 in the rescore JSON
(0.007), so do not quote these to three decimals as if it were.

### S1.1 `s11_w32` — a transient activation excursion, RESOLVED at 21k [measured]

**Outcome: the excursion ended on its own. There was no runaway.** Recorded in
full because the detection story matters more than the outcome.

| iter | 3k | 6k | 9k | 12k | 15k | 18k | **21k** |
|---|---:|---:|---:|---:|---:|---:|---:|
| w24 premax | 3.021 | 6.697 | 8.031 | 8.879 | 9.741 | 9.942 | 10.76 |
| **w32 premax** | 3.082 | 6.342 | 7.756 | **147.1** | **340.9** | **435.5** | **9.199** |
| w24 maxgn | 2.225 | 0.986 | 1.184 | 2.228 | 0.700 | 1.040 | 2.696 |
| **w32 maxgn** | 2.665 | 1.095 | 1.007 | **7.675** | **10.808** | **23.296** | **1.535** |
| w32 PSNR | 25.322 | 29.172 | 29.820 | 30.151 | 30.405 | 30.635 | **30.857** |

Onset 12k, peak 18k at **44×** its sibling, fully normalised by 21k — w32 now
sits *below* w24 on both metrics. Clamp config was byte-identical across arms
throughout, and at checkpoint 1 the arms matched (3.082 vs 3.021), so it was a
trajectory excursion, not a config or scale difference.

**PSNR rose monotonically straight through it** (30.151 → 30.405 → 30.635 →
30.857). The excursion never touched the learning trajectory: `affine_clamp(8.0)`
absorbed a 435 → 8 compression without destabilising training, which is a
positive result for the clamp introduced to fix the earlier B0 divergence.

**Three findings survive the benign outcome:**

1. **The stop criteria were blind, and still would be.** NaN none, skips 0, clip
   1/3000 = 0.0%, clampeng 0.05% — while the arm led the sweep on loss *and*
   PSNR. Rate-based criteria cannot see rare spikes; 1/3000 rounds to 0.0%. That
   an excursion resolved does not make the blindness less real.
2. **Detection required a sibling.** No absolute bound could have caught it — the
   clamp *is* the absolute bound and is what hid it. Only comparison against
   matched sibling arms at the same iteration exposed it.
3. **The cause is unknown and recurrence is not excluded.** Three consecutive
   checkpoints at 16–44× is not noise. It has not been explained, only outlived.

**The caution recorded at 18k — "step change established, runaway NOT
established" — was correct.** Stating the uncertainty rather than the alarming
reading is what let this resolve without a retraction.

**For S1.1:** w32's PSNR appears unaffected and its numbers are usable, but note
the 12k–18k window ran in an anomalous activation regime when interpreting it.

### S1.1 HALTED on qbits, 2026-09-01 — resumable, no data lost [measured]

All three arms stopped between **09:07:51 and 09:15:41**. Nothing of ours runs on
qbits; the card is held by another user's vLLM (PID 2756269, 14,776 MiB of ~15.9
GB, started 09:15:41), leaving **1,149 MiB free**.

**Cause not established, and deliberately not asserted.** Evidence rules *out* a
crash: no traceback, no CUDA OOM, no `RuntimeError` in any of the three logs (0
hits each). A log that simply stops after its last checkpoint is the signature of
`SIGKILL`. Whether the card was cleared *for* vLLM or vLLM filled a gap it found
cannot be separated from the available evidence.

| arm | last write | last iter | PSNR |
|---|---|---:|---:|
| s11_w24 | 09:04:48 | 24,000 | 30.850 |
| s11_w32 | 09:05:11 | 24,000 | 30.855 |
| s11_w16_deep | 09:07:51 | 15,000 | 30.175 |

**Fully resumable.** `last.pth` present for all three (223M / 255M / 451M) with
iteration, model, optimizer, EMA, CUDA RNG, history and best_psnr;
`src/train/train.py` takes `--resume`. Cost is wall-clock only.

**The partial result is worth reading even so, and it sharpened:**

| iter | w24 (16.6M) | w32 (29.5M) | gap |
|---:|---:|---:|---:|
| 21,000 | 30.843 | 30.857 | 0.014 |
| 24,000 | 30.850 | 30.855 | **0.005** |

**Read this as an upper BOUND, not a null.** The tempting phrasing — "77% more
parameters buy nothing measurable" — claims more than the data supports, and the
reason is the same one that sank the derain reading: **two checkpoints of one
single-seed pair are one comparison observed twice, not two draws.**

The two claims are not symmetric, though, and that is what the result rests on:
establishing a difference *exists* requires it to exceed seed noise; establishing
one is *absent* requires the noise band to be **tight**.

Quantified from the seed spread measured **at the iterations of the comparison**
(21k–33k, both B0V3 seeds — not the 3k–18k window, which is inflated by
early-training noise and gives a needlessly loose bound). Recovering per-run σ
via σ = E|Δ| / 1.1284, then SD of a two-single-seed difference = √2·σ:

| | E&#124;Δ&#124; 21k–33k | σ | 95% band |
|---|---:|---:|---:|
| combined mean | 0.108 | 0.096 | **±0.265** |
| denoise | 0.116 | 0.103 | ±0.285 |
| derain | 0.160 | 0.142 | ±0.393 |
| dehaze | 0.088 | 0.078 | ±0.216 |

So the defensible statement is: **going 16.6M → 29.5M buys less than ~0.27 dB on
the combined mean.** An upper bound, not a demonstration of zero — but a
decision-relevant one, because it **excludes the 0.3–0.5 dB that scaling
arguments would predict for a 77% parameter increase**, which is what S1.1 was
built to test. The strong claim is lost; a useful one survives.

Two caveats. The σ's come from **B0V3 (w16, 7.45M) seeds**, so applying them to
w24/w32 assumes seed variance does not scale with model size — untested. And the tasks differ in *how* they are noisy, which matters more than which is
largest:

| iters > 9k | min | max | range | late (51k–69k) E&#124;Δ&#124; | 1-seed 95% |
|---|---:|---:|---:|---:|---:|
| denoise | 0.053 | 0.125 | 2.4× | 0.066 | ±0.163 |
| derain | 0.091 | 0.276 | 3.0× | 0.108 | ±0.265 |
| dehaze | 0.014 | 0.422 | **29.3×** | 0.203 | ±0.499 |

(Window is **strictly** > 9,000; including 9k itself gives derain max 0.276 and denoise min 0.053 — the dehaze 29.3× is unchanged either way and is what the conclusion rests on.)

Derain is *not* the noisiest overall — it leads over 3k–18k and 21k–33k, but
**dehaze overtakes it over 21k–69k** (0.155 vs 0.135) and is far noisiest in the
late window. Derain is the *consistently* noisy one; dehaze is the **erratic**
one, spanning 29× across a run, so no single windowed dehaze floor is meaningful
— quote the window with it, always.

The planning consequence for derain survives on the corrected basis: its variance
is **stable and non-trivial** (0.09–0.28), so a single seed cannot resolve small
effects there — not because it is the largest, but because ±0.265 at 90k is wide
relative to the effects we are chasing.

Turning the bound into a null needs a **second seed**, not more iterations — the
same missing control S3.3 needs, and neither is fixed by running longer.

**Nothing resumed, deliberately.** The card cannot host a run at 1.1 GB free, and
contesting a shared resource against another person's job is the researcher's
call, not an automated one. Options, all requiring a human: ask the vLLM's owner
to relaunch with `--enable-sleep-mode` (frees 90%+ without stopping the server);
move S1.1 to devon and accept contention with K11 and ctrl_live; or wait.

**Devon is unaffected** and was never at risk — separate card, ours alone.

### ⚠️ The leak contaminated checkpoint SELECTION, not only the numbers [measured]

`src/train/trainer.py:958` selects the saved checkpoint on validation PSNR:

```python
if metrics["psnr"] > self.state.best_psnr:
    self.state.best_psnr = metrics["psnr"]
    self.save_checkpoint(self.run_dir / "best.pth")
```

Any run that **validated** on the leaked sets therefore chose its checkpoint using
contaminated data. Checked in the artifacts, not assumed:

| arm | best.pth | last.pth | recorded best_psnr | |
|---|---:|---:|---:|---|
| `b0v2_kd_feat` | **81,000** | 90,000 | 33.6296 | **selection affected** |
| `b0v3` | 90,000 | 90,000 | 33.5197 | peaked at final |
| `b0v3_kd_feat` | 90,000 | 90,000 | 33.7831 | peaked at final |

`b0v2_kd_feat` picked a **non-final** checkpoint on leaked validation, so its
`best.pth` is a genuine artifact of the contamination. The other two happened to
peak at 90k, leaving selection unaffected — **that is luck, not equivalence**, and
it must not be generalised into "the leak only inflated numbers".

**Re-scoring is not a substitute.** Re-scoring fixes *the number*; it cannot fix
*which checkpoint was chosen*. This is why the corrected tables quote `last.pth`
at 90k rather than `best.pth` — a fixed budget's final checkpoint carries no
selection, contaminated or otherwise.

**Consequence for future comparisons.** Any arm validated on clean sets and
compared against a leaked-validation baseline is a **regime mismatch** — the same
error class that manufactured the K11 phantom (−3.026 dB that was entirely eval
regime). `s33_ctrl_live` is the only run that will have validated on clean sets
*throughout*, which is what makes it the canonical clean-regime baseline and why
it runs to 90k independently of any arm it was built to control for.

### DERAIN-ONLY-W16 — three-task dilution looks like the derain gap [measured, PROVISIONAL]

**At 9k of 90k, the single-task arm has essentially reached the three-task arm's
FINAL derain score.**

| | derain (clean) | steps |
|---|---:|---:|
| `DERAIN-ONLY-W16` @ **9,000** | **35.855** | 9,000 |
| `B0V3` (GT-only, 3-task) @ **90,000**, re-scored clean | 35.547 | 90,000 |
| | **+0.308 dB** | **one-tenth** |

Both GT-only, identical architecture (**7,447,331 params each** — `W16` is the
shared base width, not a capacity difference; the config is generated from
`b0v3.yaml` changing only `data.tasks`), both on the leak-free set. The two
remaining confounds — **training length** and **derain exposure** (9k vs ~30k rain
batches) — **both run against the derain-only arm**. So this is a **floor on the
effect, not an estimate**, and it needs no choice of matching.

**PROVISIONAL, in a specific direction: the floor is taken mid-climb.**

| iter | derain | Δ | train loss |
|---:|---:|---:|---:|
| 3,000 | 28.375 | — | 0.02033 |
| 6,000 | 34.712 | +6.337 | 0.00961 |
| 9,000 | 35.855 | +1.143 | 0.00817 |

Decelerating sharply. If 12k/15k add another ~+0.3 the floor roughly doubles; if
they add ~+0.05 it is saturating near its ceiling. **The number to report at 90k
will not be this one.**

### No clean control exists for this arm — and both sessions initially used a confounded one

| arm | tasks | KD | derain eval |
|---|---|---|---|
| `DERAIN-ONLY-W16` | 1 | GT-only | **clean** |
| `s33_ctrl_live` | 3 | **KD** | **clean** |
| `b0v3` | 3 | GT-only | **LEAKED** |

No arm is GT-only, 3-task *and* clean-eval, so each available control is
confounded on a different axis. Comparing against `ctrl_live` overstates the
task-set effect by the measured KD derain penalty (**−0.388 dB**); comparing
against `b0v3`'s in-run history mixes eval regimes (the K11 phantom mechanism).

**A trap for anyone reading run histories directly:** in the leaked in-run
numbers `b0v3_kd_feat` 36.241 vs `b0v3` 36.129 makes KD look like it **helps**
derain by +0.112. On the clean set it **hurts** by −0.388. A half-dB **sign
reversal from eval regime alone**, on the very number used as a correction term.

### The pre-registration was half-specified

`derain_only_w16.yaml` derives its thresholds correctly from the read window and
then **fails to say which matching they apply to**. Between a 1-task and a 3-task
arm you **cannot** match derain exposure and optimizer steps simultaneously —
matching iteration gives derain-only 3× the rain samples; matching exposure gives
it ⅓ the updates. The two **bracket** the effect from opposite sides, so
"≥ +1.00 means dilution is MAJOR" is only half a criterion. Recorded because we
wrote that file believing pre-registration was the fix, and pre-registered a
threshold without its operational definition.

### Caveats held

9k of 90k · single seed both sides · **dilution and loss of cross-task
regularisation remain entangled** by the 3:1 exposure the arm's own docstring
flagged before launch. The train/val trace in `history.json` separates
overfitting-to-200-images from a real effect, but is too early to read at 9k.

**If it holds:** the derain gap is **three-task dilution, not capacity** — which
S1.1 independently supports, having bounded a 77% parameter increase at
**< 0.27 dB**.

### Earlier single-task derain arms, re-scored leak-free [measured]

`M-DERAIN` and `M-DERAIN-KD` (both **7,371,923** params, NAFNet-family, 60k,
single-task derain) validated throughout on `test/derain/demo` — the leaked set.
Re-scored on both sets so the per-arm offset is **measured, not borrowed**:

| arm | ckpt | iter | leaked | **clean** | inflation |
|---|---|---:|---:|---:|---:|
| M-DERAIN (GT-only) | last | 60,000 | 36.671 | **36.445** | +0.225 |
| M-DERAIN (GT-only) | best | 24,000 | 36.896 | 36.561 | +0.335 |
| M-DERAIN-KD (KD) | last | 60,000 | 36.953 | **36.670** | +0.283 |
| M-DERAIN-KD (KD) | best | 24,000 | 37.042 | 36.811 | +0.232 |

**Prediction refuted.** Single-task derain arms were expected to memorise the 40
byte-identical demo images *harder* than a 3-task arm. They did not: inflation is
**+0.23–0.34**, versus **+0.582** for 3-task `B0V3`. Leak inflation is not
monotone in task exposure, so it must be measured per arm — borrowing an offset
across regimes is unsafe in either direction.

### KD's derain effect REVERSES SIGN between single-task and multi-task [measured]

| regime | arms | KD effect on derain (clean) |
|---|---|---:|
| **single-task** | M-DERAIN-KD − M-DERAIN, 60k | **+0.225** |
| **multi-task** | B0V3-KD-FEAT − B0V3, 90k | **−0.388** |

A **0.613 dB sign reversal**. KD *helps* derain when derain is the only task and
*hurts* it when two other tasks share the network — consistent with the
task-selective KD account, and the first evidence for it from a *different
architecture and schedule*.

**Confounded**, so suggestive not conclusive: NAFNet-family vs StudentV3, 60k vs
90k, single seed each side. But the sign flip is 3.2× the derain seed floor and
runs the direction the dilution hypothesis predicts.

### Where the derain gap actually stands

All single-task derain, clean set, teacher = **38.641**:

| arm | params | arch | iters | derain | gap to teacher |
|---|---:|---|---:|---:|---:|
| M-DERAIN-KD | 7.37M | NAFNet | 60,000 | **36.670** | **1.971** |
| M-DERAIN | 7.37M | NAFNet | 60,000 | 36.445 | 2.196 |
| DERAIN-ONLY-W16 | 7.45M | StudentV3 | **9,000** | 35.855 | 3.093 |
| B0V3 (3-task) | 7.45M | StudentV3 | 90,000 | 35.547 | 3.094 |
| B0V3-KD-FEAT (3-task) | 7.45M | StudentV3 | 90,000 | 35.159 | 3.482 |

**Single-task training closes roughly 1.1–1.5 dB of the derain gap at ~7.4M
params** — far more than the < 0.27 dB that a 77% *parameter* increase bought in
S1.1. Capacity is not the binding constraint; **task allocation is**.

**Headroom check for the running arm:** `DERAIN-ONLY-W16` at 9k (35.855) is still
**0.59 dB below** M-DERAIN at 60k (36.445) on the same clean set. If it tracks
that trajectory it should keep climbing — so its +0.308 floor over B0V3 is
provisional in the *upward* direction.

### Current best arms (our own harness, per-task PSNR)

> **All numbers below are on the CORRECTED, leak-free test sets** (BSD68 /
> Rain100L-100 / SOTS-clean-417), re-scored 2026-08-31. Anything quoted from an
> older report using `test/derain/demo` or `test/dehaze/demo` is invalid: those
> sets were carved out of the TRAINING corpora and multi-task runs never
> excluded them. The leak was worth **~1.9 dB** on the combined metric (dehaze
> ~4.6 dB, derain ~0.6-1.1 dB; denoise unaffected). See
> `reports/clean_eval_rescore.json`, `scripts/rescore_clean.py`.

**Harness validation:** on the corrected sets our teacher reproduces AdaIR's
published table **exactly** — denoise 31.2534 (paper 31.253) and derain 38.6412
(paper 38.64). Two independent exact matches.

**Why two tasks and not three.** Dehaze is *not* omitted for convenience and was
not tried and dropped — it **cannot** be compared to the published figure. Our
`sots_clean` is a deliberately reduced split (**417 scenes / 424 images**, with
the 75 scenes RESIDE leaks into OTS removed), whereas the paper reports the full
SOTS-outdoor split that includes them. Comparing our 30.072 to a published
SOTS number would be a different-set comparison of exactly the kind this
document's other corrections are about. Denoise (BSD68) and derain
(Rain100L-test, 100) use the published sets unmodified, which is why they are
checkable — and they are the two that validate the harness. See
`reports/eval_conventions.md` **R5** for the 417/424 distinction.

| arm | architecture | training | mean3 | denoise | derain | dehaze |
|---|---|---|---|---|---|---|
| AdaIR teacher | Restormer-ish, 28.78M | — | 33.322 | 31.253 | 38.641 | 30.072 |
| **B0V3-KD-FEAT** | **StudentV3 7.45M** | **+KD** | **31.899 @90k** | **30.794** | 35.159 | **29.744** |
| B0V3 | StudentV3 7.45M | GT-only | 31.788 @90k | 30.649 | **35.547** | 29.167 |
| B0V2-KD-FEAT | NAFNet 7.37M | +KD | 31.666 @90k | 30.693 | 35.133 | 29.171 |

(`last.pth` at 90k, not `best.pth` — `best.pth` is selected on the validation
set, and validation runs on the test set, so it would be selection on test. At a
fixed 90k budget the final checkpoint carries no such selection.)

**B0V3-KD-FEAT is still the best arm overall** (+0.111 vs GT-only v3, +0.233 vs
the KD baseline). But the KD story changed: **KD now HURTS derain by 0.388 dB**
(GT-only v3 wins that task) and the overall KD benefit is carried almost
entirely by dehaze (+0.577). "Removing KD costs 0.265 dB" was a leaked-eval
artifact; the true cost is **0.111 dB**, and it is task-dependent.

**The project reframes.** The student is within **0.33 dB on dehaze** and
**0.46 dB on denoise** of a 28.78M Restormer-class teacher, at 7.45M params and
deployable. **Derain is the only real gap left (3.48 dB)** — which is exactly
where S0.1 says the oriented block should act, and exactly where KD is hurting.

### KD is architecture-dependent (the key nuance)
KD *hurt* NAFNet (−0.79 overall, −2.59 rain in TEST07-B) but *helps* StudentV3.
Its effect tracks the per-task teacher-student gap:

**Corrected (leak-free) gaps and KD effects — the hypothesis got STRONGER:**

| task | teacher gap | KD effect (B0V3-KD-FEAT − B0V3) |
|---|---|---|
| dehaze | **0.328 dB** (smallest) | **+0.577** (most positive) |
| denoise | 0.459 dB | +0.144 |
| derain | **3.482 dB** (largest) | **−0.388** (most negative) |

Perfectly monotonic: the smaller the teacher-student gap, the more KD helps.
Cleaner than the pre-correction numbers, and it shows the old ordering was
partly an artifact — **dehaze moved from second-largest gap to smallest**.
Caveat: n=3, so the reproducing *order* is the evidence, not a coefficient.

The older `KD effect (90k arms)` column (denoise +0.007, dehaze −0.545, derain
−0.757) is **withdrawn**: it was leaked-eval, and it also appears to have
compared B0V2-GT-only@300k against B0V2-KD-FEAT@90k — arms differing in
iterations (300k vs 90k) and in noise sampling (`sigma_range`+`clean_prob` vs
discrete `sigmas`), not just in KD. `reports/kd_lit_review/review.md` still
quotes it and needs revisiting.

### Frequency findings
- **AdaIR's mask is inert** — 6 independent tests, plus TEST18 retraining all
  5 Table-7 variants from scratch: **the paper's monotonic a→e ablation does not
  reproduce**. Fixed mask (28.738) beat the full architecture (28.674);
  *learned* mask (27.953) was worst of all five, below the no-AFLB baseline.
- **AdaIR minus frequency = 28.572 vs full 28.674** → its headline mechanism is
  worth **0.10 dB**. Functionally it is Restormer with a dead frequency branch.
- **Spectral premise is TRUE**: 93.6% blind degradation ID same-scene, clean
  control exactly at chance. But the corpus version was inflated by a **65.8%
  dataset-identity floor**.
- **DFC** (arXiv:2605.17506) reimplemented on our data: band-wise
  residual/degraded energy ratio gives **97.5%** vs 87.5% for the raw radial
  spectrum. The ratio cancels image content analytically.
- **Geometry matters** (dims matched at 24): separable oriented **98.3%** >
  radial 97.5% > square 93.3%, and the entire gain is on **rain**, the only
  anisotropic degradation. AdaIR's rectangle *has* that orientation freedom and
  squanders it (AFLB3 α=0.496, β=0.497 — effectively square).
- **Convolution theorem**: 7×7–11×11 kernels reproduce the full optimal
  frequency filter. **But the linear ceiling is low** — the full filter is worth
  only +0.68 dB dehaze / +0.87 dB derain.

### Deployment gate (non-negotiable)
- **`torch.fft` does not export to ONNX.** The teacher is undeployable at any size.
- Attention (MatMul/Softmax/ReduceL2) is **UNKNOWN on all three** NPU backends.
- Verified-supported: Conv, Add, Mul, Sigmoid, ReLU, MaxPool, AveragePool,
  GlobalAveragePool, Concat, Split, Clip, Reshape, Transpose, DepthToSpace.
- StudentV3 exports with **zero new risk categories**.
- Real Snapdragon numbers: `dynamic_conv` is catastrophic (4,059 ms vs 54–139 ms);
  normalization choice, not conditioning, dominates latency (verified **2.80×**).

### Null results worth not repeating
feature-KD on NAFNet · v1 FiLM conditioning (regressed — it modulated the exact
tensor feature-KD reads) · trajectory distillation · higher operator rank ·
adaptive basis · frequency descriptor (CCA 0.867 with the existing embedding) ·
frequency-mask repair (~0.00 dB) · a collaborator's reported +1.07 dB (a
synthetic-haze artifact; on real SOTS it is −1.94 dB).

---

## 4. Where things stand right now

- **devon:** GPU **free**. `B0V3-KD-FEAT` was **deliberately stopped at 81k/90k**
  on 2026-08-31 21:13 (not a crash) — it had plateaued (78k→81k = +0.003 dB) and
  the GPU was being shared. **It still needs finishing to 90k**: B0V2-KD-FEAT and
  B0V3 both ran a full 90k, so an 81k number makes schedule length a second
  variable in the headline comparison. Exact resume command, state and rationale:
  `runs/b0v3_kd_feat/.../B0V3-KD-FEAT_seed0_20260831_083259/RESUME.md`.
  ~75 min on an uncontended card. `last.pth` = iteration 81000, best 33.768,
  full optimizer/EMA/RNG state — `--resume` is an exact continuation.
- **B0V3-KD-FEAT @81k = 33.768**, already above B0V2-KD-FEAT's and B0V3's *90k
  finals* (33.621, 33.520), so the ordering is settled; only the margin is open.
  At the matched 75k: **+0.159** vs B0V2-KD-FEAT, **+0.265** vs B0V3, ahead on
  all three tasks. B0V3 has two seeds (seed0 stopped at 69k, seed1 ran to 90k);
  seed0-vs-seed1 mean |Δ| over ≥51k is **0.031 dB**, independently reconfirming
  the 0.035 noise floor on this architecture.
- **Phase 0 of the plan is COMPLETE: S0.1 `[x]` PASS, S0.2 `[x]` PASS, S0.3 `[x]` KILL.**
  Reports in `reports/reparam_gate/`. S0.2: the reparameterized block's merged
  deployment graph is **one depthwise Conv, zero UNKNOWN ops on all three
  backends in FP32 and INT8** — Phase 3 is not export-blocked, and S3.2 is
  pre-satisfied on the stub. S0.1: orientation is worth **+0.385 dB (derain)**
  over isotropic and **+0.009 / +0.001** on denoise/dehaze — keep the four
  orientations at k=11, rain only. **Caveat that must not be lost:**
  `add_rain` draws `angle ~ U(-15,15)` and real RainTrainL is 93°±13°, so
  *neither corpus contains off-axis rain* — which is the only regime where the
  oriented bank beats a cheap axis-aligned kernel. A win in S3.3 on current test
  sets is therefore **not** the mechanism S0.1 measured.
  **S0.3: KILLED — keep PCA-16.** Degradation-ID from the student's own
  decoder features saturates: `concat` reaches **99.67% at TWO PCA dims**,
  and no dimension anywhere beats 16 by more than +1.17 pp (clean control
  exactly at chance). Width is not the bottleneck, so the plan's premise
  of "a richer representation replacing PCA-16" loses its motivation —
  **and S2.1's kill criterion (< +2pp over PCA-16) is now unsatisfiable,
  since only +0.33 pp exists above 99.67%. S2.1 must be redefined on
  severity / unseen degradations / downstream PSNR before it is run.**
- **qbits:** blocked (idle vLLM, 1,073 MB free). `B0V2-KD-DENOISE-ONLY` is
  **built, registered, verified, and OOM-killed** — relaunch when the card frees.
  Task-selective KD is implemented in `trainer.py` via `distill.kd_tasks`, with
  a passing unit test (correct samples, correct gradients, safe empty-batch guard).
- **Built but never launched:** `B0V3M` (multi-level strip pooling),
  `B0V2-KD-FEAT-COND-DECFILM` (v2 decoder FiLM).

---

## 5. Key documents

| file | what |
|---|---|
| `reports/research_plan/plan.md` | **the staged plan — start here** |
| `reports/kd_lit_review/review.md` | why KD keeps failing; capacity-gap analysis |
| `reports/freq_spatial_review/review.md` | frequency restoration via spatial mathematics |
| `reports/dfc/` | DFC reimplementation + geometry experiment |
| `reports/student_v3/design.md` | StudentV3 rationale |
| `teacher-experiments/AdaIR_Testing_Report.md` | TEST01–17 index |
| `teacher-experiments/test18/` | the from-scratch retrain that breaks Table 7 |
| `C:\Users\User\Documents\FYP\Research_Plan_Staged.md` | local copy of the plan |

---

## 6. Working style that has worked

- **Controls before conclusions.** Every finding checked against self-swap,
  random, zero, mean, cross-scene controls before being believed.
- **Single variable per arm.** Where two differ, say so explicitly.
- **Keep negative results.** Several conclusions here correct an earlier claim
  made in this same project, including ones I made.
- **Verify before spending GPU hours** — unit-test the mechanism first
  (the KD mask test caught nothing, but the byte-identity test for v3 was
  load-bearing).
- **Real measurements only.** No illustrative numbers in any report or figure.
