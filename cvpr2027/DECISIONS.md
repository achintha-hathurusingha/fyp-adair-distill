# Decision log

Every significant decision taken on this project, with the reasoning at the time, what it
cost, and what would overturn it. Written so a reader can judge the decisions rather than
just their outcomes. Newest first within each section.

---

## A. Strategic

### A1. Abandon the architecture paper (2026-09-06)

**Decision.** Stop pursuing an architectural contribution. Reframe the paper as an audit
of what all-in-one restoration benchmarks measure, plus a deployable corrected baseline.

**Why.** The architecture record is zero for five:

| attempt | result |
|---|---|
| DFMG frequency mining | dehaze mean +0.333 over 3 replicates, one inside its floor; derain a clean null at n=3 |
| fixed oriented basis (DCFNet-style) | regressed derain -0.18 to -0.26 dB over six checkpoints |
| Separable Band Gate | +0.071 dB mean -- nothing |
| per-task decoder FiLM | degraded derain monotonically, stopped at 15k |
| DFMG dehaze magnitude | did not replicate (+0.404 / +0.184 / +0.410) |

Every positive PSNR effect we hold traces to model **width** and **knowledge
distillation**, neither of which is a contribution. A hostile review of our own records
scored the current framing 3/10.

**What makes the alternative viable.** The three diagnostic findings are *deterministic*
-- an inert mask, a content-verified dataset overlap, a failed ONNX export. None carries
the seed-noise risk that sank the empirical claims, and the evidence is already collected.

**What would overturn it.** If the SOTS overlap does not generalise beyond AdaIR, the
audit shrinks to a single-model observation and this decision needs revisiting. That
measurement is running first for exactly this reason.

### A2. Do NOT switch the distillation teacher to a newer model (2026-09-06)

**Decision.** Keep AdaIR as the teacher despite it no longer being state of the art.

**Why.** Four reasons, in order of weight:
1. **No weights exist.** FIT (arXiv 2608.06832, Aug 2026) ships no code, no checkpoint;
   QuaHaarIR is a non-peer-reviewed Research Square preprint with zero GitHub repos.
2. **It would invalidate all 14 clean re-scored arms**, every one of which used
   `adair3d`, restarting the empirical work with 9 weeks left.
3. **Our own data predicts a stronger teacher distils worse.** Measured ordering:
   teacher-student gap 0.328 dB -> KD +0.577; gap 3.482 dB -> KD -0.388. A better teacher
   means a larger gap, which is the regime where KD hurts.
4. **Contribution C is about AdaIR specifically.** Switching removes the finding rather
   than strengthening it.

**Correction recorded.** QuaHaarIR was initially cited here as evidence AdaIR had been
superseded. It is an unrefereed preprint targeting a Q2 mathematics journal and was
over-weighted. The claim "AdaIR is no longer SOTA" rests essentially on FIT alone -- one
month old, no code, no independent verification.

### A3. Use newer methods as audit subjects, not teachers (2026-09-06)

**Decision.** Download released 3-task checkpoints and evaluate them, rather than distil
from them.

**Why.** It directly answers the strongest reviewer objection ("you audited a dated
model") using evaluation time rather than training time. Seven independently-trained
methods are now on disk, three from CVPR 2025 / AAAI 2026.

### A4. Finish running arms before starting new training (2026-09-06)

**Decision.** No new training arms until S13-DW, S15-NOSTRIP and S16-NODCP complete. All
new work in the interim is evaluation-only.

**Why.** Compute is no longer the constraint -- ~9 weeks at ~2.5 arms/day is far more
capacity than the plan needs. Analysis and writing are the constraint, and the highest
value work available (the overlap audit) needs no training at all.

### A5. Venue corrected from ICLR to CVPR 2027 (2026-09-06)

ICLR 2027 closes 18 Sept (abstract) / 25 Sept (paper) 2026; 11 November falls inside its
*rebuttal* window. The target is CVPR 2027 (Seattle, June 2027), trackers reporting
abstract ~7 Nov / paper ~13 Nov 2026 -- provisional, official CFP not yet published.
Research was initially done against ICLR on the stated venue and had to be redone.

---

## B. Scientific findings and retractions

### B1. RETRACTED: "first student to beat the teacher on any task" (2026-09-05)

Seed 0 of S11-W24-KD beat the teacher on dehaze by +0.300 dB. **Seed 1 came in 0.261 dB
below it.** Mean over both seeds is 30.092 against the teacher's 30.072 -- a tie.
The supportable claim is that the student **matches** the teacher on dehazing.

### B2. The reproducibility floor was wrong for late training (2026-09-05)

The two seeds of an identical configuration differ by **0.561 dB on dehaze at 90k**. Every
claim in this project had been judged against **0.203**, measured in the 51k-69k window.

**Consequence, not yet fully worked through:** several claims judged "outside floor" are
marginal or inside noise against the corrected value -- including the norm-swap result
(-0.466 dB), which was one of the few places a mechanism was predicted in advance and
confirmed. **Every dehaze claim needs re-auditing against a late-training floor.** This is
an open action, not a completed one.

### B3. AdaIR's frequency module never executes (2026-09-05)

`rate_conv` emits 0.4997-0.5004 across fre1/fre2/fre3 -- sigmoid of approximately zero,
i.e. still at random initialisation after 149 epochs, exactly as the zero-gradient defect
predicts. Mask half-width floors to 0; FFT and IFFT cancel with round-trip error 2.4e-07.

**The stronger form of the claim, and how it was earned.** The released checkpoint
reproduces AdaIR's published table through our harness on all three tasks (31.2534 /
38.6412 / 31.0626 against 31.2533 / 38.64 / 31.06). Because the released checkpoint *is*
the paper's checkpoint, the published results were themselves obtained with the module
inert.

**Consequence for our own work:** every KD arm distilled from a teacher with no working
frequency path. "Distilling frequency knowledge" was never possible -- which retroactively
explains every frequency-block null we measured.

### B4. ~1 dB of published SOTS dehaze is training data (2026-09-05)

76 of 500 SOTS-outdoor test images have scenes in RESIDE-OTS training, verified by
**content** (normalised cross-correlation 1.0000), not filename. Measured:

    FULL     n=500  31.0626   (AdaIR paper: 31.06)
    DISJOINT n=424  30.0719
    OVERLAP  n= 76  36.5901   -- +6.5182 dB memorisation advantage

The arithmetic beforehand predicted the overlapping images would average ~36.6 dB;
measured 36.5901. The prediction was replaced by measurement rather than left as
inference.

### B5. Earlier retractions (2026-09-03 to 09-05)

- **DFMG derain +0.230** -- the control had been OOM-killed and resumed. Against a fresh
  control the effect is -0.060, inside the floor. Retracted.
- **"Capacity turns over, w24 beats w32"** -- the difference was 0.089 dB, 6-9x inside
  noise. Retracted. Later *re-opened*: the original comparison used `B0V3 seed1`, the
  dehaze outlier already withdrawn as a comparator, and against the correct control the
  width effect at GT-only is +0.499 dB with all three tasks outside their floors.
  **A withdrawn baseline stayed in use after its withdrawal.**
- **"0.84 dB dehaze run-to-run swing"** -- seed1 identified as the outlier; honest
  same-config spread was ~0.02 dB at the time. Withdrawn.
- **"Real-world generalisation"** -- traced to one line of screen-compositing code that
  anti-correlates rain with luminance. An artifact.
- **DFMG dehaze magnitude** -- three replicates give +0.404 / +0.184 / +0.410; one lands
  inside the floor. The "+0.404, ~2x floor, reproduced" statement is corrected to a mean
  of +0.333 with the per-run magnitude unestablished.

---

## C. Experimental design

### C1. Two arms rather than one, so the block is isolated (2026-09-05)

S13-DW changes only the recipe (derain sampling weight); S14-DWF adds the block on top.
S14 minus S13 isolates the architecture. This was a direct response to the SBG arm, which
changed the block **and** the teacher simultaneously and could therefore attribute nothing.

### C2. S14-DWF restarted, then stopped (2026-09-05/06)

**Restarted** at 6k because the degradation classifier the FiLM conditions on had no
supervision -- `aux_weight` was never set, making the block a generic 3-channel
squeeze-excite gate rather than per-task conditioning. Verified the fix fired (`aux 0.833`
at 40 iterations, below ln(3)=1.099 chance) before spending a GPU-day, per the DFC lesson.

**Stopped** at 15k because derain degraded monotonically across all five checkpoints
(-0.337 -> -0.763). Treated as signal rather than noise on **shape**: a monotone trend
across five consecutive points, versus the oscillation-without-direction that
characterises this project's noise.

**Explicitly not established:** five checkpoints of ONE run pair, no second seed, block and
auxiliary loss changed together, stopped at 17% of schedule.

### C3. Ablations based on the two-seed control (2026-09-06)

S15-NOSTRIP and S16-NODCP are built on `s11_w24_kd.yaml` rather than the newer S13 recipe,
because S11-W24-KD is the **only** arm with two seeds -- so the bar is a measured spread
rather than a borrowed floor.

### C4. A correction I made to my own reading (2026-09-06)

I reported that S13-DW's dehaze delta had "turned into a real cost" at -0.501. It had not:
the delta oscillates over a 1.238 dB range with no direction, wider than the 0.561 seed
spread, and both arms' absolute curves are rising. Calling a trend from one checkpoint of
a noisy delta is the exact error documented elsewhere in this record.

---

## D. Infrastructure

### D1. Repo relocated under FYP/Workspace/Achintha, with a symlink (2026-09-05)

Same-filesystem atomic `mv` so the running process's working directory followed the inode
and training was not interrupted, plus a symlink at the old path because dozens of scripts
hardcode it. Verified training survived by same-PID continuity and advancing CPU time --
not by log mtime, which only updates every 3000 iterations.

### D2. Dashboard rebuilt twice (2026-09-05/06)

Now light-themed, with every arm plotted against its control and the noise band being the
**control's own seed-to-seed disagreement at the same iteration** rather than a borrowed
floor.

**Four separate bugs, all of the same class:** the dashboard silently under-reported
running jobs. A remote payload passed through `repr()` so escape sequences reached the
remote Python as text; a liveness window shorter than the slower GPU's checkpoint interval;
a duplicate arm-name collision where a stale run dir won; and a deprecated generator
writing the same file as the live one. A monitor that fails silently is worse than one that
crashes -- all superseded generators now refuse to run.

### D3. Cooperative GPU kill-switch, and the trap it became (2026-09-04)

A flag file let any user reclaim the shared GPU without sudo. The flag lived in `/tmp`,
which has the sticky bit, so our process could not delete another user's flag; the removal
failed silently and a stale flag killed two freshly-started arms 90 seconds in. Fixed by
moving the flag to a directory we own and adding a stale-flag guard. **A safety mechanism
that cannot reset itself is a booby trap.**

### D4. `pkill -f` is banned in this project

It has repeatedly matched the command line of the very shell issuing it, killing our own
SSH session and, on one occasion, the wrong process. All process termination is PID-based.

---

## E. Methodological rules adopted, each from a failure

1. **Windowed reproducibility floors**, and now late-training floors specifically (B2).
2. **Fresh-control discipline** -- never compare against an interrupted or resumed arm (B5).
3. **The byte-identical default-off check** -- if treatment and control produce identical
   numbers, the treatment did not fire. Caught an inert loss whose config key was silently
   dropped by the config builder.
4. **Verify a loss fires before spending a GPU-day** (C2).
5. **A degenerate-parameter self-check** for any adaptive-versus-static oracle.
6. **No single-checkpoint or single-pair claims** -- single-draw CV is 0.756.
7. **Eval-root verification before any PSNR comparison** -- the demo sets were 100%
   training data and inflated derain by +1.08 and dehaze by +4.58 dB.
8. **Component-existence check against the source tree** before a claim enters a
   contribution list -- a "softmax-free LKA refine stage" was listed as a contribution with
   no such module anywhere in `src/`.

---

## 2026-09-06 — DFPIR and HOGformer did not "compile pending"; they FAILED

**What we believed.** Figure 2 and the audit table carried DFPIR and HOGformer as
exporters awaiting a latency measurement. A detached finisher was supposedly polling them.

**What is true.** The finisher is not running and left no log. Querying the two job IDs
directly:

| method | job | status | message |
|---|---|---|---|
| DFPIR | `j574znzn5` | **FAILED** | Conversion to context binary failed with exit code 15 |
| HOGformer | `jp41q4q2p` | **FAILED** | Internal compiler error |
| BioIR | `jpr0kdkkp` | SUCCESS | (3701.034 ms, already in the table) |

Both failed at QNN context-binary conversion on a Galaxy S24, from a clean ONNX export at
(1,3,256,256).

**Decision: do NOT reclassify them as architectural failures yet.** Neither message names
an operator. The audit's own protocol says a failure is pushed through alternatives before
being called a property of the network, and the same discipline that governs our PSNR
claims applies here: one draw is not a result. "Internal compiler error" is exactly the
shape of a toolchain fault.

**Action taken.** Four jobs resubmitted -- each model against both QNN context-binary and
TFLite (`reports/aihub_retry_jobs.json`), with a detached poller that profiles anything
that compiles (`reports/aihub_retry_results.json`).

- Both runtimes fail -> reproducible, report as **"exports to ONNX, does not compile for
  the NPU"** -- a third category, distinct from "cannot be exported at all".
- TFLite succeeds -> the model does reach the device; the QNN failure was tooling, and
  they stay exporters with a real latency.

**Why this matters to the paper.** If it holds, the headline count changes and gets
stronger, not weaker: of ten published all-in-one methods, four export, but only **two**
(PromptIR 2023, BioIR 2025) are demonstrated running on the NPU. Figure 2's caption
currently says "4 export and 6 fail" and would need a three-state encoding.

**Not yet changed:** Figure 2 and `export_audit_ten.json` still show these two as pending.
They will be corrected from the retry results, not from this single failure.

---

## 2026-09-07 — The frequency block was never null. We measured it against the wrong yardstick.

**Trigger:** direction to resume frequency-domain work. Before designing anything new, the
five prior "null" frequency results were re-examined.

### 1. Same-seed training is bitwise reproducible

CLAUDE.md trap #2 says "same-seed runs diverge (determinism is half-applied in
seeding.py)". **That is wrong.** Two B0V3 runs at seed 0, launched four days apart into
different output roots (`runs/b0v3/` and `runs/b0v3_s0_clean/`), agree to

    max |diff| = 0.000000 dB over 23 shared iterations

Supporting probes: the student's forward+backward is bitwise identical across
constructions with and without `torch.use_deterministic_algorithms`, and reports no
nondeterministic kernel. The data pipeline keys augmentation to the sample index
(`np.random.default_rng((base_seed, idx))`), so it is immune to worker ordering.

What actually varies is **seed to seed** (denoise finals 30.5720 / 30.6490 / 30.5913,
spread 0.077 dB). The reproducibility floors are cross-seed quantities. They were correct
for what they measured and were applied to something else.

### 2. Applying a cross-seed band to a paired design destroyed a real effect

Because same-seed training is exact, treatment vs control at the SAME seed is a **paired**
comparison with zero run-to-run noise; the only residual is eval wobble across nearby
checkpoints. Re-analysed that way, B0V3-DFMG seed 0 vs B0V3 seed 0 over 13 matched evals
(54k-90k), both on clean roots:

| task | paired delta | per-eval SD | t (naive) | t (block-of-4) | sign consistency |
|---|---:|---:|---:|---:|---:|
| **dehaze** | **+0.4196 dB** | 0.2113 | 7.2 | **11.1** | 12/13 |
| **derain** | **-0.1046 dB** | 0.0289 | -13.0 | -10.6 | 13/13 |
| denoise | -0.0004 dB | 0.0041 | -0.4 | -0.2 | 6/13 |

Previously judged "inside noise" by comparing +0.42 against the +/-1.301 **cross-seed**
dehaze band. The second DFMG run (`b0v3_dfmg_fresh`, seed 0) independently shows +0.393
against the same control.

**Control for a real confound:** `DataLoader(shuffle=True)` is built with no `generator=`,
so its sampler seeds itself from the global torch RNG -- and one extra global draw
reshuffles the entire epoch (verified). An architecture that consumes a different number
of init draws would therefore get different data from its control. Checked for this pair:
`b0v3.yaml` and `b0v3_dfmg.yaml` leave the global RNG in the identical state after model
construction, so the shuffle matches. **This must be pinned explicitly regardless** -- it
is luck, not design.

### 3. What this does and does not license

It does NOT yet license "the frequency block works". It is one seed. The paired design
removes run-to-run noise, which is genuinely zero, but cannot rule out that seed 0
responds favourably. **The decisive test is the same paired comparison at a second seed**,
for which the clean control already exists (`runs/b0v3_s2`, seed 2, clean roots).

**Decision: queue B0V3-DFMG seed 2 behind the running S11-W24-KD seed 2**, paired against
`b0v3_s2`. One run, ~12h, and it either replicates +0.42/-0.10 or it does not.

**Also to fix, separately:** CLAUDE.md trap #2's wording, and the inventory line calling
B0V3-DFMG-DFC's loss inert -- `dfc_last` is logged and decreasing, so it ran. The arm that
never ran its DFC loss is **DFMG-V2**, which has no `dfc` key at all.

---

## 2026-09-07 — Online (live-teacher) distillation: measured feasibility

**Question raised:** we have only ever done offline KD against a frozen teacher. Can we do
online distillation, where teacher and student train together?

**How the teacher is held today.** `FrozenTeacher` is `eval()`, `requires_grad_(False)`,
every forward under `@torch.no_grad()`, and it raises if put in training mode. The trainer
also runs the teacher forward under `autocast(enabled=False)`. That last detail turns out
to be load-bearing.

### Measured on the 4090, at the ACTUAL recipe (patch 128, batch 16)

An earlier probe used 256x256 fp32 and was ~8x pessimistic; these are at the real settings.

| scheme | VRAM | + student (3.16) | verdict |
|---|---:|---:|---|
| frozen AdaIR (what we run today) | 2.50 GB | 5.66 GB | current |
| **live AdaIR, batch 16** | **OOM** | -- | **impossible** |
| live AdaIR, batch 4 | 13.46 GB | -- | recipe-breaking |
| live AdaIR, batch 2 | 7.04 GB | -- | recipe-breaking |
| AdaIR with last **2** blocks live (0.47M of 28.78M) | 13.88 GB | 17.04 GB | feasible |
| AdaIR with last 3 blocks live (0.95M) | OOM | -- | no |
| **two peer students, mutual (DML)** | **6.23 GB** | n/a | **comfortable** |

**Fully live AdaIR is ruled out by measurement**, not by estimate: ~3.4 GB per sample, so
~54 GB at batch 16 against 24.5 GB of card. Two independent obstacles, either fatal:

1. **`torch.fft.fft2` rejects bfloat16.** A trainable AdaIR cannot share the student's bf16
   budget -- forward, backward and Adam state are all fp32. This is precisely why the
   trainer already wraps the teacher forward in `autocast(enabled=False)`.
2. Activation memory for the frequency path is ~5.5x the frozen cost even when only the
   last two blocks carry gradients.

Gradient checkpointing (~4x saving) could bring fully-live to roughly 13 GB, but it means
modifying vendored third-party code and running ~2x slower.

### Is it aimed at the right problem?

Our gaps are denoise -0.308, derain -2.498, dehaze -0.065. Measured as the fraction of the
teacher gap that KD actually closes, paired at the same seed:

| task | teacher gap | KD gains | fraction closed |
|---|---:|---:|---:|
| dehaze | 1.287 | +1.446 | **112%** (student passes teacher) |
| denoise | 0.52-0.68 | +0.21 | ~35% |
| **derain** | **2.755** | **+0.308** | **11%** |

And derain's failure is not task dilution: single-task `DERAIN-ONLY-KD` beats
`DERAIN-ONLY` by only +0.047 dB. **The teacher's derain knowledge does not transfer through
frozen KD, diluted or not.** That is the honest motivation for an adaptive teacher. Note the
raw correlation between teacher gap and KD benefit over our 4 paired points is +0.058 --
i.e. nothing -- so the capacity-gap law is NOT claimed here; only the per-task fractions
above, which are directly measured.

### Decision

**Not pursuing a live AdaIR.** Fully live does not fit; the only variant that fits unfreezes
0.47M of 28.78M parameters (1.6%, the refinement and output stages) at 5.5x the memory. That
adapts the teacher's output stage, not what it knows about rain, so it is a large cost
against the wrong mechanism.

**Two-peer mutual learning (DML) is feasible and cheap** -- 6.23 GB, no recipe change, no
vendored-code surgery, and both peers stay NPU-legal, which suits the paper's deployability
thesis. Equal-capacity peers are the regime DML was designed for. It is speculative for
derain, since it injects no AdaIR knowledge at all, but it is one run and it is paired.

**Deadline context:** CVPR 2027 is ~13 Nov 2026, about two months out, and the paper is
already reframed as audit + deployable baseline. Any new training line is a side bet, not a
dependency. Recorded here so the option is costed rather than re-litigated.

---

## What AdaIR's training actually costs — paper, code, and our own measurement

Audited 2026-09-18, because the claim "AdaIR needs 4 GPUs, ours needs 1" was about to
go into the writeup. Three sources, kept deliberately apart, because they do **not** all
say the same thing and only two of them support the claim.

### 1. The paper states no hardware at all

arXiv 2403.14614, *AdaIR: Adaptive All-in-One Image Restoration via Frequency Mining and
Modulation*. The implementation details give the recipe:

* "batch size of 32 in the all-in-one setting, and a batch size of 8 in the single-task setting"
* "cropped patches sized at 128x128 pixels are provided as input"
* "over the course of 150 epochs"
* "Adam optimizer (beta1=0.9 and beta2=0.999)", "learning rate of 2e-4", "L1 loss function"
* 28.77M parameters, 147.45G FLOPs at 256x256x3

It **never names a GPU model or a GPU count**. So "AdaIR needs 4 GPUs" cannot be cited to
the paper, and must not be written as if it can.

### 2. The released code defaults to 4 GPUs — and that is how batch 32 is reached

| file | line | setting |
|---|---|---|
| `third_party/AdaIR/options.py` | 9 | `--batch_size` default **8**, help: *"Batch size to use per GPU"* |
| `third_party/AdaIR/options.py` | 34 | `--num_gpus` default **4** |
| `third_party/AdaIR/train.py` | 63 | `pl.Trainer(devices=opt.num_gpus, strategy="ddp_find_unused_parameters_true")` |

8 per GPU x 4 GPUs = **32**, exactly the paper's stated all-in-one batch. The 4-GPU default
is not incidental — it is the mechanism by which the published recipe reaches its published
batch size. That is the citation to use: the code, not the paper.

Two fidelity notes found while reading, neither previously recorded here:

* `train.py:41` uses **AdamW**; the paper says **Adam**.
* `train.py:42` sets `LinearWarmupCosineAnnealingLR(warmup_epochs=15, max_epochs=180)`
  while `--epochs` defaults to **150**. Training therefore stops at cosine progress 0.818,
  with the LR still at **7.9% of peak (1.59e-5)** — the anneal never completes. Anyone
  reproducing AdaIR from this repo trains on a truncated schedule.

### 3. Our own measurement says *why* four cards — and it is the strongest of the three

From the live-AdaIR VRAM audit above: a trainable AdaIR costs **~3.4 GB/sample** at patch
128. Read forward, that is **~27 GB per card** at the code's 8-per-GPU, already past a
4090's 24.5 GB, and **~109 GB** for the paper's batch 32 on one device. Our measured OOM at
batch 16 on a single 4090 is the same fact seen from the other side.

Cause is recorded above and is not a tuning issue: `torch.fft.fft2` rejects bfloat16, so a
trainable AdaIR is fp32 through forward, backward and Adam state; and the frequency path's
activation memory is ~5.5x the frozen cost even with only the last two of 28.78M params live.

### Ours, on one card, at the same effective batch

batch 16 x accum 2 = **32 effective**, patch 128 — batch- and patch-matched to the
teacher's all-in-one recipe — on **one** GPU, with the frozen teacher resident alongside
the student at a measured **5.66 GB** peak (2.50 teacher + 3.16 student).

### The claim that is safe, and the one that is not

**SAFE (training cost).** Reproducing AdaIR's published all-in-one recipe takes 4 GPUs by
its own released configuration, and we measure that a *trainable* AdaIR does not fit on one
24.5 GB card at any batch near that recipe. We reach the same effective batch on one card
at 5.66 GB.

**NOT SAFE (loading / inference).** AdaIR does **not** need 4 GPUs to load. 28,784,824
params = **115 MB in fp32**. Every KD arm in this repo loads the frozen teacher *and* the
student on a single card. A 4-GPU *loading* requirement would be falsified in one command
by our own training setup — do not write it.

**Strongest line is still deployment,** which is a different axis from either: the student
is 16,632,387 params, **4.835 ms**, 1347/1347 layers on a Galaxy S24 at INT8, where the
teacher cannot run at all.

### One discrepancy left open

The paper reports **147.45G FLOPs** at 256x256; our own count (`reports/student_sweep.md`)
is **161.75 GMACs** for the same model. Ours is *higher* despite `FlopCounterMode` counting
only conv and matmul, so the two are not measuring the same quantity. Unresolved — do not
quote them side by side as if comparable.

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

## 2026-09-07 — CORRECTION: DFPIR and HOGformer export and compile in FP32, but FAIL the INT8 path

**What I said earlier today, and it was wrong.** After the first context-binary failures I
resubmitted both models and reported: *"Both compiled cleanly on an identical resubmit — so
those were toolchain flakes, and the stronger claim ('only two of ten actually reach the
NPU') is dead. The audit's 4-export count stands unchanged."*

The successful resubmits were of the **raw FP32 ONNX**. The audit's actual protocol is INT8
quantise -> compile -> profile, which is what every other exporter in the table completed.
Redone on that path, from each model's own already-successful quantise job, **both fail:**

| method | quantise | FP32 compile | INT8 compile | attempts |
|---|---|---|---|---|
| DFPIR | SUCCESS `jpr0kdr7p` | OK on QNN and TFLite | **FAILED** — context binary, exit code 15 | 2 independent submissions, same error |
| HOGformer | SUCCESS `jgk4z01np` | OK on QNN | **FAILED** — internal compiler error, then compile time limit exceeded at optimisation level 3 | 2 submissions, 2 different errors |

**A third attempt was made and could not be submitted.** HOGformer's own error names the
remedy — *"Lowering it with `--qnn_context_binary_optimization_level 1` can significantly
reduce compile time"* — but AI Hub rejects that exact string: `unrecognized arguments`. It
does not appear anywhere in the installed SDK (qai_hub 0.53.0). **The compiler recommends a
flag its own job API will not accept.**

### The corrected count

| | count | methods |
|---|---:|---|
| export to ONNX | 4 of 10 | PromptIR, DFPIR, HOGformer, BioIR |
| **complete INT8 quantise -> compile -> profile and yield a device latency** | **2 of 10** | PromptIR 471.018 ms, BioIR 3701.034 ms |
| export and compile FP32, but fail INT8 compilation | 2 | DFPIR, HOGformer |
| cannot be exported at all | 6 | AdaIR, MoCE-IR, MoCE-IR-S, StarIR (frequency-domain attention), AirNet, DSwinIR (learned-offset sampling) |

**Classification matters here and must not be blurred.** These two are NOT architectural
failures: no operator is named, and they compile fine in FP32. They belong in the audit's
existing `TOOLING` class. But they are also not flakes — DFPIR's exit code 15 reproduced
across two independent submissions, and INT8 is the only path that matters for NPU
deployment. The honest statement is that of ten published all-in-one methods, **two have a
demonstrated INT8 on-device latency**, and the two that fail do so in the quantised compile
rather than in the network.

**Also corrected in `reports/export_audit_ten.json`:** a `recompile_note` reading *"an
identical resubmit succeeded, so that failure was toolchain, not architecture"* had been
written onto both entries. My earlier script wrote it unconditionally rather than only on
success, so it asserted the opposite of what happened. Removed and replaced with the
measured record above.

**Figure 2 impact:** it currently draws DFPIR and HOGformer as hollow "exported, awaiting
profile" markers. That was right when their compiles were pending; it is now wrong. They
should be redrawn as a distinct third state — exports and compiles FP32, no INT8 binary —
so the figure does not imply a measurement is still coming.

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

## 2026-09-08 — Training throughput: the low-pass loss is free, and MACs badly understate the global-context block

Measured while checking whether S19-LFW was starved on qbits. It was not; two of my
suspicions were wrong and one real finding fell out.

**The low-frequency loss costs nothing.** Same machine, same architecture, with and without:

| arm on qbits | s / 1000 it |
|---|---:|
| S13-DW (no LF loss) | 856.3 |
| S19-LFW (with LF loss) | **854.3** |

Within noise, marginally faster. The added term is two depthwise separable blurs
(1x9 then 9x1) on a 128px patch, applied to a prediction/target pair. Negligible.

> **CORRECTED 2026-09-08 -- both throughput claims below were wrong.** `history.json`'s
> `elapsed_s` **resets on resume**, and S11-W24-KD resumed once (qbits 0-45k, devon
> 48k-90k). Its 36,542.3 s covers 42,000 iterations, not 90,000, so `406.0 = 36542.3/90`
> is **1.92x too fast**; the true devon rate is **780.3 s/1000it** (final monotone
> segment). The two corrected statements are:
>
> **1. qbits is ~1.10x slower than devon, not 2.11x.** The only valid comparison is one
> arm's own two legs: S11-W24-KD ran **857.7** s/1000it on qbits and **780.3** on devon.
> The original compared two *different* arms across two hosts, one of them at a broken rate.
>
> **2. The "+26% wall-clock" GCTX result does not survive.** It set 512.2 against the
> broken 406.0. Against the real same-host control (780.3) it would read 34% *faster*,
> which is equally not credible. Five arms that are **config-identical for cost purposes**
> (width 24, batch 16, patch 128, accum 2, KD 1.0 / feat 0.01) give these devon rates:
> S11-W24-KD 780.3 (Sep 4), S13-DW 624.1 (Sep 5), S18-GCTX 512.2 (Sep 7), S18B-GCTX 521.7
> (Sep 8), S20-FCASCADE 509.8 (Sep 8) -- identical work, same GPU, **1.53x spread, falling
> monotonically with date**. Step time here is dominated by host contention and the input
> pipeline (compute-only is ~482 ms of a ~780 ms step), so **s/1000it is not comparable
> across dates and cannot measure a block's cost.** Only a same-session A/B can.
>
> What still stands, on device measurements rather than these: MACs are a poor predictor
> of NPU latency. The evidence is `reports/student_sweep.md` -- `w16_sidd` has 3.9x fewer
> MACs than `w32_b28` and is *slower* on device (4.74 vs 4.47 ms) -- and cycle profiling
> putting LayerNorm2d at ~62% of NPU cycles against ~3% for Conv.

*(original text, superseded:)* **qbits is simply 2.11x slower than devon** for identical work: S11-W24-KD ran at 406.0
s/1000it on the 4090, S13-DW at 856.3 on the 4080 SUPER. S19 therefore needs ~21.4h for
90k. Nothing is starving it -- sustained GPU utilisation 88%, dataloader workers at 2.5%
CPU, load average 1.11 of 32 cores, **0.0% IO wait**. An earlier reading of "30%
utilisation" was a single momentary sample and was wrong.

**~~The finding worth keeping: the global-context block costs +26% wall-clock for +0.56%
MACs.~~ RETRACTED 2026-09-08 -- see the correction above. The control rate was 1.92x too
fast; the comparison is confounded by a three-day gap in machine load.**

| devon arm | s / 1000 it | vs control |
|---|---:|---|
| S11-W24-KD | ~~406.0~~ **780.3** | -- (corrected; resume-truncated elapsed_s) |
| S18-GCTX | 512.2 | **+26%** |

Pyramid pooling -- `adaptive_avg_pool2d`, `interpolate`, `concat` at the bottleneck -- is
far more expensive in latency than in arithmetic. This is the exact mirror of the band-gate
problem, where parameter count understated cost and MACs captured it: here MACs understate
it badly. **Neither parameters nor MACs predict this block's cost**, so if S18B works it
needs a real INT8 device profile before any latency claim is made. The export gate already
returns CONDITIONAL for it on op-type grounds (`AveragePool`, `Resize`); this is a second,
independent reason not to quote a speed number without profiling.

**Decision: S19-LFW stays on qbits.** Moving it to devon would forfeit the 9,000 iterations
already done, and the slower machine does not change the result -- only when it arrives.

## 2026-09-26 -- Contribution D reworded after a novelty check: "quantify", not "discover"

**Decision.** D no longer claims discovery. The overlap was known informally: the DSEU
codebase's README deduplicates RESIDE-V0 OTS against SOTS without comment. RESIDE's own
paper promises train/test disjointness only for the INDOOR test set; SOTS-outdoor is not
described in that paper at all. Neither MSBDN (it removes within-training redundancy) nor
DehazeFormer (it doubts outdoor results only as "convergence speed") documents the overlap.
No paper found measures its effect. D becomes: first to QUANTIFY the inflation (+0.64 to
+1.53 dB across ten released all-in-one checkpoints) and to show it REORDERS the leaderboard
(nine of ten). Sources and exact quotes: `lit/sots_overlap_novelty_check.md`.

**New lead, unverified.** DSEU removed 17,227 images; that is 492 SOTS-outdoor scenes x 35
renders (+7). That suggests RESIDE-V0's full OTS contains EVERY SOTS-outdoor scene, which
would matter far more for single-task dehazing papers trained on it (e.g. DehazeFormer's
RESIDE-Full). Verify by content-matching V0 OTS clear images against the 492 SOTS ground
truths; CPU and disk only. If confirmed, D broadens beyond all-in-one.

**What would overturn it.** A paper that measures the overlap's effect before us.
