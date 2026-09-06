# Research plan — CVPR 2027

Written 2026-09-06. Supersedes the two-paper plan's framing, not its records.

**Target.** CVPR 2027, Seattle. Trackers report abstract ~7 Nov 2026, paper ~13 Nov 2026;
the official CFP is not published yet, so treat those as provisional and re-check.
~9 weeks from writing.

**Earlier confusion, recorded so it is not repeated:** an ICLR 2026 / 11 Nov target was
briefly assumed. ICLR 2027's deadlines are 18 Sept (abstract) / 25 Sept (paper) 2026 and
11 Nov falls inside its *rebuttal* window. The venue is CVPR.

---

## 1. The pivot

**The architecture paper is not viable and is abandoned.** The record is zero for five:
frequency mining (dehaze mean +0.333 over 3 replicates, one inside its floor; derain a
clean null at n=3), the fixed oriented basis (regressed -0.18 to -0.26 dB), the separable
band gate (+0.071), per-task FiLM (monotonically degraded derain, stopped at 15k), and the
DFMG dehaze magnitude (did not replicate). Every positive PSNR effect we hold traces to
model **width** and **knowledge distillation**, neither of which is a contribution.

**The paper is an audit plus a deployable corrected baseline.** Three findings that are
novel, *deterministic*, and already evidenced -- they carry none of the seed-noise risk
that sank the empirical claims:

| | finding | status |
|---|---|---|
| **C** | AdaIR's frequency module never executes. `rate_conv` sits at 0.4997-0.5004 after 149 epochs (still at init, as the zero-gradient defect predicts), mask half-width floors to 0, FFT/IFFT round-trip error 2.4e-07. The released checkpoint reproduces the published table to 4 decimals on all three tasks -- so the **published results were obtained with the module inert**. | proven; time-sensitive (AdaIR issues #21, #27 circle the same mechanism) |
| **D** | ~1 dB of published SOTS-outdoor dehaze is train/test overlap. 76 of 500 test images have scenes in RESIDE-OTS training (verified by content, correlation 1.0000) and score **36.5901 vs 30.0719** -- a +6.52 dB memorisation advantage. Full split = 31.0626 vs the paper's 31.06. | proven for AdaIR; **generalisation is the key open experiment** |
| **B** | Published architectures cannot reach mobile hardware. AdaIR fails export twice (value-dependent slice in FreModule, then `aten::fft_fft2`), reproduced across opsets 17/18/20 and both exporters; AirNet fails on CUDA-only deformable conv. Restormer 564 ms and PromptIR 471 ms vs our 4.835 ms, all at 100% NPU residency. | proven; extendable |

**The constructive half:** a 16.63M student at **4.835 ms / 206.8 FPS**, 1347/1347 layers
on a Galaxy S24 NPU, INT8 costing 0.36-0.74 dB -- an honestly-evaluated, actually
deployable baseline on the corrected protocol.

## 2. Liabilities to fix or pre-empt

| problem | plan |
|---|---|
| **1 of 14 arms has more than one seed** | multi-seed the load-bearing claims once current arms finish |
| dehaze floor was measured mid-training and is too tight (90k same-config spread is 0.561, not 0.203) | **re-audit every dehaze claim against the corrected floor** -- analysis only, do it now |
| four+ retracted claims incl. the headline | state them in the paper; the record is a strength if owned, a wound if found |
| only 3 tasks; field has moved to 5/7 | scope honestly; the audit's subject IS the 3-task benchmark |
| PromptIR/Restormer never trained as accuracy baselines | now moot -- we have their released checkpoints and can evaluate directly |

## 3. Order of work

**Finish the running arms first. No new training until they complete.**

Currently training: S13-DW (derain sampling weight, recipe-only), S15-NOSTRIP and
S16-NODCP (the DCP/strip-pooling confound, outstanding since the operators were added
together).

**Run now -- evaluation only, no training:**

1. **The SOTS overlap audit across every released 3-task checkpoint.** Seven
   independently-trained methods are on disk, three of them CVPR 2025 / AAAI 2026. If they
   show the same inflation, D stops being "AdaIR has a problem" and becomes "every number
   on this benchmark is inflated, including 2025-26 papers". This is the single highest
   value measurement available and needs no GPU training.
2. **Re-audit our own dehaze claims** against the corrected 90k floor.
3. **Extend the export audit** to the newly downloaded architectures.

**Then, once GPUs free:**

4. Multi-seed (>=3, ideally 5) the claims the paper actually leans on.
5. Complete any ablation still open.

## 4. What would falsify the plan

If the overlap does **not** generalise -- if only AdaIR shows it -- D shrinks to a
single-model observation and the paper is materially weaker. That must be known in week 1,
not week 6. It is the first thing to run.

## 5. Things found along the way worth keeping

- **Restormer's all-in-one weights were never released.** All four `pretrained_models/`
  directories contain only READMEs; the authors released task-specific weights only. The
  "Restormer all-in-one" rows cited by AdaIR, AirNet and PromptIR are third-party
  retrainings that were never published.
- **AirNet and TUR share deformable convolution**, so their export failures are not
  independent samples and must not be counted as two.
- **HAIR's released checkpoint is epoch 5 / step 52k** against PromptIR 118/530k and
  HOGformer 147/587k. It must reproduce a published number before entering any audit.
- **FIT (arXiv 2608.06832, Aug 2026) and QuaHaarIR ship no code or weights**, so neither
  can be audited. QuaHaarIR is additionally a non-peer-reviewed Research Square preprint
  targeting a Q2 mathematics journal -- it was previously over-weighted here as evidence
  that AdaIR has been superseded.

---

## STATUS — 2026-09-06 morning

Roughly 9 weeks to the CVPR 2027 paper deadline (~13 Nov, provisional).

| # | step | status |
|---|---|---|
| 1 | Overlap generalisation (contribution D) | **DONE** -- ten methods, CVPR'22 to TPAMI'26, all inflated, no counterexample. Nine of ten change rank on the clean split. |
| 2 | Re-audit dehaze claims vs the corrected floor | **DONE** -- on dehaze only the KD effect survives; width, architecture, norm swap, DFMG and beats-teacher all fall inside noise. |
| 3 | Multi-seed the control | **RUNNING** -- seed 2 on devon (launched automatically when S13-DW hit 90k), seed 3 queued behind S15-NOSTRIP on qbits. |
| 4 | Finish the operator ablations | **PARTIAL** -- S15-NOSTRIP at 45k; S16-NODCP stopped at 15k and needs re-scoping as a SEEDED design, since a single seed cannot resolve a sub-noise dehaze effect at any iteration count. |
| 5 | Export audit across the same ten methods | **RUNNING** -- extends contribution B to the breadth D now has. |
| 6 | Draft the paper | **NOT STARTED**, and deliberately not gated on GPU. |

### Results banked since the plan was written

- **S13-DW complete.** Derain sampling weight 2.0 buys **+0.429 dB on deraining at 2.2 SD**
  against a two-seed control, at no measurable cost to the other tasks. The first claim
  here measured against a seed distribution rather than a single point, and the third time
  a recipe change has outperformed the architectural block it was paired with.
- **A prediction failed and is recorded.** The decaying derain delta was extrapolated to
  +0.116 at 90k; the actual figure is +0.347 against the same seed. The decay flattened
  rather than continuing, so the linear fit over-predicted it.
- **The between-seed difference is a persistent bias, not a fluctuation** -- seed 1 sits
  below seed 0 in the same direction at 16 of 16 late checkpoints. No amount of extra
  training averages it away, which is why the control seeds are the binding constraint on
  every comparison in the project.

### The shape the paper is taking

Contributions C, D and B are all deterministic and now all broad:
- **C** one model's headline mechanism provably never executes, and its released checkpoint
  reproduces its published table -- so the published results were obtained with it inert;
- **D** the benchmark those results are measured on is 15.4% training data, inflating ten
  published methods by +0.64 to +1.53 dB and reordering nine of them;
- **B** several of those same methods cannot reach the hardware they target at all.

Plus the constructive half: a deployable student at 4.835 ms / 206.8 FPS, 100% NPU
residency, and a recipe change worth +0.429 dB on the task everyone is weakest at.

### Immediate priorities

1. Finish the export audit (running) -- last major measurement.
2. Let the control seeds land; they retroactively improve every comparison.
3. **Start writing.** The audit needs no further GPU time and the deadline, not compute, is
   now the constraint.
