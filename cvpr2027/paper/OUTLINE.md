# Paper outline — CVPR 2027

**Working title:** *What All-in-One Restoration Benchmarks Measure: Contamination,
Unreachable Operators, and a Deployable Baseline*

**Claim in one sentence.** The standard all-in-one restoration benchmark rewards
memorisation and the field's recent gains come from operators that cannot run on the
hardware those methods target -- and a plain convolutional student, honestly evaluated,
does the job on a phone.

8 pages + references. Every number below is measured and on disk; none is aspirational.

---

## 1. Introduction (~1 page)

The setup: all-in-one restoration is pitched at deployment, benchmarked on RESIDE SOTS /
Rain100L / BSD68, and progress is reported in hundredths of a dB.

Three findings, stated up front:
1. 15.4% of the SOTS-outdoor test split is training data. Ten published methods are
   inflated by +0.64 to +1.53 dB, and **nine of ten change rank** when it is removed.
2. Of those same ten, **four export to ONNX**; five fail on a property of what the network
   computes. The newest methods are the least deployable.
3. The most-cited method's headline mechanism **never executes** -- and its released
   checkpoint reproduces its published table, so the published results were obtained with
   it inert.

Then the constructive half: a 16.63M student at 4.835 ms / 206.8 FPS, 1347/1347 layers on
a Galaxy S24 NPU.

**Framing discipline:** this is a diagnosis-plus-baseline paper, NOT a refutation. Reviewers
punish critique-only work. Every section must end in something usable: a corrected split, a
deployability criterion, a working model.

## 2. Related work (~0.75 page)

All-in-one restoration (AirNet -> PromptIR -> AdaIR -> MoCE-IR/DFPIR/HOGformer/StarIR);
benchmark-integrity and leakage audits in adjacent fields; on-device restoration (MAI/NTIRE
challenges -- note they are single-task, which is the gap we fill).

## 3. The benchmark is contaminated (~1.5 pages) -- contribution D

**3.1 Method.** Content-based matching, 64x64 grayscale mean-subtracted NCC, threshold
0.95. Not filenames -- the convention is exactly what failed.

**3.2 All three tasks tested.**

| task | test | overlapping | nearest non-match |
|---|---:|---:|---:|
| denoise BSD68 | 68 | **0** | 0.9138 |
| derain Rain100L | 100 | **0** | 0.8365 |
| **dehaze SOTS-outdoor** | 492 | **76 (15.4%)** | all matches at 1.0000 |

Two clean, one contaminated -- and the matches are exact duplicates (`0025.png <-
0025.jpg`), i.e. RESIDE reuses identical images across its own splits.

**3.3 Ten methods, all inflated.** Table: published / FULL / DISJOINT / OVERLAP /
inflation / memorisation gap. Harness validated -- StarIR reproduces **five** published
numbers to four decimals, AdaIR/PromptIR/HOGformer within 0.02 dB.

**3.4 The consequence: nine of ten change rank.** DSwinIR #1->#5 (largest memorisation gap,
+10.04 dB); MoCE-IR #5->#2 because it memorised *least*. **Figure 1** -- slopegraph, FULL
rank vs DISJOINT rank.

**3.5 Deliverable, not just critique:** the 424-image clean split, released, with the
matching code.

## 4. The operators do not reach the hardware (~1.5 pages) -- contribution B

**4.1 Protocol.** ONNX at (1,3,256,256); every failure pushed through TorchScript opsets
17/20 AND dynamo 18/20 before being called architectural. Successes go to real INT8
quantise -> compile -> profile on a Galaxy S24, reporting **layer-wise compute-unit split**,
because a compile can succeed while layers silently fall back to CPU.

**4.2 Results.** 4/10 export, 5 architectural failures, 1 untestable.

**4.3 Two failure families**, plus a third that is worse: frequency-domain attention
(`fft_rfft2`/`fft_fft2`); learned-offset sampling (deformable conv / neighbourhood
attention); and MoCE-IR's expert router indexing an `nn.ModuleList` **with a tensor**, so
which layers execute depends on the input value -- a graph that does not exist until the
data arrives.

**4.4 The trend.** The only method exporting first-try at 100% NPU is the **oldest**
(PromptIR, 2023). Of six 2025-26 methods, four fail outright, one needs dynamo plus three
ONNX rescues, one compiles to 51,176 nodes for 16.6M params. **Size is not the issue** --
MoCE-IR-S (11.5M) fails identically to MoCE-IR (25.4M); StarIR is smallest at 8.8M and
still fails. **Figure 2** -- year vs exportability, with latency where measured.

**4.5 Deliverable:** the export-gate criterion and the audit script.

## 5. A headline mechanism that never runs (~1 page) -- contribution C

Mask floors to zero (`h//128*rate`, rate ~0.5, feature maps <=64px); `rate_conv` receives
**exactly zero gradient** and sits at 0.4997-0.5004 after 149 epochs; FFT/IFFT round-trip
error 2.4e-07, so the module computes `torch.abs()`.

**The pin:** the released checkpoint reproduces the published table to four decimals on all
three tasks -- so the *published results* were obtained with the module inert. When
repaired, the frequency path is worth **+0.056 dB** overall.

**Scope honestly.** This is one model. Present it as a case study of a class -- see 4.3,
where three more methods build on the same frequency-attention family.

## 6. A deployable baseline (~1.5 pages) -- the constructive half

Architecture in brief: NAFNet-family, degradation-matched operators, all NPU-legal.

**On device:** 4.835 ms / 206.8 FPS, **1347/1347 layers on NPU**, INT8 costing 0.36-0.74 dB
against a matched FP32 reference on identical crops. ~97x faster than the only one of the
ten with a real on-device number.

**Accuracy on the clean split**, reported with seed variance -- which none of the ten
audited papers provides.

**One positive training result:** raising derain's batch share from 33% to 50% buys
**+0.429 dB at 2.2 SD** against a two-seed control, at no cost elsewhere. A recipe change,
not an architecture.

## 7. Measurement discipline (~0.75 page) -- the section that makes the rest credible

Same-configuration seed spread, measured: **denoise sigma 0.015, derain 0.137, dehaze
0.469**. A two-run difference on dehaze has SD 0.664, so a 95% band is **+/-1.301 dB**.

**The field competes on margins smaller than this**, on a split that is one-sixth
memorised, reporting to two decimal places.

State plainly that this cost us our own claims: applying the corrected floor, only the KD
effect survives on dehaze; our own width, architecture, norm-swap and frequency-block
results fall inside noise, and a "beats the teacher" result reversed on reseed. **Owning
this is the paper's credibility.** A reviewer who finds it themselves will reject; a
reviewer who is handed it will trust the rest.

## 8. Conclusion (~0.25 page)

What to change: report on the clean split, report seed variance, check exportability before
claiming deployment.

---

## Figures (4-5, all buildable from data on disk)

1. **Slopegraph** -- rank on FULL vs DISJOINT, ten methods. The paper's single most
   persuasive image.
2. **Year vs exportability**, with latency where measured.
3. **Overlap examples** -- test image beside its training duplicate, NCC 1.0000.
4. **On-device**: FP32 vs INT8 per task, latency, NPU residency.
5. *(optional)* seed-noise band against claimed margins.

## What is NOT in the paper

- The abandoned architecture line -- five null or negative results. One honest sentence in
  Section 7, no more.
- Anything from the two arms still training; they refine Section 6, they do not gate it.

## Risks, and the mitigation for each

| risk | mitigation |
|---|---|
| "This is critique, not contribution" | every section ends in a deliverable; Section 6 is a working model |
| "One model's bug" (Section 5) | scope as a case study; the family evidence is in 4.3 |
| "Engineering, not research" | Section 7 reframes it as a measurement-validity result |
| Authors dispute a number | ten methods, harness reproduces published figures to 4 decimals, every failure tried across 4 exporter/opset combinations |
| BioIR's published figure is secondary-sourced | already marked; swap when proceedings appear |

## Immediate next actions

1. Three AI Hub latency cells (finisher running).
2. Build Figure 1 -- it can be made today from `sots_overlap_audit.json`.
3. Decide S16: re-scope as a seeded design, or report the confound as unresolved and say
   why (216 parameters, ~6 seeds needed).
4. Begin prose on Sections 3 and 4 -- both are complete and deterministic.
