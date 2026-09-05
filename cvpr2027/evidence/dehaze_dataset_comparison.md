# The dehazing dataset question — what AdaIR uses, what we use, and the ~1 dB it explains

Date: 2026-09-05. Every count below was measured on devon, not quoted.

## Training data: IDENTICAL to AdaIR

AdaIR's own loader comments "Dehazing with SOTS outdoor training set" and reads from
`data/Train/Dehaze/` — the same layout we inherited and use.

| | source | clear scenes | hazy renders |
|---|---|---:|---:|
| AdaIR | RESIDE **OTS** (Outdoor Training Set) | — | — |
| **ours** | RESIDE **OTS** | **2,061** | **72,135** (~35 per scene) |

No divergence here.

## Test data: WE DIFFER, deliberately

| | split | images | scenes | scenes also in OTS training |
|---|---|---:|---:|---:|
| AdaIR and most all-in-one papers | SOTS-outdoor, full | ~500 | ~500 | **75** |
| `test/dehaze/demo` (our OLD set, retired) | — | 150 | 150 | **150 of 150 — 100% leaked** |
| **`test/dehaze/sots_clean` (ours now)** | SOTS-outdoor minus overlap | **424** | **417** | **0** |

Measured directly by intersecting test scene ids against the OTS training clear list:
`demo` overlaps training on **150/150** scenes; `sots_clean` overlaps on **0/417**.

## What this explains: our teacher reproduces the paper EXACTLY except on dehaze

AdaIR's published all-in-one table against our own measurement of the same released
`adair3d` checkpoint through our harness:

| task | AdaIR paper | our measurement | difference |
|---|---:|---:|---:|
| denoise (mean of sigma 15/25/50) | (34.12+31.45+28.19)/3 = **31.2533** | **31.2534** | **+0.0001** |
| derain, Rain100L | **38.64** | **38.6412** | **+0.0012** |
| dehaze, SOTS | **31.06** | **30.0719** | **-0.988** |

Two of the three tasks reproduce to four decimal places. That is strong evidence our
evaluation harness is faithful and NOT the source of the dehaze difference. The single
task that differs is the single task where our test split removes the training overlap.

**MEASURED, 2026-09-05 (`scripts/sots_full_vs_clean.py`, `reports/sots_full_vs_clean.json`).**
The inference above was replaced by a direct evaluation: the full 500-image split was
found on disk, and the same `adair3d` checkpoint was scored on it through the same
harness.

| split | n | PSNR |
|---|---:|---:|
| **FULL SOTS-outdoor** | 500 | **31.0626** |
| AdaIR's published figure | 500 | **31.06** |
| CLEAN (no training overlap) | 424 | **30.0719** |
| DISJOINT subset of FULL | 424 | 30.0719 |
| **OVERLAP** (scene IS in OTS training) | **76** | **36.5901** |

**Memorisation advantage: +6.5182 dB.**

Three things follow, and none of them are estimates any more:

1. **Our harness reproduces AdaIR's published dehaze number exactly** -- 31.0626 against
   31.06 -- once the same split is used. Combined with the exact denoise (31.2534 vs
   31.2533) and derain (38.6412 vs 38.64) matches, our evaluation pipeline is now
   verified faithful on ALL THREE tasks. It was never the source of the discrepancy.
2. **The DISJOINT subset of the full split scores 30.0719, identical to our `sots_clean`**,
   confirming the exclusion was computed correctly.
3. **76 of the 500 images score 6.52 dB above the rest** because the model was trained on
   those scenes. That is where roughly 1 dB of the published average comes from.

The earlier arithmetic predicted the overlapping images would average about 36.6 dB.
Measured: 36.5901.

## Consequences

1. **Never compare our dehaze PSNR against a published SOTS number.** Ours is measured
   on a strictly harder, non-overlapping split. A ~1 dB deficit against a paper's SOTS
   column is expected and is not a quality difference.
2. **Our teacher reference for dehaze is 30.0719, not the paper's 31.06.** Using the
   paper value as the target would overstate the student-teacher gap by ~1 dB.
3. **This applies to every all-in-one competitor too** (PromptIR, AirNet, MoCE-IR and
   the rest report on the standard split), so their published dehaze numbers carry the
   same overlap. Cross-paper dehaze rankings are unaffected; only absolute values shift.
4. Denoise and derain need no such caveat — we reproduce the paper exactly on both.

## What would settle the inference

Obtaining the 75 excluded SOTS-outdoor scenes and scoring `adair3d` on the full 500
should return 31.06. That is a single evaluation pass, no training, and would convert
the argument above from arithmetic to measurement.

---

## The teacher checkpoint's provenance — and what it implies about AdaIR's published results

Asked and answered by measurement, 2026-09-05.

### Is `adair3d.ckpt` the mask-fixed, fine-tuned checkpoint? NO.

| evidence | value |
|---|---|
| file date | **2024-03-20** — predates all mask-repair work by two years |
| md5 | `9f9096dd3b9f9cffe0b92bce7ca68fc5` |
| structure | a PyTorch-Lightning checkpoint, `epoch 149`, `global_step 650700` — the authors' own run |
| freq-fix marker (`mode` key) | **absent** — so `FrozenTeacher` applies no fix (`freq_fix_mode = None`) |

This is the **released** AdaIR all-in-one checkpoint, unmodified. The repaired
checkpoint is a separate artifact (`C_full_soft/final.pt`) and was never used as a
teacher for any arm in this project.

### Its frequency path is dead, measured directly

The mask generator's output, per module, on a real input:

| module | `rate` (sigmoid output) | implied mask half-width at 16 px |
|---|---|---|
| `fre1` | 0.4997, 0.5004 | **(0, 0) — empty** |
| `fre2` | 0.4997, 0.4996 | **(0, 0) — empty** |
| `fre3` | 0.5000, 0.4998 | **(0, 0) — empty** |

All three sit at 0.4997–0.5004, i.e. sigmoid of approximately zero: `rate_conv` is still
at its random initialisation after 149 epochs, exactly as the zero-gradient defect
predicts. The mask is empty, so FFT and inverse FFT cancel and the module computes
`torch.abs()`.

### The implication, which is stronger than "the checkpoint is broken"

This checkpoint reproduces AdaIR's **published** numbers on all three tasks through our
harness:

| task | AdaIR paper | this checkpoint, same split |
|---|---:|---:|
| denoise (mean of 3 sigmas) | 31.2533 | **31.2534** |
| derain, Rain100L | 38.64 | **38.6412** |
| dehaze, full SOTS-outdoor | 31.06 | **31.0626** |

Because the released checkpoint reproduces the published table, and that checkpoint's
mask is provably empty, **AdaIR's published results were themselves obtained with the
frequency module inert**. The paper's headline contribution — adaptive frequency mining
and modulation — contributed nothing to the numbers it reports.

### Consequences for this project

1. **Every KD arm distilled from a teacher with no working frequency path.** "Distilling
   frequency knowledge" was never possible. This is consistent with, and retrospectively
   explains, every null we measured on frequency blocks (DFMG, the separable band gate,
   the frequency-spectrum KD term).
2. It strengthens the deployability framing and weakens any behavioural-imitation
   framing, which this project had already stopped claiming for independent reasons.
3. When the mask is repaired and actually runs, it is worth **+0.056 dB overall**
   (+0.244 dehaze) — so the mechanism is real but small even when working.
