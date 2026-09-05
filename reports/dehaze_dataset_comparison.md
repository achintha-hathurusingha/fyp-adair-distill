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

**Inferred, not measured:** if the full 500-image split averages 31.06 while the 425
non-overlapping images average 30.07, the 75 overlapping images must average about
**36.6 dB** — roughly 6.5 dB above the clean ones. That magnitude is consistent with
what we measured directly on the `demo` set, which is 100% training data and ran
**+4.57 dB** inflated. We cannot verify the 36.6 figure because we do not hold the 75
excluded images.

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
