
---

## THE OVERLAP IS BENCHMARK-WIDE — seven methods, 2022 to 2026, 2026-09-06

The single most important measurement in the project. Every released all-in-one checkpoint
we could obtain was scored through OUR harness on the identical 500-image SOTS-outdoor
split, then partitioned by scene id into the 76 images whose scene appears in RESIDE-OTS
training and the 424 that do not.

| method | published | FULL (500) | DISJOINT (424) | OVERLAP (76) | inflation | memorisation |
|---|---:|---:|---:|---:|---:|---:|
| AdaIR | 31.06 | 31.0626 | 30.0719 | 36.5901 | +0.9907 | **+6.5182** |
| PromptIR | 30.58 | 30.5953 | 29.8478 | 34.7656 | +0.7475 | +4.9178 |
| MoCE-IR (CVPR'25) | 31.34 | 31.6366 | 31.0009 | 35.1832 | +0.6357 | +4.1823 |
| MoCE-IR-S | 30.94 | 31.0425 | 30.2537 | 35.4433 | +0.7888 | +5.1896 |
| AirNet (CVPR'22) | 27.94 | 27.8249 | 27.1856 | 31.3919 | +0.6394 | +4.2063 |
| HOGformer (AAAI'26) | 31.91 | 31.9075 | 31.0444 | 36.7231 | +0.8632 | +5.6788 |
| DFPIR (CVPR'25) | 31.87 | 31.6477 | 30.7888 | 36.4394 | +0.8589 | +5.6505 |

**Every method without exception** scores +4.18 to +6.52 dB higher on the overlapping
scenes, and published SOTS figures are inflated by +0.64 to +0.99 dB relative to what the
same weights achieve on scenes the model has not memorised. A four-year-old CNN and an
AAAI 2026 transformer show the same effect: this is a property of the benchmark, not of
any architecture.

### The detail that matters most: ranking is not preserved

Sorting by DISJOINT rather than FULL **swaps two pairs**:
- DFPIR vs MoCE-IR: 31.65 > 31.64 becomes 30.79 < 31.00
- AdaIR vs MoCE-IR-S: 31.06 > 31.04 becomes 30.07 < 30.25

Both swaps are small -- and both are larger than the margins these papers claim SOTA on.
**The contamination is big enough to change who leads the benchmark.**

### Why this is not a noise result

OVERLAP and DISJOINT are a within-run partition of the SAME 500 per-image scores, not
separate runs. The decomposition therefore carries no run-to-run noise term at all -- the
seed-variance problem that undermines every training comparison in this project does not
apply here.

### Harness validation

AdaIR 31.0626 vs 31.06, PromptIR 30.5953 vs 30.58, HOGformer 31.9075 vs 31.91 -- all
within 0.02 dB of published. MoCE-IR (+0.30), MoCE-IR-S (+0.10) and DFPIR (-0.22) differ
because their own test scripts pad to a multiple of 8 and unpad, where ours centre-crops to
a multiple of 16 following AdaIR's convention. A protocol difference on a different pixel
set, not a failed load, and it does not touch the overlap decomposition. **An earlier
concern that MoCE-IR was +1.16 dB unexplained is resolved: its published figure is 31.34,
not the 30.48 first recorded.**

### AirNet's deformable-conv shim, and why it is trustworthy

No mmcv wheel imports against this box's torch 2.5.1+cu124, so
`mmcv.ops.modulated_deform_conv2d` was served by `torchvision.ops.deform_conv2d` -- the
same DCNv2 operator and layout -- through a `sys.modules` stub, with AirNet's own source
untouched. Verification: the same checkpoint scores BSD68 33.9205 / 31.2604 / 28.0096 and
Rain100L 34.8995 against AirNet's published 33.92 / 31.26 / 28.00 and 34.90 -- agreement
within 0.01 dB on all four numbers, so the offset/mask layout is provably correct.

### Consequence for the paper

Finding D is no longer "AdaIR has a problem". It is **"every published number on this
benchmark is inflated, the inflation is larger than the margins papers compete on, and it
changes the ranking"**. That is a field-wide, current, deterministic contribution, and it
validates the pivot recorded in cvpr2027/DECISIONS.md section A1.

Files: `reports/sots_overlap_audit.json` (all rows, per-image PSNR, and a `_meta` block
recording the overlap definition, harness config, protocol caveats and shim verification),
`scripts/sots_overlap_audit.py`, `scripts/airnet_shim_check.py`.

---

## The contamination is DEHAZE-ONLY — all three tasks checked, 2026-09-06

The obvious question after the seven-method audit: is this dehaze-specific, or does the
whole 3-task benchmark leak? Checked all three the same way -- by CONTENT (64x64 grayscale
mean-subtracted normalised cross-correlation, threshold 0.95), not by filename, because
"the dataset convention says they are disjoint" is exactly the assumption that failed for
RESIDE.

| task | test images | overlapping | percent | nearest non-match |
|---|---:|---:|---:|---:|
| denoise, BSD68 vs Train/Denoise | 68 | **0** | 0.0% | 0.9138 |
| derain, Rain100L vs Train/Derain | 100 | **0** | 0.0% | 0.8365 |
| **dehaze, SOTS-outdoor vs OTS** | 492 | **76** | **15.4%** | all matches at 1.0000 |

**The negatives are clean, not marginal.** The closest non-matching pair scores 0.9138
(denoise) and 0.8365 (derain) against a 0.95 threshold -- a clear gap, with no borderline
cases that a different threshold would flip. This is a real negative result, not an
artefact of where the line was drawn.

**The dehaze matches are exact duplicates.** `0025.png <- 0025.jpg` at NCC 1.0000, same
scene id, different file format, and 75 more like it. RESIDE does not merely use similar
scenes across its splits -- it reuses **the identical clear images** in the OTS training
set and the SOTS-outdoor test set.

### Why this matters for the paper

1. The claim becomes **targeted and bounded**: two of the three standard benchmarks are
   clean; one is 15.4% contaminated; that one inflates every published method by +0.64 to
   +0.99 dB, enough to reorder the leaderboard.
2. It pre-empts the obvious reviewer question -- "did you check the other tasks, or only
   the one that gave you a result?" -- with a measured answer.
3. **It protects our own numbers.** Our denoise and derain comparisons are unaffected;
   only the dehaze column needs the caveat.

File: `reports/overlap_all_tasks.json`, script `scripts/overlap_all_tasks.py`.

---

## THE AUDIT EXTENDED TO TEN METHODS — 2022 to 2026, 2026-09-06

The seven-method audit above was extended to every remaining released 3-degradation
checkpoint we could find, which takes the finding from "seven methods" to essentially the
complete set of published all-in-one checkpoints on this benchmark. Same 500-image
SOTS-outdoor split, same loader, same `src.eval.evaluate` + `ADAIR_DEFAULT` harness, same
scene-id partition. **The 76 overlap images are provably the identical set for every row**
(checked directly from the per-image records, not assumed).

| rank | method | published | FULL (500) | DISJOINT (424) | OVERLAP (76) | inflation | memorisation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | HOGformer (AAAI'26) | 31.91 | 31.9075 | **31.0444** | 36.7231 | +0.8632 | +5.6788 |
| 2 | MoCE-IR (CVPR'25) | 31.34 | 31.6366 | **31.0009** | 35.1832 | +0.6357 | +4.1823 |
| 3 | DFPIR (CVPR'25) | 31.87 | 31.6477 | **30.7888** | 36.4394 | +0.8589 | +5.6505 |
| 4 | BioIR (NeurIPS'25) | 31.69 † | 31.6923 | **30.5572** | 38.0248 | +1.1351 | +7.4676 |
| 5 | DSwinIR (TPAMI'26)* | 31.86 | 31.9601 | **30.4336** | 40.4761 | +1.5265 | +10.0424 |
| 6 | MoCE-IR-S | 30.94 | 31.0425 | **30.2537** | 35.4433 | +0.7888 | +5.1896 |
| 7 | AdaIR | 31.06 | 31.0626 | **30.0719** | 36.5901 | +0.9907 | +6.5182 |
| 8 | PromptIR | 30.58 | 30.5953 | **29.8478** | 34.7656 | +0.7475 | +4.9178 |
| 9 | StarIR (TPAMI'26) | 30.89 | 30.8876 | **29.7838** | 37.0457 | +1.1038 | +7.2619 |
| 10 | AirNet (CVPR'22) | 27.94 | 27.8249 | **27.1856** | 31.3919 | +0.6394 | +4.2063 |

\* DSwinIR did not release 3-task weights. Its row is scored from **the authors' own
released restored SOTS images** through the same loader and metric, with the model as the
identity. This is not a weaker measurement of the split -- the partition is exact either
way -- but the FULL value is their protocol, not ours, and the PNGs are their float output
already quantised to 8 bits.

### Three more methods, three more confirmations -- and the largest gaps yet

StarIR (+1.1038), BioIR (+1.1351) and DSwinIR (+1.5265) are the **three largest inflations
in the table**, all larger than AdaIR's +0.9907 which started this investigation. DSwinIR
scores **+10.04 dB** higher on the 76 memorised scenes than on the 424 it has not seen --
40.48 vs 30.43. Ten of ten released checkpoints, spanning CVPR 2022 to TPAMI 2026, are
inflated; there is no counterexample.

### The ranking damage is now severe

Sorting by DISJOINT instead of FULL no longer swaps two adjacent pairs. It reorders the
leaderboard:

- **DSwinIR**: #1 by FULL -> #5 by DISJOINT (-4)
- **HOGformer**: #2 by FULL -> #1 by DISJOINT (+1)
- **BioIR**: #3 by FULL -> #4 by DISJOINT (-1)
- **DFPIR**: #4 by FULL -> #3 by DISJOINT (+1)
- **MoCE-IR**: #5 by FULL -> #2 by DISJOINT (+3)
- **AdaIR**: #6 by FULL -> #7 by DISJOINT (-1)
- **MoCE-IR-S**: #7 by FULL -> #6 by DISJOINT (+1)
- **StarIR**: #8 by FULL -> #9 by DISJOINT (-1)
- **PromptIR**: #9 by FULL -> #8 by DISJOINT (+1)

**Nine of the ten methods change rank. The only one that holds its place is AirNet, which
is last either way.**

The headline case: **DSwinIR posts the single best FULL score in the entire table (31.9601,
ahead of HOGformer's 31.9075) and finishes FIFTH on DISJOINT** -- it drops four places, the
largest move in the table, because it has the largest memorisation gap in the table
(+10.04 dB). Ranking by the *published* figures rather than our FULL tells the same story
one place down: DSwinIR is published 3rd (31.86, behind HOGformer 31.91 and DFPIR 31.87)
and is really 5th.

Meanwhile MoCE-IR, which looks mid-table on both FULL and published, is **second** on
DISJOINT. It did not get better; it is simply the method that memorised least (+4.18 dB,
the smallest gap of the ten). The audit rewards exactly the property the benchmark was
supposed to be measuring.

One caution against over-reading the top: HOGformer 31.0444 and MoCE-IR 31.0009 are 0.04 dB
apart on DISJOINT. That gap is small, and #1 vs #2 there should be called a tie rather than
a result. The reordering that matters is the multi-place movement below it.

### Methods checked and NOT measured, with the reason

| method | reason |
|---|---|
| **MaskDCPT** (arXiv 2510.13282) | **No 3-degradation checkpoint exists.** The HuggingFace repo `Jiakui/MaskDCPT` holds exactly six files (5d, 12d, mixed variants of NAFNet/PromptIR/Restormer/SwinIR); the repo's only test configs are `*_5d`, `*_12d`, `*_mixed`. It is a pre-training method benchmarked at 5D/12D and never claims a 3-task SOTS number. |
| **CPLIR** (TPAMI 2025) | **Weather-only release.** One Results row (WeatherBench), one model link, one config (`options/Test_CPLIR_WeatherBench.yml`). The paper covers 3-task all-in-one; the released artefact does not. |
| **DACG-IR** (arXiv 2605.01236) | **No weights released at all.** No GitHub releases, no tags, no checkpoint in the file tree. Every Drive/OneDrive link in its README is a dataset. Its README documents a `--checkpoint_id` flag with nothing to pass to it. |
| **DSwinIR** | No 3-task weights: the "Three-Task / Haze" link is a 220 MB zip of 500 restored PNGs, not a checkpoint. Measured from those outputs instead (row above). |

### Nothing was patched to make a model load

StarIR and BioIR both loaded with `strict=True` against `StarIR()` and `BioIR()` at their
own declared defaults -- which is exactly what their `test.py` constructs -- with zero
missing and zero unexpected keys, and element counts matching the released files
(8,815,536 and 15,847,328). **No shim was needed for either**, so the AirNet
deformable-conv verification remains the only substitution in this audit.

The one adjustment: StarIR's FSAS patch attention requires the input to divide by 32, and
our loader centre-crops to a multiple of 16 (AdaIR's convention, used for all ten rows).
StarIR is therefore run through the **reflect-pad-to-32-and-crop-back that StarIR's own
`All_in_One/test.py:82-92` applies**, so the model sees what its authors' script feeds it
while the metric is still computed on the unpadded image.

### Does our FULL reproduce the published figure?

| method | published SOTS (3-task) | our FULL | delta | source |
|---|---:|---:|---:|---|
| StarIR-B | 30.89 | 30.8876 | **-0.0024** | TPAMI 2026 Tab. XIV, "Comparisons in the three-task setting of all-in-one image restoration" ([CC-BY version, DiVA diva2:2076770](http://liu.diva-portal.org/smash/get/diva2:2076770/FULLTEXT01.pdf), DOI 10.1109/TPAMI.2026.3672465) |
| DSwinIR | 31.86 | 31.9601 | +0.1001 | arXiv 2504.04869v2 Tab. II, "Setting 1: three distinct degradation tasks" |
| BioIR | 31.69 **†** | 31.6923 | **+0.0023** | **† SECONDARY.** BioIR's own PDF is unreachable (OpenReview Cloudflare 403; no Wayback copy; NeurIPS 2025 main-track proceedings not yet posted; no arXiv version). Figure is from a competitor's re-tabulation: DACG-IR, [arXiv 2605.01236](https://arxiv.org/html/2605.01236) Tab. I, row "BioIR-L (NeurIPS'25)". |

The variant is pinned too: the released checkpoint holds **8,815,536** parameters and the paper prints **8.82 M** for StarIR-B on that same row, so we are auditing the variant whose number we quote.

**StarIR is the cleanest reproduction in the whole audit.** Our harness lands within 0.0024
dB of its published SOTS figure -- and, on the two leak-free tasks, within 0.004 dB on all
four of its other published numbers (34.1703/31.5143/28.2618/38.5030 against 34.17/31.51/
28.26/38.50). Five published numbers reproduced to the last printed digit. That removes any
question of whether the DISJOINT value for StarIR is measuring the right model with the
right protocol: **its published 30.89 is our 30.89, and the same weights score 29.78 on
scenes they have not memorised.**

DSwinIR's +0.10 is expected and does not weaken its row: those are the authors' own restored
PNGs, so the residual is their crop/pad protocol against our centre-crop-to-16 plus 8-bit
quantisation, on a *different pixel set*. It does not touch the partition, which is exact.

Neither paper's table writes "SOTS-**outdoor**" in full; both print just "SOTS". Our own
measurement settles it: we scored the *outdoor* 500-image split and landed on StarIR's
printed value to 0.0024 dB. A number computed on SOTS-indoor could not agree with an
outdoor measurement to the fourth decimal. The column is SOTS-outdoor.

Both papers also publish a FIVE-task SOTS number (StarIR-L 30.46, DSwinIR 30.09) that must
not be confused with the three-task row audited here.

**On the BioIR cell, and why a secondary source is defensible here.** We could not reach
BioIR's paper, so its figure comes from DACG-IR's comparison table -- normally a source to
distrust. What licenses it is that our own forward pass on the released `BioIR3D`
checkpoint reproduces **all six cells** of that row within 0.006 dB:

| | SOTS | Rain100L | BSD68 s15 | s25 | s50 | params |
|---|---:|---:|---:|---:|---:|---:|
| DACG-IR's quoted "BioIR-L" | 31.69 | 38.63 | 34.19 | 31.54 | 28.28 | 15.85 M |
| our measurement of BioIR3D | 31.6923 | 38.6321 | 34.1885 | 31.5364 | 28.2853 | 15.85 M |

That also disposes of the variant worry the lookup raised: **"BioIR-L" at 15.85 M is the
BioIR3D checkpoint we audited.** But note precisely what the agreement does and does not
buy. It proves DACG-IR's row describes the same checkpoint and the same protocol we
measured. It does **not** independently prove what BioIR's own paper printed -- a shared
mis-transcription would be invisible to this check. The cell stays marked secondary and
should be replaced when the NeurIPS proceedings are posted.

### The released 3-task checkpoints are the 3-task checkpoints

Both authors ship `*-3D` and `*-5D` files of identical byte length, so the filename is the
only label. Confirmed independently: the 5D files carry different Lightning step counts
(StarIR 497,000 vs 433,800; BioIR 745,500 vs 433,800), and the 3D files score sensible
3-task numbers on the two CLEAN tasks through our harness --

| | BSD68 s15 | s25 | s50 | Rain100L |
|---|---:|---:|---:|---:|
| StarIR-AIO-3D | 34.1703 | 31.5143 | 28.2618 | 38.5030 |
| BioIR3D | 34.1885 | 31.5364 | 28.2853 | 38.6321 |

Script: `scripts/starir_bioir_3task_check.py`.

Files: `reports/sots_overlap_audit.json` (all ten rows, per-image PSNR, `_meta.not_measured`
recording every method checked and rejected), `scripts/sots_overlap_audit.py` (now with
`--outputs` for scoring released images).
