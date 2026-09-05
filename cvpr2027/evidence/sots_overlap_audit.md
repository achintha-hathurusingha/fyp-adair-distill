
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
