
---

## DEHAZE FLOOR RE-AUDIT — most of our own dehaze claims do not survive, 2026-09-06

Every claim in this project was judged against a dehaze floor of **0.203**, measured in the
51k-69k window. Two seeds of an identical configuration then differed by 0.561 dB at 90k.
If the floor was wrong for late training, the verdicts built on it are wrong too. Re-derived
properly from **11 shared checkpoints at >= 60k** of the S11-W24-KD seed pair, rather than
the single draw we had been quoting.

For two draws from N(0, sigma^2), E|d| = 1.1284 sigma, and a difference between two single
runs has SD = sigma * sqrt(2).

| task | mean\|d\| | sigma_hat | SD of a two-run difference | 95% band |
|---|---:|---:|---:|---:|
| denoise | 0.017 | 0.015 | 0.021 | **+/-0.041** |
| derain | 0.154 | 0.137 | 0.193 | **+/-0.378** |
| **dehaze** | **0.529** | **0.469** | **0.664** | **+/-1.301** |

### Every dehaze claim, re-judged

| claim | delta | vs old 0.203 | multiples of SD | verdict |
|---|---:|---|---:|---|
| KD at width 16 | +1.440 | outside | 2.2x | **SURVIVES** |
| KD at width 24 | +1.325 | outside | 2.0x | **SURVIVES** |
| width GT-only | +0.743 | outside | 1.1x | weakened, suggestive only |
| width at matched KD | +0.628 | outside | 0.9x | does not survive |
| architecture at fixed KD | +0.573 | outside | 0.9x | does not survive |
| norm swap, affine_clamp over LayerNorm | +0.466 | outside | 0.7x | does not survive |
| DFMG, mean of 3 replicates | +0.333 | outside | 0.5x | does not survive |
| beats teacher, seed 0 | +0.300 | outside | 0.5x | does not survive |
| beats teacher, mean of 2 seeds | +0.020 | inside | 0.0x | does not survive |

**Only the KD effect survives on dehaze** -- and it survives at BOTH widths, which is
corroboration rather than one lucky comparison. Everything else is inside noise.

The norm swap not surviving is the costly one: it was the single place in this project
where a mechanism was stated in advance and the measurement matched. The prediction may
still be correct; we simply cannot claim it from this evidence.

### The finding that outlives our own claims

**Dehaze is intrinsically the noisiest task in this benchmark** -- sigma ~ 0.47 dB
run-to-run, against 0.014 for denoise and 0.137 for derain, a 30x spread across tasks of
the same benchmark.

Set beside the contamination result, the two compose into a sharper critique than either
alone:
- the SOTS dehaze split is **15.4% training data**;
- a two-run difference on it has **SD 0.664 dB**;
- papers report it to **two decimal places** and claim SOTA on margins of **0.1-0.5 dB**.

The margins the field competes on are smaller than the noise, on a split that is one-sixth
memorised.

**Caveats, stated rather than buried.** The 11 checkpoints come from ONE seed pair and are
correlated, so this is better than a single draw but not a proper multi-seed study. Sigma
is measured on our architecture and training recipe; other setups may be tighter. It is
indicative, not definitive -- though it is more seed evidence than any of the seven audited
papers reports, since none reports any.

### Actions

1. Every dehaze verdict in `reports/all_models_vs_teacher.txt` and in earlier notes must be
   read against these bands, not the 0.203 floor.
2. The denoise and derain floors are TIGHT (+/-0.041, +/-0.378), so claims on those tasks
   are far more defensible and are unaffected.
3. A real multi-seed campaign is the only way to firm any of this up.

File: `reports/dehaze_floor_reaudit.json`, script `scripts/dehaze_floor_reaudit.py`.
