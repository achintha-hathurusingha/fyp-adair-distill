# Novelty check: is the SOTS-outdoor / OTS overlap already documented?

2026-09-26. Web-sourced, primary texts read (arXiv / ar5iv / the repositories themselves). No GPU used.

## Verdict

**The overlap itself was known informally. Its effect had not been quantified.**

- No paper found documents or measures the SOTS-outdoor / OTS overlap.
- One public codebase deduplicates it silently. RESIDE's own paper promises disjointness only for the indoor test set.
- Contribution D must be reworded from "we discover" to **"we quantify, and show it reorders the all-in-one leaderboard"**.

## What each source actually says

| Source | What it says | Pre-empts D? |
|---|---|---|
| **RESIDE**, Li et al., IEEE TIP 2019 ([arXiv 1712.04143](https://ar5iv.labs.arxiv.org/html/1712.04143)) | "SOTS selects 500 **indoor** images from NYU2 (**non-overlapping with training images**)". OTS: "2,061 real world outdoor images … synthesize 72,135 outdoor hazy images". **SOTS-outdoor is not described in the paper at all.** It arrived with the later RESIDE-β release | **No.** Disjointness is guaranteed for indoor only; the outdoor set carries no such statement |
| **MSBDN**, Dong et al., CVPR 2020 ([arXiv 2004.13388](https://ar5iv.labs.arxiv.org/html/2004.13388), §4.1) | "we select as the training set 9000 outdoor hazy/clean image pairs and 7000 indoor pairs from the RESIDE training dataset by removing redundant images from the same scenes" | **No.** This removes redundancy *within training* (many hazy renders per scene). Test overlap is never mentioned |
| **DehazeFormer**, Song et al., IEEE TIP 2023 ([arXiv 2204.03883](https://ar5iv.labs.arxiv.org/html/2204.03883), §V) | "the current results reflect more the network's convergence speed", about SOTS-outdoor under the RESIDE-Full setting (OTS 313,950 pairs from RESIDE-V0). No statement about overlap | **No.** Partial doubt about the benchmark, not the overlap |
| **DSEU** codebase, yeanwei97 ([GitHub README](https://github.com/yeanwei97/DSEU)) | "RESIDE: V0 OTS 296,723 images (Note: removed duplicated images in Synthetic Objective Test Set(SOTS) and corrupted images)" | **Partially.** This is **informal prior awareness**: a practitioner knew and deduplicated. It's in a README, not a paper, with no measurement of the effect |

## New, unverified lead: RESIDE-V0 OTS may contain *all* SOTS-outdoor scenes

- **The arithmetic:** DSEU's count gives 313,950 − 296,723 = **17,227 removed**, versus 492 SOTS-outdoor scenes × 35 renders per scene = 17,220 (+7 corrupted).
- **The hypothesis:** the full V0 OTS contains every SOTS-outdoor scene, not just 75.
- **Why it matters:** it would hit the single-task dehazing literature trained on the full OTS, e.g. DehazeFormer's RESIDE-Full, far harder than the all-in-one protocol.
- **Status:** **UNVERIFIED.** It's inferred from arithmetic on a third-party note. `OTS_BETA.zip` on devon is RESIDE-β (2,061 clear / 72,135 hazy, the set we already audited), not V0.
- **To verify:** fetch V0 OTS (or at least its clear images) and run the existing content matcher (`scripts/make_sots_clean.py` logic: 64×64 normalised cross-correlation) against the 492 SOTS-outdoor ground truths. Needs CPU and disk only. If it holds, D broadens from "all-in-one" to "SOTS-outdoor as used across dehazing".

## Adjusted wording for contribution D (paper)

> RESIDE guarantees disjointness only for its indoor test set. Its outdoor test set shares scenes with the outdoor training data. Some public code removes the duplicates without comment (e.g. DSEU removes 17,227 of RESIDE-V0's OTS images as SOTS duplicates), but to our knowledge no work has measured the consequence. Under the standard all-in-one protocol (AirNet → PromptIR → AdaIR), the training list, RESIDE-β OTS with 72,135 images, contains 75 of SOTS-outdoor's 492 scenes (76 of 500 test images). Across ten released checkpoints, those 76 images score +4.2 to +10.0 dB higher than the rest. Excluding them lowers reported dehazing PSNR by 0.64–1.53 dB and reorders nine of ten methods.

Cite DSEU as prior informal awareness, and RESIDE's indoor-only disjointness statement. Keep "first to quantify and to show leaderboard reordering"; drop any "first to discover".
