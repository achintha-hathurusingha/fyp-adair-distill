# ORI @ 30k -- pre-registered decision rule

**Fixed 2026-09-01 15:10, when `s33_b0v3_kd_ori_v2` had ZERO checkpoints.**
Nothing below was chosen with knowledge of the result.

## Comparison

`B0V3-KD-ORI` (oriented block) minus `s33_ctrl_live` (`B0V3-KD-FEAT`, no block),
at **matched iteration 30,000**, single seed each. Verified matched before
launch of this rule: identical `val_tasks`, both KD arms.

**Primary task is DERAIN.** S0.1 measured orientation at **+0.385 dB derain**,
**+0.009 denoise**, **+0.001 dehaze** -- so denoise and dehaze are not where this
mechanism can pay, and a win there would need a different explanation, not a
victory lap.

## The band at 30k

Read window is 21k-33k (the window containing the read point), two B0V3 seeds:

| task | E&#124;Δ&#124; | σ | 95% band, 1 seed vs 1 seed |
|---|---:|---:|---:|
| denoise | 0.116 | 0.103 | ±0.285 |
| **derain** | **0.160** | **0.142** | **±0.393** |
| dehaze | 0.088 | 0.078 | ±0.216 |

## Decision rule

| Δ derain @30k | reading | action |
|---|---|---|
| **≥ +0.393** | real improvement at one seed | **CONTINUE** — and it is worth 2 seeds to confirm |
| **−0.393 … +0.393** | **UNRESOLVED** | see below — the honest answer is *not* "run longer" |
| **≤ −0.393** | real degradation | **STOP** |

## What "continue" can and cannot buy — decided in advance

**A single seed cannot establish efficacy at any iteration count.** Running to
90k narrows the derain band only from ±0.393 to **±0.265** (late-window σ 0.096),
which still does not reach the **+0.23** bar, let alone S3.3's original +0.07.
So if the 30k result lands in the unresolved band, "continue to 90k" does **not**
convert it into a finding. The real options are:

1. **Stop and bank the non-inferiority result.** `|Δ| < 0.393` means the block
   costs nothing measurable. Combined with S3.2's passed gate (exact merge,
   one Conv node, zero UNKNOWN/CAUTION on qnn/tflite/tensorrt), that is a
   complete deployability claim and needs no PSNR win.
2. **Commit to 2 seeds/arm to 90k** (~48 GPU-h) against a +0.23 bar, framed as
   testing whether S0.1's oracle prediction *transfers* to the trained network.

**A null is the PREDICTED outcome, not a failure.** S0.1 measured that on both
corpora we hold — synthetic ±15° and real RainTrainL (93°±13°) — a cheap
axis-aligned `rank2` kernel matches the full oriented bank. The bank's advantage
appears only on **off-axis rain, which neither corpus contains**. So a null here
confirms S0.1 rather than refuting the block, and the place orientation should
pay is **S4.3** on a rotated-rain corpus that does not yet exist.

## Cost of waiting

Three arms share one card. ORI began 14:50:53 and had no first checkpoint at
15:09. Expect **~45–60 min per 3k** under 3-way contention, so 30k is roughly
**8–10 hours** away, spent contending with `DERAIN-ONLY-W16` — the only running
arm whose bands were pre-registered from its own read window.

## Queue hazard

`scripts/run_s33.sh` (PID 319562) is alive with
`for ARM in B0V3-KD-K11 B0V3-KD-ORI B0V3-KD-ORI-MID`. **Stopping ORI launches
`B0V3-KD-ORI-MID` automatically.** To stop ORI and actually free the card, kill
319562 **first**. Evaluating without stopping is unaffected.
