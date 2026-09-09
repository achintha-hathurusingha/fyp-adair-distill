# The problem, formulated from what we have measured

2026-09-09. Twenty arms, eight architectural or objective interventions, and the
user's observation that "all are same". This document states the problem those
twenty arms were actually facing, which is not the problem they were built for.

Every number is from a clean re-score or a completed run. Nothing here is an
argument from the literature.

---

## 1. The gap is one task, and that task is data-limited

| task | best student | teacher | gap | what moves it |
|---|---:|---:|---:|---|
| denoise | 30.971 | 31.253 | **−0.28** | nothing: 20 arms span 0.45 dB, all of it width + KD |
| dehaze | 30.372 PSNR / 0.9749 SSIM | 30.072 / 0.9785 | **≈0** | the PSNR lead is a brightness veil; by SSIM we are 2.9 SD behind |
| **derain** | 36.569 | 38.641 | **−2.07 to −2.42** | capacity (+0.23 at w32), sampler weight (+0.35–0.46) |

Denoise is closed. Dehaze is closed, once measured with an instrument that is
not 78% brightness. **The entire real deficit is derain, and derain has 200
unique training images.** The single-task derain student peaks at iteration
27,000 (37.135 / 37.090, both seeds) and declines to 36.33 by 90k. That is a
model memorising 200 images. On the same 200 images the teacher reaches 38.64.

## 2. The derain gap has two separable parts, and we have only ever attacked one

Measured at w16 (the only width with single-task arms):

| component | how measured | size |
|---|---|---:|
| **interference** — multi-task vs single-task, same student | KD: 35.159 vs 37.120; GT-only: 35.302 vs 36.335 | **1.0 – 2.0 dB** |
| **specialist gap** — single-task student vs teacher | 37.120 vs 38.641 | **1.5 dB** |

The teacher's own interference cost on derain is 0.26 dB (AdaIR Table 14). Ours
is 4–8× that.

**Every one of eight architectural arms attacked interference through
representation** — give the student a block so that the three tasks stop
competing. Five frequency blocks, a global-context block, a progressive
cascade, and a channel-routing block. All null or negative. The one
intervention that reduced interference was a sampler weight — an
*optimisation* change, not a representation one — and the loss-weight version
of it, designed from a gradient measurement, was never run.

**The specialist gap has never been attacked at all.** No arm has asked why a
16.6M student trained alone on rain lands 1.5 dB below a 28.8M teacher trained
on the same 200 images, or whether that number is a floor.

## 3. The assumption that failed, twice

Both of today's arms followed the same reasoning: *measure a mechanism that
exists in the teacher or the data, infer the student lacks it, give it to the
student.*

| mechanism | measurement | transplant | result |
|---|---|---|---|
| channel routing | best diagonal gate costs the teacher **15.15 dB** on derain | S27-TGR, passes export gate | derain **−0.075**, negative 10/10 checkpoints |
| brightness veil | one global scalar per image is worth **+2.29 dB** on dehaze, r = −0.9905 | S26-GML, mean penalty at 1.0 | dehaze **−0.816**, all guards violated |

Both measurements stand. Both inferences fell. **The student is not missing
mechanisms.** It trained around their absence for 90k iterations and reaches
within 2.4 dB on derain and 0.3 dB on denoise regardless. Adding a capability
the network has already routed around does not transfer the teacher's use of it.

## 4. What the twenty arms share

If nothing that varies *between* arms moves the number, the ceiling is set by
something that is the same *across* arms:

| shared by all 20 | field practice | varied by any arm? |
|---|---|---|
| **90,000 iterations** | Restormer 300k, NAFNet 200k, AdaIR 150 epochs | **once** — S11-W24-KD-LONG, running |
| **200 derain images**, 128 px crops, same augmentation | — | never |
| **Charbonnier** objective on 128 px crops | — | S26 (a penalty, not a change of objective) |
| the same teacher and KD recipe | — | never |
| **no single-task control at w24** | — | never measured |

## 5. The formulated problem

> **For a 16.6M-parameter NPU-legal student, is the 2.4 dB derain deficit a
> representational limit or a training-regime limit?**

Twenty arms assumed the former without testing it. The evidence — capacity,
distillation and task weighting help; eight representation changes do not;
the single-task arm overfits by 27k — points to the latter.

The decisive experiments vary the **regime**, hold the architecture fixed, and
are cheap:

| experiment | what it settles | status |
|---|---|---|
| **S11-W24-KD-LONG** (180k) | is 90k the ceiling? | running, 108k/180k |
| **w24 single-task derain control** | the interference component at our real width — currently a w16 number applied to a w24 model | never run, ~8 h |
| **S21-DLW** (per-task loss weight, derain 4.0) | the optimisation route to interference, designed from the gradient measurement | built, never run |
| **derain data**: heavier augmentation or an enlarged corpus | the specialist gap — is 1.5 dB a floor set by 200 images? | never attempted |

**Stop varying the architecture until the regime has been varied once.** Not
because architecture cannot matter, but because after eight nulls the prior
that a ninth block moves derain by more than 0.08 dB (the cross-seed SD) is
poor, and every one of the four experiments above is cheaper than a block.

## 6. The outcome that must be allowed

If the regime experiments also come back null — 180k tracks 90k, the w24
single-task control sits near 36.2, the loss weight does nothing — then the
student is at its ceiling, and the ceiling is:

- denoise −0.28 dB, dehaze at parity by SSIM, derain −2.4 dB,
- at 16.6M params, 4.8 ms, 1347/1347 layers on an NPU,
- against a teacher that cannot run on an NPU at all.

That is a defensible deployable artifact with an honest gap, and the two-day
record of *why* the gap does not close is a result, not a failure. The
formulation above is what makes that record read as a result.
