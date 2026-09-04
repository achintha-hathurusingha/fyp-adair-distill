# S2.2 - B0V2-KD-FEAT-COND-DECFILM - pre-registered reading rule

**Fixed before the arm was scheduled** (0 checkpoints, verified
programmatically).

## Why this arm, now

`DERAIN-W50` established that the dilution benefit is **not a sampling-frequency
effect**: doubling derain's batch share recovered **+0.050 dB** of a measured
**+1.864 dB** effect while costing **1.142 dB** of dehaze, failing its
pre-registered cost cap. That leaves **parameter sharing** as the mechanism - a
single-task model dedicates all capacity to one task - and conditioning is the
standard remedy. This is the plan's S2.2.

## What changes, and what does NOT

Two config keys differ from the control `B0V2-KD-FEAT`, but they are **one
intervention**, not two variables:

| key | control | arm |
|---|---|---|
| `arch.use_decoder_degradation_head` | absent | **True** |
| `distill.aux_weight` | absent (0.0) | **0.1** |

`aux_weight` is guarded in `trainer.py:304` - it raises unless the model was
built with a degradation head, and a head without it would receive no
supervision. So they are coupled by construction. **Nothing else differs**
(`experiment` is a name).

v1 (`B0V2-KD-FEAT-COND`) regressed because FiLM modulated `middle_blks`' output -
**the exact tensor feature-KD reads** (`cond_regression.md`). This version moves
the modulation decoder-side, so the arm tests **the fix**, not the original idea.

## Comparison

Control **`B0V2-KD-FEAT`**, 90k, already re-scored leak-free:
denoise **30.693** / derain **35.133** / dehaze **29.171**.

Primary read at **90,000**, both sides on the clean sets.

## Decision

| Δ mean3 vs control | reading |
|---|---|
| **>= +0.265** | conditioning helps - the dilution mechanism is partly addressable by telling the network its task |
| **-0.265 .. +0.265** | **UNRESOLVED** |
| **<= -0.265** | decoder-side conditioning regresses too, as v1 did; **conditioning is closed as a route** and that is a publishable negative |

Report per-task alongside, since derain is the task under investigation.

## The plan's own criterion is NOT usable, and this replaces it

S2.2 currently reads *"Kill: any regression vs control > 0.07 dB."* That is
**below this pipeline's reproducibility floor**. Two same-seed, same-config runs
of `B0V3-KD-FEAT` differ by **0.109 dB** on derain, and training loss diverges at
the first checkpoint from identical initial weights - `seeding.py:39` sets
`cudnn.deterministic` but there is no `use_deterministic_algorithms`, so
nondeterminism is unmanaged. **No single-run comparison here can resolve 0.07 dB**,
whatever the design. The +/-0.265 band above is derived from the measured
late-window one-run band instead.

## Stated limitation: the floor is BORROWED

+/-0.265 comes from **B0V3** seed pairs (StudentV3, 3-task). This arm is
**B0V2/NAFNet**. We have no B0V2 seed pair, and this project has already shown
that offsets do **not** transfer across regimes - single-task leak inflation was
+0.23-0.34 against 3-task's +0.582, the opposite of what was predicted. So the
band is the best available, not a measured one for this architecture, and a
result landing near +/-0.265 should be treated as unresolved rather than
argued either way.

## Scope

B0V2/NAFNet is not the current student. A positive here motivates building the
equivalent on StudentV3; it does not establish it. A negative closes the route on
the architecture where the conditioning machinery actually exists, which is the
stronger direction for a null.
