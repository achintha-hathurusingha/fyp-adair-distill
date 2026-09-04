# DERAIN-ONLY-KD - pre-registered reading rule

**Fixed before launch** (0 checkpoints at time of writing, verified
programmatically). Nothing below was chosen with knowledge of a result.

## What this arm is for

KD's measured effect on derain has **opposite signs** in the two places we have
it, and the comparison is confounded **three** ways:

| | arch | regime | teacher | KD effect on derain |
|---|---|---|---|---:|
| `M-DERAIN-KD` - `M-DERAIN` | NAFNet | 1-task | **adair-single-derain** | **+0.225** |
| `B0V3-KD-FEAT` - `B0V3` | StudentV3 | 3-task | **adair3d (all_in_one)** | **-0.388** |

Architecture, regime **and teacher** all differ. A specialist derain teacher is
better at derain than the all-in-one, which could produce the sign difference by
itself - so the existing pair cannot separate the three.

This arm changes **exactly one thing** from `B0V3-KD-FEAT`: three tasks becomes
derain alone. Same architecture, same teacher (`all_in_one`), same distill
weights (`weight 1.0`, `feat_weight 0.01`), same 90k schedule, same leak-free
eval. Config verified a pure addition of the `distill:` block - no shared key
differs from its control.

## Comparison

Control is **`DERAIN-ONLY-W16`**, which has **two seeds** - the only replicated
baseline in the project.

    DERAIN-ONLY-KD  -  DERAIN-ONLY-W16   = KD effect, StudentV3, SINGLE-task
    B0V3-KD-FEAT    -  B0V3              = KD effect, StudentV3, MULTI-task  (-0.388)

Both sides StudentV3, both `all_in_one`, differing only in task set.

## Metric, matching, aggregation

- **Metric:** derain PSNR on leak-free `test/derain/rain100L`.
- **Matching:** **iteration-matched**. Both arms are single-task with identical
  data pipelines, so iteration matching is also exposure matching - the
  ambiguity that forced two matchings on `DERAIN-W50` does not arise here.
- **Aggregation:** mean over the checkpoints both seeds of the control share,
  **not** a peak. The seed pair showed both control seeds peak at exactly
  27,000 (gap 0), so peak-reading is stable here - but a mean over matched
  checkpoints uses more of the data and carries no selection bias.
- **Control value:** mean of the two control seeds at each matched iteration.

## Floor - measured for THIS regime, not borrowed

The control's own seed pair gives the single-task derain floor directly:

| | |
|---|---:|
| E&#124;d&#124; over 13 matched checkpoints | **0.078** |
| one-run 95% band | **+/-0.191** |
| 3-task floor, for contrast | 0.192 early / 0.108 late |

The single-task floor is **0.41x** the 3-task one - smaller, not larger, so this
comparison is better-powered than any 3-task comparison in the project.

## Decision

| Δ derain (KD - GT-only, single-task) | reading |
|---|---|
| **<= -0.191** | KD **hurts** derain in single-task too -> the effect is **ARCHITECTURAL**; the NAFNet +0.225 is explained by its specialist teacher and/or backbone, and task-selective KD is **not** supported by it |
| **-0.191 .. +0.191** | **UNRESOLVED** - inside one-run noise |
| **>= +0.191** | KD **helps** derain when derain is the only task -> the effect is **REGIME-DEPENDENT**, measured within one architecture and one teacher, which is what task-selective KD predicts |

Only the +/-0.191 lines gate anything.

## Stopping rule

The control peaked at 27,000 and declined thereafter while train loss kept
falling - 2,160 passes over 200 images. This arm has the same task and data, so
expect the same shape. **Stop when derain declines at two consecutive
checkpoints**; report the full trajectory, and the matched-checkpoint mean as the
primary number.

## What this does NOT resolve

The NAFNet cell keeps **two** uncontrolled differences from everything here
(backbone and teacher). This arm makes the StudentV3 column clean; it does not
make the 2x2 clean. A NAFNet single-task arm with the `all_in_one` teacher would
be needed for that, and is not proposed.
