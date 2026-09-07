# AdaIR checkpoint audit

Every released checkpoint, hashed and verified to load onto the architecture with **zero missing and zero unexpected keys**. A partial load that silently succeeds would produce plausible-but-wrong numbers and poison everything downstream.

Reference architecture: `AdaIR(decoder=True)` from `third_party/AdaIR` @ `ccb8b98`, **28,784,824 parameters**.

| checkpoint | MB | clean load | entries | params | epoch | step | prefix |
|---|---|---|---|---|---|---|---|
| `adair-single-dehaze.ckpt` | 346 | **yes** | 587 | 28,784,824 | 49 | 450850 | `net.` |
| `adair-single-denoise.ckpt` | 346 | **yes** | 587 | 28,784,824 | 149 | 800550 | `net.` |
| `adair-single-derain.ckpt` | 346 | **yes** | 587 | 28,784,824 | 49 | 150000 | `net.` |
| `adair3d.ckpt` | 346 | **yes** | 587 | 28,784,824 | 149 | 650700 | `net.` |
| `adair5d.ckpt` | 346 | **yes** | 587 | 28,784,824 | 149 | 745500 | `net.` |

## SHA256

| checkpoint | sha256 |
|---|---|
| `adair-single-dehaze.ckpt` | `33195f1362c71ad31f27765b29e510aae7be046ef72aeeee109bccee5ad00881` |
| `adair-single-denoise.ckpt` | `17acf9d598a18b5b86e26718377827a98fd09d075c6547b76c188ce9e3bd3f77` |
| `adair-single-derain.ckpt` | `7a9558ae5a1e096da0d9633f5d38c34270f8aa9f99f680ef1d4a991f0f312a81` |
| `adair3d.ckpt` | `f3822d9c2eaf4a812f4122c5ec0082bc8eaf2bee9cb2b3a961d4984ed05937fb` |
| `adair5d.ckpt` | `e5b8ea892b68057f7d20265ac92585286362b0512c755fddd46681364d17dcf9` |

All checkpoints load cleanly onto the reference architecture.

## Availability of single-task specialists (strategic)

Verified clean-loading single-task checkpoints: `adair-single-dehaze.ckpt`, `adair-single-denoise.ckpt`, `adair-single-derain.ckpt` — covering **dehaze, denoise, derain**.

**All three specialists for the 3-degradation protocol are available.** This makes the specialist→generalist (multi-teacher) direction viable in Phase 02 with no third-party model sourcing.

Architecturally they are identical to the all-in-one teacher — every checkpoint loads onto the same `AdaIR(decoder=True)` with the same parameter count — so one codebase, one loading path, one licence.

### Confound: the specialists were NOT trained on a common protocol

| checkpoint | epoch | global_step | steps/epoch |
|---|---|---|---|
| `adair-single-dehaze.ckpt` | 49 | 450,850 | 9,017 |
| `adair-single-denoise.ckpt` | 149 | 800,550 | 5,337 |
| `adair-single-derain.ckpt` | 49 | 150,000 | 3,000 |
| `adair3d.ckpt` | 149 | 650,700 | 4,338 |
| `adair5d.ckpt` | 149 | 745,500 | 4,970 |

Epoch counts, step counts and steps-per-epoch all differ across the specialists and against the all-in-one. Differing steps-per-epoch implies **differing training-set sizes**, i.e. task-specific training protocols rather than one shared regime.

**Consequence for the specialist→generalist premise:** any measured specialist-over-all-in-one advantage is *confounded* — part of it is specialisation, part is simply a different (often longer) training protocol on a different data mix. A student inheriting that surplus would be inheriting both, and the claim "specialist knowledge transfers" would be weaker than it appears. This does not kill the option, but it must be stated whenever the gap is quoted.

> Recorded as available. **Not** in scope for Phase 01 — no multi-teacher infrastructure is built in this task. The gap itself is measured under our locked conventions at G3.

## All-in-one training composition (traced from source)

Read from `utils/dataset_utils.py` @ `ccb8b98`, to interpret the specialist-gap confound. Two structural facts:

**1. There is no per-batch task balancing.** `sample_ids` is a flat concatenation of the per-task streams (`dataset_utils.py:155-168`), shuffled by the DataLoader. A task's share of training is therefore exactly its list length — nothing rebalances it per batch or per epoch.

**2. The per-task repeat multipliers are wildly asymmetric:**

| task | source list | repeat | line |
|---|---|---|---|
| denoise | `noisy/denoise.txt` (BSD400+WED subset) | **x3 per sigma**, three sigma streams | `:62,67,72` |
| derain | `rainy/rainTrain.txt` | **x120** | `:119` |
| dehaze | `hazy/hazy_outside.txt` | **x1** | `:83` |
| deblur | GoPro dir listing | x5 (5-degradation only) | `:96` |
| enhance | LOL dir listing | x20 (5-degradation only) | `:105` |

Deraining is repeated **120x** while dehazing is used **once**. The absolute counts depend on the `.txt` index files, which ship with AdaIR's training data rather than the repository, so exact proportions cannot be computed here — but the multipliers are unambiguous and are the dominant term.

**Bearing on the specialist gap.** Dehazing showed by far the largest specialist advantage (**+0.732 dB**, versus +0.24-0.31 for the other tasks). It is also the *only* task with no repetition in the all-in-one mix, while its specialist trained at 9,017 steps/epoch against the all-in-one's 4,338. Both point the same way: a meaningful share of that +0.732 dB is plausibly **exposure**, not specialisation. Treat it as an upper bound.

**Bearing on our own sampler.** The Task 2 specification calls for a mixed-task sampler balancing degradation types *within* each batch. AdaIR does not do this. That is a deliberate deviation on our part and must be recorded whenever our training mix is compared with theirs.

## Notes

- These are **full Lightning training checkpoints** (~346 MB ≈ 3× the 28.78M parameters: weights plus two Adam moments), not inference-only exports. Weights live under `state_dict` with a uniform `net.` prefix from the `AdaIRModel` wrapper (`test.py:21`); it is stripped before loading.
- Loading is verified with `strict=False` **and then asserted** to have produced no missing and no unexpected keys, which is stricter than `strict=True` alone because it also reports what would have been silently ignored.

---

## CORRECTION (2026-09-07): the exposure confound in this document runs the OPPOSITE way

The section above concluded that the single-task specialists' advantage over the all-in-one
teacher is confounded by training protocol -- "part is exposure, not specialisation" -- and
treated the dehaze figure as an upper bound. **That is backwards.** Re-derived in
`cvpr2027/evidence/specialist_exposure_audit.md`:

| task | AIO presentations | specialist presentations | ratio | measured gap |
|---|---:|---:|---:|---:|
| denoise | 6,404,400 | 6,404,400 | **1.00x** | +0.270 |
| derain | 3,600,000 | 1,200,000 | **0.33x** | +0.254 |
| dehaze | 10,820,400 | 3,606,800 | **0.33x** | +1.259 |

The specialists saw the **same or one third as much data** and still won. Exposure cannot
explain the advantage; on derain and dehaze it runs the wrong way.

**Why this document got it wrong.** The checkpoints do not store `batch_size` or
`num_gpus`, so `global_step` is not interpretable as exposure. Recovering per-GPU batch = 8
from the fixed stream sizes in `dataset_utils.py` gives exact fits (denoise 4,744x9 =
42,696; derain 200x120 = 24,000), re-derives the hazy list two independent ways
(72,136-72,143 against published OTS 72,135), and passes an untuned cross-check on
`adair5d` (GoPro x5 + LOL x20 = 20,215; predicted 20,193-20,255).

Two specific claims above are withdrawn:
1. **"9,017 vs 4,338 steps/epoch"** is batch-confounded: 9,017 at bs8 on 1 GPU against
   4,338 at bs32 on 4 GPUs. Per-epoch dehaze exposure is **identical**; the all-in-one
   simply ran 3x more epochs.
2. **"dehaze is the only task with no repetition"** was read as deprivation. It is the
   opposite: at ~72k images a x1 factor still makes dehaze **52.0% of the mix**, the
   dominant task, while derain's x120 over 200 images buys only 17.3%.

**And the gaps are probably lower bounds.** The derain and dehaze specialists are 50-epoch
snapshots frozen at 89.9% of base learning rate, 21% into their cosine schedule (the
all-in-one is at 8.5%, 81% through). They are un-annealed mid-training checkpoints that win
anyway.

**What still cannot be attributed from checkpoints alone**, stated plainly: update count
versus batch size, learning-rate schedule position, and task interference versus capacity
sharing. Separating those needs a single-task control trained on the specialist's stream
under the all-in-one's protocol (bs32, 150 epochs, same cosine, same seed).

**Bearing on the per-task-teacher decision.** This removes the protocol objection but does
not by itself make specialist teachers worth using -- and per-task, the advantage is not
where the mean suggests. On derain there is effectively nothing to attribute: the median is
**-0.023 dB**, the specialist wins only **49%** of images, and the mean is carried by a
single +10.83 dB outlier. On dehaze the +1.259 is a distribution shift, not a uniform win:
median +1.342, wins 63.9%, but **loses by more than 0.5 dB on 30.9%** of images. Combined
with the teacher-disagreement measurement (agreement 44.2 dB denoise / 41.8 derain / 33.2
dehaze), dehaze remains the only task where a specialist teacher has anything to offer.
