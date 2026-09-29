# FL-V2 progress (val PSNR; deltas vs S11-W24-KD s0 and S47 seed 0 at the same iteration)

| it | FL dn / dr / dh | − S11 (dn / dr / dh) | − S47 (dn / dr / dh) | clamp eng | premax | clip | flags |
|---|---|---|---|---|---|---|---|
| 3000 | 25.76 / 27.39 / 23.52 | -0.29 / +1.64 / -0.35 | +0.16 / -0.36 / +0.02 | 0.0% | 9.45 | 5.7% | ok |
| 6000 | 29.16 / 30.80 / 25.61 | -0.39 / +0.23 / -1.70 | — | 0.0% | 8.49 | 0.6% | dehaze behind (vs S11-FL: -0.55 / -0.15 / -1.23) |

**STOPPED 2026-09-29 ~15:20 at 6k by user decision** ("FL-V2 cannot compete with S11"); `last.pth` (6k) kept in
runs/1p5b/FL-V2/FL-V2_seed0_20260929_093001/. Ran at ~2.2 s/it because devon's GPU was shared with another job (PID 4170552).
Redesign in progress: reports/field_layer/v3/ (Agent A = block, Agent B = architecture).
