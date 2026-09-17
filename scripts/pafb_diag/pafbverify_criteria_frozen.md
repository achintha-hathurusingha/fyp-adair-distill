# PAFB port — PRE-REGISTERED ACCEPTANCE CRITERIA (VERIFIER)

Frozen before reading `src/models/pafb.py`. All numbers on the right-hand side
are my own Phase 1 measurements of the READ-ONLY original at
`/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter`, not quotes from
their `results/*.json`.

| # | criterion | tolerance | fails the arms? |
|---|---|---|---|
| **AC1** | Vendored `spatial_lowpass/{pyramid,pooling_pyramid,blend}.py` reproduce the original's output on the same input and seed | **max abs diff == 0.0 exactly** (it is a file copy; anything nonzero means it was edited) | yes |
| **AC2** | Pyramid level→sigma preserved: 0.777 / 1.945 / 3.947 / 7.918 / 15.835 (circular, 256²); deployed 8-branch pooling bank 0.050 / 0.777 / 1.050 / 1.945 / 4.181 / 8.497 / 17.047 / (global, non-Gaussian) | within **2%** | yes |
| **AC3** | DC gain exactly 1.0 at every cutoff, both modes (the INT8-overflow guarantee; verified exact in the original) | **\|H(0,0) − 1\| < 1e-5** | yes |
| **AC4** | Exact identity at init (para1=0, para2=1) | **max\|PAFB(x,y) − y\| == 0.0 exactly** | yes |
| **AC5a** | At exact init, the ONLY params with zero grad are those gated behind para1=0 — no others | exact set match | yes |
| **AC5b** | With para1 forced nonzero, **every** learnable param gets \|grad\| > 0 | **zero exceptions** (the DFMG failure) | yes |
| **AC5c** | Blur kernel is a non-learnable **buffer** holding exactly binomial [1,2,1;2,4,2;1,2,1]/16 | max abs diff == 0.0; `requires_grad == False` | yes |
| **AC5d** | After 1 optimiser step from init, para1 ≠ 0 so the branch unlocks | \|para1\| > 0 | yes |
| **AC6** | **THE MODE CHECK.** `spatial` fed a spatially-constant weight map == `scalar` | **max abs diff < 1e-5** | **yes — voids the experiment** |
| **AC6b** | Modes have **identical parameter count** (achievable: a per-pixel 1×1 rate head has identical params — measured 125,858/33,026/9,074/2,690 at dec0..3) | **exactly equal** | yes |
| **AC6c** | Modes have identical ONNX op-type *sets* | exact | yes |
| **AC6d** | MAC delta between modes attributable solely to running the rate head at full resolution | ≤ **4%** (I measure 2.9–3.9%) | no, but must be reported |
| **AC6e** | The only source-level difference is presence/absence of the global average pool before the rate head | code inspection | yes |
| **AC7a** | **Softmax count == 0** in the exported graph | `Softmax` is in the gate's `FORBIDDEN` map and the w24 baseline emits **none** | **yes — terminal FAIL** |
| **AC7b** | No new UNKNOWN op types. The original emits `ReduceMax`, and in pooling mode `Equal`/`Expand`/`Where`, none of which are in ALLOWED or HISTORICAL | zero new UNKNOWN | **yes — terminal FAIL** |
| **AC7c** | New ALLOWED ops (`AveragePool`, `Resize`) → CONDITIONAL, not PASS; needs the AI Hub INT8 job before any latency claim | reported, not waived | no |
| **AC7d** | Any softmax replacement must still satisfy AC3 exactly. `Div` is NOT new (baseline has 136) so normalise-by-sum is legal on op-type grounds, but Div is INT8-CAUTION so growth escalates to CONDITIONAL | — | no |
| **AC8** | Budget vs 16,632,387 params / 9.3275 G MACs @256²: ≤ **+2.00%** params, ≤ **+8.00%** MACs. Achievable: 3-block AdaIR-style insertion measures **+1.01% / +4.55%** | gate C1 | yes |
| **AC9** | No training-only parameter in the exported graph; every inserted block has ≥1 live parameter | gate C4 | yes |
| **AC10** | Same seed, same host: two constructions give bitwise-identical init and forward | max abs diff == 0.0 | yes |

## Known caveat to carry forward (not an acceptance criterion)

At the **actual decoder feature sizes** the block runs on, the fraction of
output power no shift-invariant `H` can explain is **6–37%**, not the <1%
measured at 256². It is boundary-driven, not aliasing, and a true Gaussian is
worse — but it means the block is not a clean stationary low-pass filter at
depth, which blurs the scalar/spatial contrast the arms are built on.
