# KD checkpoint index

Generated 2026-09-17 22:34 by `scripts/make_kdlog.py`. Every path below was resolved
on disk and confirmed to exist at generation time.

**Why this file exists.** Checkpoints have been lost twice here. The
`S11-W24` / `S11-W32` / `S11-W16-DEEP` weights lived only in `/tmp` and were
the sole evidence behind three published table rows until they were rescued
into `artifacts/s11_orphans/`. A row in a results table is only as good as the
bytes it can be traced back to.

Teacher reference on our clean sets: denoise **31.2534**, derain **38.6412**,
dehaze **30.0719**, mean **33.3222**.

| host | arm | iter | last.pth | MB | denoise | derain | dehaze | mean | vs teacher |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| qbits | **S30-MAX** | 180000 | `runs/s30_max/S30-MAX/S30-MAX_seed0_20260912_235505/last.pth` | 455 | 31.083 | 37.156 | 30.252 | **32.830** | -0.492 |
| devon | **S11-W24-KD** | 90000 | `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth` | 256 | 30.959 | 36.222 | 30.372 | **32.518** | -0.805 |
| devon | **S13-DW** | 90000 | `runs/s13_dw/S13-DW/S13-DW_seed0_20260905_155340/last.pth` | 256 | 30.924 | 36.569 | 29.564 | **32.352** | -0.970 |
| devon | **S11-W24-KD** | 90000 | `runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth` | 256 | 30.937 | 36.142 | 29.813 | **32.297** | -1.025 |
| devon | **S11-W24-KD** | 90000 | `runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211/last.pth` | 256 | 30.940 | 36.058 | 29.811 | **32.270** | -1.052 |
| devon | **S11-W32-KD** | 78000 | `runs/s11_w32_kd/S11-W32-KD/S11-W32-KD_seed0_20260908_135759/last.pth` | 452 | 30.971 | 36.425 | 29.241 | **32.212** | -1.110 |
| devon | **S17-W24-DFMG** | 90000 | `runs/s17_w24_dfmg/S17-W24-DFMG/S17-W24-DFMG_seed0_20260907_071901/last.pth` | 256 | 30.943 | 36.030 | 29.568 | **32.180** | -1.142 |
| qbits | **S12-SBG** | 90000 | `runs/s12_sbg/S12-SBG/S12-SBG_seed0_20260905_023146/last.pth` | 116 | 30.813 | 35.268 | 29.830 | **31.970** | -1.352 |
| devon | **B0V3-KD-FEAT-LN** | 90000 | `runs/b0v3_kd_feat_ln/B0V3-KD-FEAT-LN/B0V3-KD-FEAT-LN_seed0_20260903_182128/last.pth` | 115 | 30.756 | 35.179 | 29.278 | **31.738** | -1.584 |
| devon | **S27-TGR** | 48000 | `runs/s27_tgr/S27-TGR/S27-TGR_seed0_20260909_022611/last.pth` | 256 | 30.845 | 35.621 | 28.377 | **31.614** | -1.708 |
| devon | **B0V3-DFMG** | 90000 | `runs/b0v3_dfmg/B0V3-DFMG/B0V3-DFMG_seed0_20260903_031753/last.pth` | 115 | 30.589 | 35.268 | 28.707 | **31.522** | -1.801 |
| qbits | **B0V3-DFMG-DFC** | 90000 | `runs/b0v3_dfmg_dfc/B0V3-DFMG-DFC/B0V3-DFMG-DFC_seed0_20260903_234956/last.pth` | 115 | 30.570 | 35.243 | 28.714 | **31.509** | -1.813 |
| devon | **B0V3-DFMG** | 51000 | `runs/b0v3_dfmg_fresh/B0V3-DFMG/B0V3-DFMG_seed0_20260904_022533/last.pth` | 115 | 30.592 | 35.383 | 28.488 | **31.487** | -1.835 |
| qbits | **B0V3-DFMG** | 90000 | `runs/b0v3_dfmg_fresh/B0V3-DFMG/B0V3-DFMG_seed0_20260904_022533/last.pth` | 115 | 30.592 | 35.383 | 28.488 | **31.487** | -1.835 |
| devon | **B0V3-DFMG-DFC** | 69000 | `runs/b0v3_dfmg_dfc/B0V3-DFMG-DFC/B0V3-DFMG-DFC_seed0_20260903_234956/last.pth` | 115 | 30.521 | 35.097 | 28.366 | **31.328** | -1.994 |
| devon | **B0V3-DFMG** | 90000 | `runs/b0v3_dfmg_s2/B0V3-DFMG/B0V3-DFMG_seed2_20260907_003041/last.pth` | 115 | 30.583 | 35.307 | 28.026 | **31.306** | -2.017 |
| devon | **S26-GML** | 45000 | `runs/s26_gml/S26-GML/S26-GML_seed0_20260909_023616/last.pth` | 256 | 30.650 | 34.588 | 28.234 | **31.158** | -2.165 |
| devon | M-DEHAZE-KD-FEAT | 20 | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_020129/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FEAT | 20 | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_020422/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FEAT | 20 | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_020628/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FEAT | 5 | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_021635/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FEAT | 60000 | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_021810/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FREQ | 50 | `runs/1p5b/M-DEHAZE-KD-FREQ/M-DEHAZE-KD-FREQ_seed0_20260827_230527/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FREQ | 60000 | `runs/1p5b/M-DEHAZE-KD-FREQ/M-DEHAZE-KD-FREQ_seed0_20260827_230724/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-FREQ | 2000 | `runs/1p5b/M-DEHAZE-KD-FREQ/M-DEHAZE-KD-FREQ_seed1_20260828_092044/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | B0V2-KD-FEAT | 90000 | `runs/b0v2_kd_feat/B0V2-KD-FEAT/B0V2-KD-FEAT_seed0_20260828_193951/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | B0V2-KD-FEAT-CACHED | 12000 | `runs/b0v2_kd_feat_cached/B0V2-KD-FEAT-CACHED/B0V2-KD-FEAT-CACHED_seed0_20260829_181115/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | B0V2-KD-FEAT-COND | 69000 | `runs/b0v2_kd_feat_cond/B0V2-KD-FEAT-COND/B0V2-KD-FEAT-COND_seed0_20260828_200459/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | B0V2-KD-FEAT-COND-DECFILM | 3000 | `runs/b0v2_kd_feat_cond_decfilm/B0V2-KD-FEAT-COND-DECFILM/B0V2-KD-FEAT-COND-DECFILM_seed0_20260902_213848/last.pth` | 114 | — | — | — | — | *not re-scored* |
| devon | B0V3-DFMG-BANK | 6000 | `runs/b0v3_dfmg_bank/B0V3-DFMG-BANK/B0V3-DFMG-BANK_seed0_20260903_222012/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | B0V3-DFMG-V2 | 24000 | `runs/b0v3_dfmg_v2/B0V3-DFMG-V2/B0V3-DFMG-V2_seed0_20260903_180258/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | B0V3-KD-FEAT | 90000 | `runs/b0v3_kd_feat/B0V3-KD-FEAT/B0V3-KD-FEAT_seed0_20260831_083259/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD | 60000 | `runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed0_20260805_002104/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD | 60000 | `runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed1_20260805_095707/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD | 60000 | `runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed2_20260805_111813/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-W05 | 60000 | `runs/demo_dehaze_kdweight/M-DEHAZE-KD-W05/M-DEHAZE-KD-W05_seed0_20260809_014334/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DEHAZE-KD-W20 | 60000 | `runs/demo_dehaze_kdweight/M-DEHAZE-KD-W20/M-DEHAZE-KD-W20_seed0_20260809_014748/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | M-DERAIN-KD | 60000 | `runs/demo_derain_kd/M-DERAIN-KD/M-DERAIN-KD_seed0_20260806_195028/last.pth` | 113 | — | — | — | — | *not re-scored* |
| devon | DERAIN-ONLY-KD | 90000 | `runs/derain_only_kd/DERAIN-ONLY-KD/DERAIN-ONLY-KD_seed0_20260902_115254/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | DERAIN-ONLY-KD | 3000 | `runs/derain_only_kd_s1/DERAIN-ONLY-KD/DERAIN-ONLY-KD_seed1_20260902_213949/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | S21-DLW | 72000 | `runs/s21_dlw/S21-DLW/S21-DLW_seed0_20260909_162648/last.pth` | 256 | — | — | — | — | *not re-scored* |
| devon | B0V3-KD-K11 | 15000 | `runs/s33_b0v3_kd_k11/B0V3-KD-K11/B0V3-KD-K11_seed0_20260831_231418/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | B0V3-KD-K11 | 42000 | `runs/s33_b0v3_kd_k11_v2/B0V3-KD-K11/B0V3-KD-K11_seed0_20260901_034333/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | B0V3-KD-ORI | 3000 | `runs/s33_b0v3_kd_ori_v2/B0V3-KD-ORI/B0V3-KD-ORI_seed0_20260901_145048/last.pth` | 115 | — | — | — | — | *not re-scored* |
| devon | B0V3-KD-FEAT | 90000 | `runs/s33_ctrl_live/B0V3-KD-FEAT/B0V3-KD-FEAT_seed0_20260901_045505/last.pth` | 115 | — | — | — | — | *not re-scored* |
| qbits | M-DEHAZE-KD-FEAT | 34000 | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_021810/last.pth` | 114 | — | — | — | — | *not re-scored* |
| qbits | B0V3-DFMG | 33000 | `runs/b0v3_dfmg/B0V3-DFMG/B0V3-DFMG_seed0_20260903_031753/last.pth` | 115 | — | — | — | — | *not re-scored* |
| qbits | B0V3-DFMG | 6000 | `runs/b0v3_dfmg_s1/B0V3-DFMG/B0V3-DFMG_seed1_20260903_235431/last.pth` | 115 | — | — | — | — | *not re-scored* |
| qbits | S11-W24-KD | 45000 | `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth` | 256 | — | — | — | — | *not re-scored* |
| qbits | S11-W24-KD-LONG | 180000 | `runs/s11_w24_kd_long/S11-W24-KD-LONG/S11-W24-KD-LONG_seed0_20260908_140220/last.pth` | 256 | — | — | — | — | *not re-scored* |
| qbits | S13-DW | 27000 | `runs/s13_dw_s1/S13-DW/S13-DW_seed1_20260907_155447/last.pth` | 256 | — | — | — | — | *not re-scored* |
| qbits | S14-DWF | 15000 | `runs/s14_dwf/S14-DWF/S14-DWF_seed0_20260905_181502/last.pth` | 256 | — | — | — | — | *not re-scored* |
| qbits | S14-DWF | 9000 | `runs/s14_dwf_noaux_abandoned/S14-DWF/S14-DWF_seed0_20260905_155344/last.pth` | 256 | — | — | — | — | *not re-scored* |

## Notes

* **Best overall with KD: `S30-MAX`** (w32 + MDTA + 180k) — but it FAILED its
  pre-registered bar (derain >= 37.50, landed 37.156) and is **not NPU-legal**:
  MDTA emits Softmax and MatMul, both forbidden.
* **Best DEPLOYABLE with KD: `S11-W24-KD`** — 16,632,387 params, 4.835 ms,
  1347/1347 layers on a Galaxy S24 at INT8. The 0.313 dB between it and
  S30-MAX is roughly what deployability currently costs.
* `last.pth` is the honest checkpoint. `best.pth` is selected on the
  validation sets, which for these runs ARE the test sets, so it is model
  selection on test — use `last.pth` for any reported number.
* Every run also keeps `best.pth`, `config.yaml`, `history.json`, `seed.txt`
  and `train.log` in the same directory.
* Rescued orphans live in `artifacts/s11_orphans/` on devon.

## A hazard this index exposed: the same path holds different weights on the two hosts

Several run directories exist on BOTH machines at the identical relative path,
with DIFFERENT iteration counts. Reading `runs/<x>/...` without naming the host
is therefore ambiguous:

| path | devon | qbits |
|---|---:|---:|
| `runs/b0v3_dfmg_fresh/...` | 51,000 | 90,000 |
| `runs/b0v3_dfmg/...` | 90,000 | 33,000 |
| `runs/s11_w24_kd/...` | 90,000 | 45,000 |
| `runs/1p5b/M-DEHAZE-KD-FEAT/...20260828_021810` | 60,000 | 34,000 |

`s11_w24_kd` is the benign case and is already documented: that arm ran 0-45k on
qbits and 48k-90k on devon, so the qbits copy is the first leg of the same run.
The others are not that — they are separate executions of the same arm that were
never reconciled, and the qbits `b0v3_dfmg_fresh` is 39,000 iterations FURTHER
along than the devon one carrying the same name.

**Always cite host + path + iteration together.** This is the same class of
failure as the `/tmp` orphans: a number that cannot be traced to specific bytes
on a specific machine is not reproducible, and two of this projects retracted

## A hazard this index exposed: the same path holds different weights on the two hosts

Several run directories exist on BOTH machines at the identical relative path,
with DIFFERENT iteration counts. Reading `runs/<x>/...` without naming the host
is therefore ambiguous:

| path | devon | qbits |
|---|---:|---:|
| `runs/b0v3_dfmg_fresh/...` | 51,000 | 90,000 |
| `runs/b0v3_dfmg/...` | 90,000 | 33,000 |
| `runs/s11_w24_kd/...` | 90,000 | 45,000 |
| `runs/1p5b/M-DEHAZE-KD-FEAT/...20260828_021810` | 60,000 | 34,000 |

`s11_w24_kd` is the benign case and is already documented: that arm ran 0-45k on
qbits and 48k-90k on devon, so the qbits copy is the first leg of the same run.
The others are not that — they are separate executions of the same arm that were
never reconciled, and the qbits `b0v3_dfmg_fresh` is 39,000 iterations FURTHER
along than the devon one carrying the same name.

**Always cite host + path + iteration together.** This is the same class of
failure as the `/tmp` orphans: a number that cannot be traced to specific bytes
on a specific machine is not reproducible, and two of this project's retracted
claims came from exactly that.

## Not re-scored

Roughly two thirds of the rows above have no clean re-score. Most are early or
abandoned runs where it does not matter. Two do:

* `S11-W24-KD-LONG` @180,000 on qbits — the 180k schedule arm, whose in-training
  numbers are 31.025 / 36.665 / 30.231 (mean 32.640, −0.682 vs teacher). It is
  the second-best KD model we have and it has never been through
  `rescore_arm.py`, so its authoritative figures do not exist.
* `S21-DLW` @72,000 on devon — stopped early, derain +0.474 over its control on
  24 of 24 checkpoints.
