# S56-SCENES-CONT: new hazy scenes (fix 3)

Status: **ABANDONED** (2026-10-06). Finished 30k on elgin GPU 2 at 05:33; final validation
30.968 / 37.153 / **29.219** / 32.447 (noise / rain / haze / Mean3), haze ~1 dB below the
S52 control (30.33 at 27k) and S48 (30.29). Haze tests (`summary_s53_s56.md`): darkest
model on SOTS unseen scenes (+6.3/255) and the seen/unseen gap got LARGER (5.69 dB vs
4.82 for S48): seen scenes improved, unseen did not, so the new scenes did not reduce
memorisation. Only real haze moved, slightly (O-HAZE 16.61 / NH-HAZE 12.34, best of all
models, +0.16 / +0.13 over S48). Likely cause: the new scenes' crisp BSD/WED clean targets
teach stronger, darker dehazing than SOTS/OTS's slightly hazy targets reward.
Data and checkpoint kept (`DehazeNew/`, 5.9 GB on elgin; checkpoint copy in
`Nuwan/fyp-s56-results/` on devon) in case a later real-haze experiment wants them.

Original setup: on **elgin GPU 2** (Quadro RTX 5000, fp32), ~2,040 it/h, 30k steps.
Everything on elgin's local NVMe under `/mnt/minura/minura/`:

- code: `fyp-s56/` (snapshot of `Nuwan/fyp-s53` + S56 changes; `configs/paths.local.yaml`
  rewritten for the NVMe), arm `S56-SCENES-CONT`, config `configs/train/s56_scenes_cont.yaml`
- run: `fyp-s56/runs/1p5b/S56-SCENES-CONT/S56-SCENES-CONT_seed0_20261005_092637/`
- env: `envs/s56` (venv on the system Python 3.12, torch 2.5.1+cu124; the old env on
  `/mnt/gpu-nfs-share` was too slow to import from)
- data: `data/Train/DehazeMix` = OTS (hard links) + `DehazeNew` (new scenes)

## The new data (`fyp-s56/scripts/make_new_haze_v2.py`)

- Sources: 5,144 BSD400+WED clean images (never used as haze targets). A CLIP ViT-B/32
  zero-shot filter kept **1,507 outdoor daytime scenes** (dropped close-ups, portraits,
  animals, indoor, night, underwater, top-down shots); see `DehazeNew/scene_filter.csv`.
- Haze: `I = J*t + A*(1-t)`, `t = exp(-k*d)`, `d` from Depth Anything V2 Small, A from
  OTS's {0.8..1.0}. Each image's hazy-input PSNR is drawn from OTS's own distribution at
  its beta level and k is solved per image, so every level matches OTS:

  | level (beta) | new median [p10, p90] | OTS |
  |---|---|---|
  | L0 (0.04) | 24.77 [22.14, 27.64] | 24.78 [22.22, 27.71] |
  | L3 (0.10) | 17.46 [15.26, 20.45] | 17.56 [15.34, 20.49] |
  | L6 (0.20) | 12.91 [10.67, 16.00] | 12.94 [10.68, 16.03] |

- 35 variants per scene (as OTS) = **52,224 images** (521 unreachable targets skipped).
  Haze scenes 2,061 -> 3,568; new scenes are ~49% of haze samples over the run.
- v1 (fixed k per level, no scene filter) was discarded after its preview showed grey
  dark rooms, glowing night scenes and a much wider strength spread:
  `s56_new_haze_preview_20.jpg` (v1) vs `s56_new_haze_preview_20_v2.jpg` (final).

## The training change

S52-CTRL-CONT's recipe exactly (S48 90k EMA, 30k continuation, 128 crops, S48's full
loss, all-in-one teacher, fp32, effective batch 32), except the haze data, and:
- **no KD on new-scene samples** (`data.kd_exclude_prefix: NEWHZ`): the teachers never
  saw these scenes and are biased on unseen ones; they get the GT loss only;
- micro-batch 16 x accum 2 instead of 4 x 8 (same per-step samples and loss; elgin's
  GPU is not shared).

Smoke test: starts from S48 (32.780 at step 20), KD mask active, 7.0 GB peak.
Control: S52-CTRL-CONT on aberdeen. Read: see the config header (pre-registered).
