# Data-pipeline review: S48-ENCKD (`configs/train/s48_enckd.yaml`)

Date 2026-10-06. Scope: the data side only, from config to the tensors the student and
teacher receive, plus the evaluation sets and loaders. Model, losses, KD, precision, EMA,
schedule and resume mechanics are covered by the other reviewer, so they are not covered here.
The one exception is the data-stream position on resume, which is a data-pipeline property.

Run reviewed: `runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/`. It was resumed three
times: at 39k (devon), at 45k (aberdeen) and at 57k (devon).

Every runtime claim below is reproducible. The scripts are in `reports/pipeline_review/checks/`
and their outputs are in `checks/out_*.txt`. Run them from the repo root with
`CUDA_VISIBLE_DEVICES= taskset -c 0-7,12-31 nice <env>/bin/python reports/pipeline_review/checks/<script>.py`.
Everything runs on CPU and no repo file outside this directory was modified.

**Labels.** VERIFIED means reproduced at runtime. PLAUSIBLE means established from the code
only.

**Is this the code that actually ran?** `src/data/build.py` and `datasets.py` on devon
were edited on Oct 2 at 23:13, after the run was launched. Their sha256 now differs from
`source_aberdeen.sha256`. I fetched aberdeen's copy and diffed it: the only differences are
the additive `desnow` task entries. The decisive check is the next one. Both gradient-spike
dumps that the trainer saved contain real training micro-batches, and the current code
reproduces both of them bit-exactly from `dataset[sampler batch]`
(`checks/out_spike_replay.txt`). Aberdeen's training-file listing (names and byte sizes) is
identical to devon's for all five training directories. Both hosts run pillow 10.4.0 and
numpy 2.4.6. So what is reviewed here is what trained. **VERIFIED**

---

## (a) Pipeline diagram

```
configs/train/s48_enckd.yaml
  data: patch 128, micro-batch 16, sigmas [15,25,50], mixed_task, num_workers 6, cache 0.75 GB/worker
  train: accum_steps 2   schedule: total_iters 90000
        |
src/train/train.py:1370 build_config -> :1416  length = 90000 * 2 * 16 = 2,880,000 samples
        |  :1446-1461 mixed_task -> build_multitask_loader(resolve_task_sources(tasks, data_root))
        v
src/data/build.py:305 MultiTaskTrainDataset
   items (resolved up front, sorted recursive listing, build.py:47-50, 363-377):
     denoise  Train/Denoise                        5,144 clean (4,744 WED .bmp + 400 BSD400 .jpg)
     derain   Train/Derain/{input,target}          200 pairs, identical basename (datasets.py:79)
     dehaze   Train/Dehaze/synthetic/part1-4 ->    72,135 hazy -> 2,061 clear via id_A_beta -> id
              Train/Dehaze/clear                   (datasets.py:77, suffix fallback :84; exactly 35 hazy/clear)
   index space = 3 equal streams, stream_length 960,000 (build.py:379-387, 394-397)
     [0,960k) denoise | [960k,1.92M) derain | [1.92M,2.88M) dehaze ; file = local % n_files
   __getitem__(idx) (build.py:423-456), rng = default_rng((seed, idx))   <- per-index, worker-independent
     load PIL .convert("RGB") uint8 HWC, base=1 (no crop)   datasets.py:46-52, build.py:405-408
     _pad_to_patch (reflect, bottom/right)  build.py:154-160   <- never triggers (no image < 128)
     paired_random_crop 128 (same top/left)  transforms.py:38-41
     hflip p=0.5 -> rot90 k~U{0,1,2,3} (same op on both)  transforms.py:53-59
     denoise only: sigma = sigmas[local % 3]; noise N(0,1)*sigma added to the uint8 CROP in
                   float64, clip [0,255], .astype(uint8) (truncation)  build.py:447-451, degradations.py:91-92
     to_tensor: CHW float32 /255 -> [0,1], RGB, no mean/std normalisation  datasets.py:55-58
     returns (degraded[3,128,128], clean[3,128,128], {"task": 0|1|2, "sigma": 15|25|50 or -1})
        |
src/data/sampler.py BalancedTaskBatchSampler (build.py:506-509), num_batches 180,000 = exactly 1 pass
   per micro-batch: 5 slots/task + 1 extra rotated (sampler.py:103-111) -> (6,5,5),(5,6,5),(5,5,6)
   within-task walk of a seeded permutation (sampler.py:120-127,132-151); set_epoch never called
        |
DataLoader(batch_sampler, 6 workers, pin_memory, persistent, prefetch 4)  build.py:510-515
        |
Trainer.train  trainer.py:1218  `for batch in self.loader:`  (fresh iterator on every launch)
   micro-batch: degraded [16,3,128,128] f32, clean [16,3,128,128] f32, task [16] int64, sigma [16] f64
   optimizer step = 2 micro-batches = 32 samples, composition (11,11,10)/(11,10,11)/(10,11,11)
   student: self.model(degraded)                     trainer.py:1233
   teacher: self.teacher.forward_with_latent(degraded.float())   trainer.py:1394 (same tensor, fp32)
            encoder-KD hooks fire inside the same teacher call (trainer.py:187)

Validation every 3k (EMA weights, trainer.py:1125-1176) through src/eval/evaluate.py:
   bsd68 (68): crop_to_multiple(16) (metrics.py:210-221), then noise per sigma, seed = sha256(filename)
   rain100L (100 pairs), sots_clean (424 hazy -> 417 GT): full image, centre crop to x16
   batch of 1, full resolution; PSNR/SSIM per image on RGB [0,1], clip both, no rounding,
   no border crop
```

## (b) Measured numbers

### Task proportions (VERIFIED, `checks/out_mixture.txt`)

| measurement | denoise | derain | dehaze |
|---|---|---|---|
| 200 micro-batches drawn through the real DataLoader (provenance labels) | 1067 (33.34%) | 1067 (33.34%) | 1066 (33.31%) |
| micro-batch compositions seen | (6,5,5) x67 | (5,6,5) x67 | (5,5,6) x66 |
| per optimizer step (accumulation 2, 32 samples) | (11,11,10) x34 | (11,10,11) x33 | (10,11,11) x33 |
| full 180,000-batch sampler plan | 33.333% | 33.333% | 33.333% |
| AdaIR's own mix (`third_party/AdaIR/utils/dataset_utils.py:61-72` x3, `:115` x120, `:83` x1) | 32.5% | 16.9% | 50.6% |
| this repo relative to AdaIR | x1.03 | **x1.98** | **x0.66** |

The denoise sigma split over the 200 batches was 15: 356, 25: 341, 50: 370. The sigma is
`local % 3`, and because 5144 ≡ 2 (mod 3) every image cycles through all three sigmas.

Note on the brief: the repeat multipliers (derain x120, denoise x3 per sigma, dehaze x1)
are **not implemented** in `build.py`. They appear only in its docstring, as a description
of AdaIR (`build.py:3-8`). This repo replaces them with equal per-task streams and the
balanced sampler.

### Per-file exposure over a 90k run (VERIFIED)

| | denoise (5,144) | derain (200) | dehaze (72,135 hazy / 2,061 scenes) |
|---|---|---|---|
| uninterrupted run (= S47 control): visits per file | 186-187 | 4,800 | 13-14 (455-490 per scene) |
| S48 as actually run: visits per file | 130-249 | 4,523-5,079 | 0-38 (376-572 per scene); **44 hazy files never seen** |
| S48 distinct crops per file | 80.9 (vs 186.6) | 2,080 (vs 4,800) | 5.8 (vs 13.3) |

### Image sizes (VERIFIED, `checks/out_sizes.txt`)

| set | n | H range (median) | W range (median) | < 128 | modes / format | what the model sees |
|---|---|---|---|---|---|---|
| Train/Denoise | 5,144 | 265-768 (401) | 278-800 (500) | 0 | RGB 5135, RGBA 9; BMP 4744 / JPEG 400 | 128x128 crop |
| Train/Derain in/target | 200/200 | 321-481 | 321-481 | 0 | RGB PNG | 128x128 crop |
| Train/Dehaze hazy | 72,135 | 242-1005 (413) | 500-560 (550) | 0 | RGB JPEG | 128x128 crop |
| Train/Dehaze clear | 2,061 | 242-1005 | 500-560 | 0 | JPEG 1679 / **PNG 382 named .jpg**; RGBA 110 (alpha=255) | 128x128 crop |
| val bsd68 | 68 | 321/481 | 481/321 | 0 | RGB JPEG | 320x480 or 480x320 (0.52% of pixels dropped) |
| val rain100L | 100 | 321/481 | 481/321 | 0 | RGB PNG | 320x480 or 480x320 |
| val sots_clean | 424 | 309-975 (413) | 540-560 | 0 | RGB JPEG in / PNG GT | 400x544 (294), 720x544 (39), up to 960x544; 3.6% of pixels dropped |

Degraded/clean shape mismatches across all 72,335 training pairs: **0**.

The crop draws `top ~ U[0, H-128]` and `left ~ U[0, W-128]` inclusive. The measured mean
normalised offsets are 0.503 and 0.501.

---

## (c) Findings, ranked by severity

### F1. HIGH: every resume restarts the training data stream at sampler batch 0. S48 trained 56.7% of its micro-batches on exact replays, and its control did not. **VERIFIED**

**Where.**
- `src/train/trainer.py:1218` (`for batch in self.loader:` creates a fresh iterator on every launch).
- `src/data/sampler.py:132-137`. `__iter__` always starts at `b = 0` with `cycle = 0`. There is no start offset, and `set_epoch` is never called anywhere.
- `trainer.py:1063-1078`. `load_checkpoint` restores the model, optimizer, EMA, iteration and the global RNGs. It restores **no stream position**.
- The docstrings say the opposite: `build.py:297` claims samples are "reproducible on resume", and `sampler.py:43, 99-100` make the same promise.
- `tests/test_resume.py` covers only RNG and checkpoint round-trips.

**Evidence.** The trainer saved the exact micro-batches of two gradient spikes. Rebuilding
them from the current code (`checks/check_spike_replay.py`):

```
step 31480 (segment from 0):     sampler batches 62960,62961   -> BIT-EXACT MATCH
step 79948 (segment from 57000): sampler batches 45896,45897   -> BIT-EXACT MATCH  (restart: 2*(79948-57000))
                                 sampler batches 159896,159897 -> no match         (continuous: 2*79948)
```

So step 79,948 trained on the data of step 22,948.

**Effect on S48.** The segments [0,39k), [39k,45k), [45k,57k) and [57k,90k) consumed sampler
batches [0,78k), [0,12k), [0,24k) and [0,66k).
- Only 78,000 of 180,000 micro-batches are distinct: 1.248M distinct samples out of 2.88M.
- Batches 0-12k were trained four times. Batches 78k-180k were never trained.
- The whole cosine tail (57k to 90k, falling to lr 1e-6) re-trained the crops, flips and noise realisations of steps 0 to 33k.

**Consequence.**
- The S47-WAVSUB control (`S47-WAVSUB_seed0_20260927_175446`) has no `resumes.jsonl` and no "resumed" lines in its log. It saw 100% fresh samples.
- So the pre-registered S48-vs-S47 read differs in **two** variables: encoder KD and the data stream. Both runs are identical up to step 39k and then diverge in data.
- The final validation deltas cannot be attributed to E1 alone: dehaze 30.294 vs 29.520 (+0.77 dB), derain 37.134 vs 37.243 (−0.11 dB), against bars of 0.10-0.20 dB.
- The same defect affects `M-DEHAZE-KD-FEAT` (resumed at 6k and 34k) and `S35-KD-FREQTEACHER` (resumed at 12k).

**Fix.** Add `start_batch` to `BalancedTaskBatchSampler`. On resume, skip `iteration * accum_steps` batches. This is cheap because only indices are skipped and nothing is decoded; every sample is a pure function of `(seed, idx)`, so the fixed stream is bit-identical to an uninterrupted one. Then either rerun S48 seed 0 uninterrupted, or rerun S47 with S48's resume pattern, before reading E1.

### F2. HIGH for evaluation claims, MEDIUM for arm-vs-arm comparisons: 75 of the 100 Rain100L-test ground truths are pixel-identical to BSD400 images in the denoise training set. **VERIFIED**

**Where.** `configs/train/s48_enckd.yaml:150` says "Rain100L TEST, 100 pairs; 0/200 content overlap". That check compared Rain100L test only against the 200 derain training pairs, not against the other tasks' training data.

**Evidence.**
- `checks/out_leakage.txt`, `checks/out_rain100l_leak_split.txt`.
- The full list is in `rain100L_test_in_denoise_train.txt`.
- The match is an exact sha1 of the decoded array, with no rotation needed. For example, rain-044 = 22093.jpg and rain-016 = 189003.jpg.
- `leakage_top_matches.png` shows the images side by side.

**Consequence.**
- The all-in-one student saw each of these 75 clean backgrounds about 187 times as denoise targets. The AdaIR teacher was also trained on BSD400.
- So Rain100L is not an unseen-content test for any model in this project. The leak is inherited from the published AdaIR protocol, so the numbers stay comparable with the literature, but "leak-free" in the config is wrong.
- Existing per-image results on the final weights (`reports/layer_gap/gap_budget_*.json`) show **no visible memorisation advantage**. Leaked vs not-leaked mean PSNR:

  | model | leaked (75) | not leaked (25) |
  |---|---|---|
  | S48 | 37.07 | 37.31 |
  | S47 | 37.19 | 37.41 |
  | teacher | 38.53 | 38.99 |

  This is not causal evidence: the two subsets differ in content.
- **Recommendation.** Report Rain100L-25 (the not-leaked subset) beside Rain100L-100. For a clean protocol, drop the 75 files from Train/Denoise.

### F3. MEDIUM: there is no held-out validation split, so checkpoint selection and arm-design decisions run on the test sets. **VERIFIED (code + run files)**

**Where.**
- `s48_enckd.yaml:144-152`: `val_tasks` = `test_sets` = bsd68 / rain100L / sots_clean.
- `trainer.py:1651-1653` saves `best.pth` at the maximum mean PSNR on these sets.

**Evidence.** S48 `metrics.json` reports `best_psnr` 32.797 at 87k; the final value is 32.793. S47 reports a best of 32.617 at 66k; its final value is 32.572.

**Consequence.**
- Any number taken from `best.pth` or `best_psnr` is an optimistic, test-selected maximum.
- Over many arms, design choices are adaptively fitted to these 68 + 100 + 424 images.
- The S48 pre-registration reads the final weights, which avoids the checkpoint-selection part but not the adaptive part.
- A small validation split carved from training (with the training exclusion actually wired up through the `list:` key) would remove both.

### F4. LOW-MEDIUM: training sees 128x128 crops but validation runs at 320x480 up to 960x544, while the student uses global pooling. **PLAUSIBLE**

**Where.** The `AdaptiveAvgPool2d(1)` simplified channel attention in `src/models/nafnet.py:73, 117-118`, used by `NAFBlock` in `student_v3.py:118`. Strip pooling and the dark-channel prior also aggregate over the whole input.

**Consequence.**
- Pooled statistics come from a 128² window in training and from up to 32x more area at test time. This is the known train/test inconsistency that TLC (Chu et al., ECCV 2022) fixes for NAFNet and Restormer.
- It probably matters most for dehaze, where haze is global. The same applies to the teacher.
- This sits on the model side. A cheap test is full-image vs 128-tile (or TLC) evaluation of the S48 final weights on sots_clean.

### F5. LOW: validation noise uses the same N(0,1) field for all three sigmas of an image. **VERIFIED**

**Where.** `degradations.py:47-53, 86` seeds with `sha256(filename)` and does not include sigma. It is called from `datasets.py:120`.

**Evidence.** The correlation between the σ15 and σ50 residual fields on the same image is 0.977. It falls short of 1 only because of clipping and truncation. Repeated draws are deterministic.

**Consequence.**
- The three per-sigma PSNRs are not independent realisations, so their spread understates realisation noise.
- This deviates from AdaIR's global stream (already a documented choice).
- It introduces no bias between arms.

### F6. LOW, informational: denoise synthesis truncates rather than rounds, and clips. Training and test match. **VERIFIED**

**Where.** `degradations.py:91-92`: `np.clip(clean + noise*sigma, 0, 255).astype(np.uint8)`, identical to AdaIR `dataset_utils.py:245`. Noise is added after the crop, to the uint8 clean crop.

**Evidence** (600 training samples):

| sigma | residual mean (DN) | residual std | saturated pixels |
|---|---|---|---|
| 15 | −0.50 (away from clip) | 14.4 | 6.1% |
| 25 | −0.47 | 23.7 | 7.8% |
| 50 | — | 44.3 | 15.6% |

BSD68 at test shows the same: residual std 44.7 at σ50.

**Consequence.** A −0.5 DN bias and an effective σ50 of about 44 exist in both training and evaluation, so there is no mismatch. Keep it this way for AdaIR comparability.

### F7. LOW, informational: the task mix deliberately differs from AdaIR's. Derain gets 2x AdaIR's share and dehaze 0.66x. **VERIFIED**

See table (b). Each of the 200 derain pairs is visited 4,800 times in 90k steps, against about 13 per hazy image. The teacher was trained on AdaIR's mix (16.9 / 50.6%).

**Consequence.** This is a documented choice, not a bug. It should be stated wherever the student is compared with AdaIR or where the derain/dehaze trade-off is discussed.

### F8. LOW, informational: 81% of the dehaze training ground truths are JPEG; the SOTS ground truths are PNG. **VERIFIED**

1,679 of 2,061 OTS clear images are JPEG. 382 more are PNG files named `.jpg`, which PIL reads by content, so that part is harmless. The 8x8 blocking is visible in both input and target in the dehaze sample 7667 of `example_training_crops.png` (the yellow grid in the edge overlay).

**Consequence.** The dehaze target contains compression artefacts that the PNG test ground truth lacks. This is inherited from RESIDE and AdaIR.

### F9. INFO: smaller items, all VERIFIED

- **sots_clean double-weighting.** Seven scenes have two hazy variants (424 inputs vs 417 ground truths), so those scenes count twice in the dehaze mean. This matches the SOTS convention (500 inputs vs 492 ground truths).
- **RGBA BMPs.** Nine RGBA BMPs in Train/Denoise have alpha = 0 (00027, 02749, …). `convert("RGB")` drops alpha without compositing, and the RGB content is intact. The 110 RGBA OTS clear images have alpha = 255.
- **Small differences from AdaIR.**
  - Training images are not cropped to a multiple of 16 before patching (`base=1`; AdaIR uses 16).
  - Augmentation is uniform over all 8 dihedral ops including identity. AdaIR's `random.randint(1,7)` (`image_utils.py:136`) never picks identity.
  - Both effects are negligible.
- **Uneven dehaze coverage in the plan.** Within one 960k stream, the first 22,245 sorted hazy files get 14 visits and the rest get 13, about 7.7% more for part1. This is negligible.
- **Cached-teacher path.** It is not used by S48 (`distill.use_cached_teacher` is unset and `cache/` is empty). If enabled, it trains on a fixed, un-augmented crop pool (`cached_teacher_dataset.py:157-170`).

---

## Checked and correct (no issue)

| item | evidence | status |
|---|---|---|
| Degraded and clean cut at identical coordinates; flip and rotation identical on both | independent re-derivation from PIL plus the replicated RNG matches `dataset[idx]` byte-for-byte: 60/60 per task, degraded and clean | VERIFIED |
| Alignment, code-independent | best gradient-correlation over ±4 px shifts x 8 dihedral ops = identity at (0,0) for 40/40 derain and 40/40 dehaze crops; `example_training_crops.png` | VERIFIED |
| Augmentation list | crop 128 → hflip p = 0.498 → rot90 k = 0.247/0.249/0.255/0.249, the same for all tasks; no colour, scale, mixup or cutout; denoise noise is added after augmentation | VERIFIED |
| Dehaze pairing `id_A_beta` → `id` | 72,135 → 2,061, exactly 35 per scene, 0 unparsable names, 0 shape mismatches | VERIFIED |
| Derain pairing by identical basename | 200/200 resolve, 0 mismatches | VERIFIED |
| No padding or resizing in training | no training image has a side < 128; `_pad_to_patch` never fires; no resize anywhere in the path | VERIFIED |
| dtype, range, channel order | float32 CHW in [0,1]; RGB via PIL (byte-equal to PIL RGB arrays); no normalisation, for student and teacher alike | VERIFIED |
| Worker independence and noise duplication | first 6 batches bit-identical at 0 vs 3 workers; max \|corr\| between noise fields of 32 samples = 0.021 | VERIFIED |
| Teacher sees the same crop | `trainer.py:1394/1397` passes the student's own `degraded` tensor (`.float()`); the encoder-KD hooks fire in that same call | PLAUSIBLE (single tensor, unambiguous) |
| BSD68 vs denoise training | 0 filename overlaps with BSD400; max thumbnail NCC 0.930, a different scene | VERIFIED |
| Rain100L test vs derain training | max NCC 0.862, no duplicates | VERIFIED |
| sots_clean vs OTS | full SOTS has 75 GT scenes pixel-identical to OTS clear; exactly those 75 scenes (76 hazy) are removed (500 → 424 hazy, 492 → 417 GT); sots_clean ∩ OTS = 0 by id and 0 pixel-identical; the two NCC ≥ 0.95 hits are sky-gradient false positives, checked visually | VERIFIED |
| Validation size handling | `crop_to_multiple(16)` is applied to input and ground truth before inference, exactly as AdaIR; output shape is enforced (`evaluate.py:104`) | VERIFIED |

One limitation of the leakage audit: it uses a 48x48 grayscale NCC (rotation-aware) plus exact
array hashes. Crops or rescaled copies of a scene could escape it. The known RESIDE and BSD
overlaps are exact copies, and those were all found.

## Artefacts in this directory

- `example_training_crops.png` holds 9 real S48 samples from sampler batch 0, three per task. Each shows degraded | clean | 4x\|difference\| (for dehaze, an edge overlay) with full provenance: index, file → target, size, crop offset, flip, k and sigma.
- `leakage_top_matches.png` shows the strongest content match for each evaluation/training pair of sets.
- `rain100L_test_in_denoise_train.txt` lists the 75 leaked stems with their BSD400 counterparts.
- `checks/*.py` are the scripts; `checks/out_*.txt` are their outputs.
