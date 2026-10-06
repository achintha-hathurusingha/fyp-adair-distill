# Training pipeline review — S48-ENCKD, end to end (2026-10-06)

Two independent reviews:
- data side: a Claude review agent, `DATA_PIPELINE_REVIEW.md`, scripts + outputs in `checks/`;
- model/trainer side: Codex, `MODEL_TRAINER_REVIEW.md`, probe `scripts/pipeline_review/probe_model_trainer.py`.

The findings marked ✔ were re-verified by hand afterwards. No source file was changed.

## Pipeline at a glance

| step | what happens | sizes |
|---|---|---|
| sources | BSD400+WED (denoise, synthetic Gaussian σ 15/25/50), Rain100L-train 200 pairs, RESIDE-OTS 72,135 hazy / 2,061 clean | none smaller than 128 px; no resizing |
| sampler | per-micro-batch quotas rotate 6/5/5 → 5/6/5 → 5/5/6; an optimizer step (2 × 16) is 11/11/10; **measured 33.3 % per task** (AdaIR's own mix is 32.5 / 16.9 / 50.6) | — |
| crops + aug | identical 128×128 crop and identical flip/rotation for degraded and clean (byte-exact, 60/60 per task) | 16×3×128×128 float32 RGB in [0,1], no normalisation |
| student | intro → 4 encoder stages (128→64→32→16, 24→192 ch) → 8×8×384 bottleneck (12 blocks) → 4 decoder stages → ending + global residual; validation pads to a multiple of 16 and crops back (413×550 → 416×560) | see `MODEL_TRAINER_REVIEW.md` tables |
| teacher | same tensor as the student; KD pairs: bottleneck 384×8×8 ↔ teacher latent 384×16×16 (1×1 + bilinear ×2), enc0 ↔ encoder_level1, enc1 ↔ encoder_level2 (1×1, same resolution) | — |
| loss | GT Charbonnier + response KD (1.0) + bottleneck feature L1 (0.01) + encoder feature L1 (0.5) + Haar wavelet on rain pixels (derain only) | — |
| optimisation | bf16 autocast for student forward, fp32 elsewhere; accum 2 (effective batch 32); AdamW 1e-3, warmup 3k, cosine to 1e-6 over 90k; clip 1.0; EMA 0.999 | — |
| validation | EMA weights, full images, every 3k steps, on BSD68 / Rain100L / sots_clean (= the test sets) | up to 960×544 |

## Findings (most severe first)

1. **HIGH — ✔ VERIFIED — every resume restarts the data stream at batch 0.**
   - **Code:** `src/data/sampler.py:132-137` starts every iteration at batch 0. `trainer.py:1218` builds a fresh
     iterator; `trainer.py:1063-1078` restores no data position.
   - **Runtime proof:** the batch S48 dumped at step 79,948 is bit-identical to the restart-from-0 stream (sampler
     batch 45,896) and matches nothing in the continuous stream.
   - **S48:** resumed at 39k, 45k and 57k, so about 57 % of its micro-batches are repeats and its last 33k steps
     re-trained steps 0–33k. 44 hazy training images were never seen.
   - **Other resumed runs:** S50 (30k); S11-W24-KD seed 0 (45k); S35-KD-FREQTEACHER (12k); M-DEHAZE-KD-FEAT (6k,
     34k); S21, S22, DERAIN-ONLY-KD, B0V3 s2, B0V3-DFMG, B0V3-KD-FEAT, S36-ENERGY-PAFB and several older runs.
   - **Uncontrolled comparison:** **S47 (S48's control) never resumed**, so S48 − S47 (dehaze +0.77, derain −0.11)
     mixes the encoder-KD change with a different data stream.
   - **To check:** whether the sampler code in use at the time of the older runs behaved the same way. Not checked
     for runs before the current sampler.
2. **HIGH (for any claim against the literature) — ✔ VERIFIED — 75 of 100 Rain100L test GTs are pixel-identical to
   BSD400 images in `Train/Denoise`.**
   - This is inherited from the AdaIR protocol. The repo's "0/200 overlap" note only checked the derain training
     set.
   - Two pairs re-checked by hand: rain-001 = 100075.jpg, rain-006 = 183087.jpg, identical at 321×481.
   - No memorisation gain is visible: leaked images score lower for every model, teacher included (S48 37.07 vs
     37.31 dB).
   - It is a protocol leak to state in any paper, and fits the benchmark-audit direction.
3. **HIGH — ✔ VERIFIED — the bottleneck feature-KD adapter is not saved in checkpoints.**
   - **Code:** `trainer.py:1046-1061` saves `enc_adapters` but not `self.adapter`; resume restores its optimizer
     state onto a freshly initialised adapter.
   - **Measured effect on S48:** total loss +1–2 % for about 100 steps after each resume (45k: 0.0674 → 0.0682;
     57k: 0.0631 → 0.0645), then normal; the logged feature loss is unchanged. Small, but resume is not exact.
4. **MEDIUM — VERIFIED — validation sets are the test sets.** `best.pth` and `best_psnr` are selected on
   BSD68 / Rain100L / sots_clean (`trainer.py:1651-1653`). Use `last.pth` for claims (already the convention). The
   dehaze plan's 0.2b split fixes this for dehaze.
5. **MEDIUM — VERIFIED — gradient clipping and the non-finite check exclude the KD adapters**
   (`trainer.py:1525-1557`). The spike re-check also clears adapter gradients and compares a bf16 full loss with an
   fp32 GT-only loss (`trainer.py:987-1015`).
6. **LOW–MEDIUM — train/test field-of-view shift at the deepest stages.**
   - Activations are about 2–7× larger on full images than on 128-px crops: `decoders.0` max 55 vs 7.8;
     `middle_blks` min −88 vs −14.
   - It is the same mechanism as the dehaze crop effect (`reports/haze_crop_brightness/`).
   - For INT8: **calibrate quantisation on full-size images, not training crops.**
7. **LOW.**
   - Validation noise reuses one random field across σ 15/25/50 per image (correlation 0.977).
   - Noise is truncated, not rounded (−0.5 DN bias), the same in train and test.
   - 81 % of dehaze training targets are JPEG.
   - Logged loss terms mix averaging windows: total over 3k steps, terms from the last micro-batch only.

**Observation, not a bug:** the bottleneck feature-KD term is about as large as the GT term. It is roughly 0.014
weighted against a total of about 0.059, and its raw value has been flat at about 1.4–1.5 from 27k to 90k. It may
be largely an irreducible 1/16 ↔ 1/8 resolution mismatch. An ablation (decay or remove it) would tell; untested.

**Checked and correct:**
- crop alignment and augmentation consistency;
- dehaze and derain pairing;
- no padding or resizing in training;
- float32 RGB in [0,1];
- no duplicated noise across workers;
- BSD68 disjoint from denoise training;
- sots_clean excludes the 76 OTS copies;
- teacher frozen, eval mode, strict key loading;
- EMA swap at validation restored in `finally`;
- LR and accumulation step counting.

## Recommended fixes (not applied)

1. **Sampler skip-ahead on resume:** start the batch sampler at `iteration × accum_steps`, and test that a
   resumed stream equals the continuous one.
2. **Save and load `self.adapter`** alongside `enc_adapters`, with a resume-equality test.
3. **Include the adapters** in `grad_norm` / `clip_grad_norm_` and in the non-finite check.
4. **Separate validation from test**, per the dehaze plan's 0.2b.
5. **To make S48 vs S47 a clean comparison:** after fix 1, rerun one side without resumes (S48 from scratch, about
   90k steps), or replay S47 on S48's resume schedule.

## Fixes applied (2026-10-06, Claude; decisions by the user)

| # | Fix | Where | Test |
|---|---|---|---|
| 1 | Resume continues the data stream. `BalancedTaskBatchSampler.set_start_batch(k)` fast-forwards by index arithmetic (one-shot). `Trainer.load_checkpoint` sets k = iteration × accum_steps (exact: skipped steps still advance the iteration) and records `data_offset` in `resumes.jsonl`. Non-balanced loaders log a warning. | `src/data/sampler.py`, `src/train/trainer.py` (`_restore_data_position`), `src/train/train.py`, `src/utils/run_dir.py` | `test_sampler_start_batch_equals_the_continuous_stream` (12 cases), `test_resume_points_the_loader_at_the_first_unseen_micro_batch`; real S48 loader check (batch 6 identical); CLI smoke 4→8 logged "data stream resumes at micro-batch 8" |
| 2 | Bottleneck feature-KD adapter saved (`"adapter"`) and restored. Old checkpoints without it: warning, fresh adapter, only its Adam state cleared (decision: warn and reset). | `trainer.save_checkpoint` / `load_checkpoint` | `test_bottleneck_adapter_is_saved_and_restored`, `test_old_checkpoint_without_adapter_resets_only_the_adapter_optimizer_state`; CLI smoke checkpoint has `adapter` |
| 3 | Adapters clipped SEPARATELY at grad_clip (student clip/gnorm unchanged); a non-finite adapter gradient skips the step; new history key `adapter_max_grad_norm` (decision: separate clip). | training loop, `_adapter_params`, `params_grad_norm` | `test_adapters_are_clipped_separately_from_the_student`, `test_a_non_finite_adapter_gradient_skips_the_step` |
| 4 | fp32 spike re-check saves and restores the gradients of every optimised parameter, and compares the GT loss in bf16 vs fp32 (like for like); the live full-objective norm is still printed. | `trainer._fp32_recheck` | compile + suite (GPU-only path) |
| 5 | Window-averaged loss terms `<term>_avg` next to `<term>_last`, on the same window as `loss`. | `trainer._note`, history row | `test_loss_terms_are_logged_as_window_averages_too`; CLI smoke rows |
| 6 | Optional `eval.val_lists: {task: file}`. Full-set `psnr_<task>` unchanged, plus `psnr_<task>_val`, which drives the mean and so `best.pth`. Matches exact names or scene ids; a list matching nothing is an error; denoise is not supported (decision: dehaze split only, once the labels exist). | `trainer.__init__`, `_validate_multitask`, `read_name_list`, `_in_name_list` | `test_validation_subset_and_rain100l_noleak`, `test_a_validation_list_that_matches_nothing_is_an_error`, `test_name_list_matching` |
| 7 | `psnr_derain_noleak` / `ssim_derain_noleak` over the 25 Rain100L images not in BSD400; overlap list versioned at `src/eval/lists/rain100L_bsd400_overlap.txt` (75 names). Training data unchanged (decision: disclose and split). | `_validate_multitask` | `test_the_rain100l_overlap_list_ships_with_75_names`, noleak assertion above; CLI smoke row |

Unchanged on purpose: validation noise field across σ, noise truncation, JPEG dehaze targets — changing any of them would alter every historical number.

**Suite:** 553 passed, 1 skipped, 2 failed (the two pre-existing: absolute paths in `scripts/adair_audit/archive_students.py`, `test_unknown_norm_type_raises`). `tests/test_adair_audit.py` cannot be collected in this env (missing `zstandard`, pre-existing).

**Not yet done:**
- These fixes are only in this repo (devon `fyp-adair-distill`). The other checkouts (`Nuwan/fyp-s53`, elgin `fyp-s56`, aberdeen `fyp-s50` / `fyp-s52` / `fyp-adair-distill`) still have the old code and need syncing before they run again.
- Nothing is committed.
