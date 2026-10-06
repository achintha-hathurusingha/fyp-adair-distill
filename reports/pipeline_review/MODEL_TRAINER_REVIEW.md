# S48-ENCKD model and trainer review

**Scope and method.** Read-only review of the resolved 90,000-step `last.pth` and source. `scripts/pipeline_review/probe_model_trainer.py` used forward hooks with EMA weights, `eval()` and `no_grad()` on the first real mixed-task training micro-batch and a real SOTS image (`0019_0.8_0.16.jpg`). Device: cuda (more than 6 GiB free at start); script falls back to CPU below that threshold. Tensor statistics are fp32 population mean/std/min/max. Shapes omit batch dimension (batch is 1 in traces). The loss probe uses the same 16-sample micro-batch and bf16 student/fp32 teacher as training. Data construction is used solely to obtain a real batch; dataset and sampler quality are outside this review.

## Student forward trace

`src/models/student_v3.py:570-648`: `padder_size=16`; `_pad` appends zero rows/columns to the bottom/right before the DCP and intro. The crop needs no padding. The 413×550 SOTS input becomes **416×560** (3 bottom rows, 10 right columns). The DCP is a functional 7×7 local minimum and creates the fourth intro channel. Decoder skip additions occur between each `ups.i` and `decoders.i`; the decoder input column is the post-add tensor. `ending + padded input` is the global residual, then `[:, :, :h, :w]` crops only the bottom/right to the original size. No output clamp occurs in the model. Spatial scale fractions use original input height and width separately; for SOTS the pyramid divides the padded geometry.

### crop (128×128)

| Forward order | Input C×H×W | Output C×H×W | Output H/input × W/input | Output mean / std / min / max |
|---|---:|---:|---:|---:|
| _pad (functional) | 3×128×128 | 3×128×128 | 128/128 × 128/128 | 0.4120 / 0.2805 / 0.0000 / 1.0000 |
| dark_channel_prior (functional) | 3×128×128 | 1×128×128 | 128/128 × 128/128 | 0.0062 / 0.0275 / 0.0000 / 0.4745 |
| intro | 4×128×128 | 24×128×128 | 128/128 × 128/128 | 0.0016 / 0.3064 / -0.9983 / 1.4789 |
| encoders.0 | 24×128×128 | 24×128×128 | 128/128 × 128/128 | -0.0290 / 0.2303 / -1.0481 / 1.1051 |
| downs.0 | 24×128×128 | 48×64×64 | 64/128 × 64/128 | -0.0037 / 0.5568 / -2.5938 / 2.1818 |
| encoders.1 | 48×64×64 | 48×64×64 | 64/128 × 64/128 | -0.0410 / 0.5204 / -2.9098 / 2.1604 |
| downs.1 | 48×64×64 | 96×32×32 | 32/128 × 32/128 | -0.0300 / 1.2235 / -6.5528 / 5.3254 |
| encoders.2 | 96×32×32 | 96×32×32 | 32/128 × 32/128 | -0.0325 / 1.2714 / -6.2140 / 6.0803 |
| downs.2 | 96×32×32 | 192×16×16 | 16/128 × 16/128 | -0.1452 / 3.6379 / -22.9160 / 19.2615 |
| encoders.3 | 192×16×16 | 192×16×16 | 16/128 × 16/128 | 0.0084 / 2.3718 / -16.1213 / 17.8248 |
| downs.3 | 192×16×16 | 384×8×8 | 8/128 × 8/128 | -0.2671 / 9.6931 / -126.1755 / 36.5357 |
| middle_blks | 384×8×8 | 384×8×8 | 8/128 × 8/128 | 0.0651 / 2.7348 / -14.3160 / 18.6929 |
| mid_strip | 384×8×8 | 384×8×8 | 8/128 × 8/128 | 0.0614 / 2.6847 / -14.2924 / 18.4648 |
| ups.0 | 384×8×8 | 192×16×16 | 16/128 × 16/128 | 0.0087 / 3.0101 / -16.7025 / 21.5061 |
| decoders.0 | 192×16×16 | 192×16×16 | 16/128 × 16/128 | 0.0534 / 0.8661 / -4.9019 / 7.8398 |
| dec_strip | 192×16×16 | 192×16×16 | 16/128 × 16/128 | 0.0182 / 0.8732 / -4.9944 / 7.8342 |
| ups.1 | 192×16×16 | 96×32×32 | 32/128 × 32/128 | 0.0229 / 0.4028 / -2.3668 / 2.0208 |
| decoders.1 | 96×32×32 | 96×32×32 | 32/128 × 32/128 | 0.0862 / 1.4736 / -5.5077 / 6.5300 |
| ups.2 | 96×32×32 | 48×64×64 | 64/128 × 64/128 | -0.0614 / 0.7360 / -2.8186 / 3.7897 |
| decoders.2 | 48×64×64 | 48×64×64 | 64/128 × 64/128 | -0.0955 / 0.9826 / -5.4215 / 6.0538 |
| streak_gates.2 | 48×64×64 | 48×64×64 | 64/128 × 64/128 | -0.0829 / 0.9227 / -4.7560 / 5.6034 |
| ups.3 | 48×64×64 | 24×128×128 | 128/128 × 128/128 | -0.0001 / 0.2599 / -1.2291 / 1.0994 |
| decoders.3 | 24×128×128 | 24×128×128 | 128/128 × 128/128 | 0.0082 / 0.1834 / -1.0489 / 0.9832 |
| streak_gates.3 | 24×128×128 | 24×128×128 | 128/128 × 128/128 | 0.0127 / 0.1695 / -0.9637 / 0.9475 |
| ending | 24×128×128 | 3×128×128 | 128/128 × 128/128 | -0.0004 / 0.0845 / -0.3824 / 0.3919 |
| global residual: ending + padded input | 3×128×128 | 3×128×128 | 128/128 × 128/128 | 0.4116 / 0.2673 / -0.0501 / 1.0606 |
| final crop | 3×128×128 | 3×128×128 | 128/128 × 128/128 | 0.4116 / 0.2673 / -0.0501 / 1.0606 |

### sots (413×550)

| Forward order | Input C×H×W | Output C×H×W | Output H/input × W/input | Output mean / std / min / max |
|---|---:|---:|---:|---:|
| _pad (functional) | 3×413×550 | 3×416×560 | 416/413 × 560/550 | 0.5669 / 0.1985 / 0.0000 / 0.9569 |
| dark_channel_prior (functional) | 3×416×560 | 1×416×560 | 416/413 × 560/550 | 0.4873 / 0.2107 / 0.0000 / 0.9059 |
| intro | 4×416×560 | 24×416×560 | 416/413 × 560/550 | 0.0070 / 0.1589 / -1.3177 / 1.3716 |
| encoders.0 | 24×416×560 | 24×416×560 | 416/413 × 560/550 | 0.0040 / 0.1013 / -1.1319 / 1.0792 |
| downs.0 | 24×416×560 | 48×208×280 | 208/413 × 280/550 | 0.0148 / 0.2882 / -1.7648 / 1.9776 |
| encoders.1 | 48×208×280 | 48×208×280 | 208/413 × 280/550 | 0.0207 / 0.2861 / -1.5165 / 1.9659 |
| downs.1 | 48×208×280 | 96×104×140 | 104/413 × 140/550 | -0.0311 / 0.8646 / -6.1123 / 6.8316 |
| encoders.2 | 96×104×140 | 96×104×140 | 104/413 × 140/550 | 0.0227 / 0.8742 / -6.4151 / 7.8046 |
| downs.2 | 96×104×140 | 192×52×70 | 52/413 × 70/550 | -0.0772 / 2.7990 / -33.2009 / 39.8152 |
| encoders.3 | 192×52×70 | 192×52×70 | 52/413 × 70/550 | 0.0582 / 1.8998 / -27.8889 / 33.9597 |
| downs.3 | 192×52×70 | 384×26×35 | 26/413 × 35/550 | -0.0683 / 7.1215 / -110.9545 / 93.8288 |
| middle_blks | 384×26×35 | 384×26×35 | 26/413 × 35/550 | 0.0747 / 3.5902 / -87.9971 / 63.7445 |
| mid_strip | 384×26×35 | 384×26×35 | 26/413 × 35/550 | 0.0882 / 3.5972 / -87.9108 / 63.9386 |
| ups.0 | 384×26×35 | 192×52×70 | 52/413 × 70/550 | -0.0650 / 4.0186 / -29.4120 / 41.7951 |
| decoders.0 | 192×52×70 | 192×52×70 | 52/413 × 70/550 | 0.0304 / 1.4903 / -27.0589 / 54.9653 |
| dec_strip | 192×52×70 | 192×52×70 | 52/413 × 70/550 | -0.0089 / 1.4933 / -26.9594 / 54.9006 |
| ups.1 | 192×52×70 | 96×104×140 | 104/413 × 140/550 | -0.0004 / 0.5897 / -7.9379 / 6.0347 |
| decoders.1 | 96×104×140 | 96×104×140 | 104/413 × 140/550 | 0.0622 / 0.8337 / -10.0107 / 8.4221 |
| ups.2 | 96×104×140 | 48×208×280 | 208/413 × 280/550 | -0.0020 / 0.5209 / -3.3890 / 3.7409 |
| decoders.2 | 48×208×280 | 48×208×280 | 208/413 × 280/550 | -0.0437 / 0.5439 / -4.2525 / 2.6805 |
| streak_gates.2 | 48×208×280 | 48×208×280 | 208/413 × 280/550 | -0.0489 / 0.5207 / -4.2205 / 2.4550 |
| ups.3 | 48×208×280 | 24×416×560 | 416/413 × 560/550 | -0.0069 / 0.1429 / -1.1122 / 0.8857 |
| decoders.3 | 24×416×560 | 24×416×560 | 416/413 × 560/550 | -0.0007 / 0.0634 / -0.9291 / 0.7060 |
| streak_gates.3 | 24×416×560 | 24×416×560 | 416/413 × 560/550 | 0.0006 / 0.0548 / -0.8834 / 0.6971 |
| ending | 24×416×560 | 3×416×560 | 416/413 × 560/550 | -0.0466 / 0.0297 / -0.1278 / 0.0280 |
| global residual: ending + padded input | 3×416×560 | 3×416×560 | 416/413 × 560/550 | 0.5203 / 0.2221 / -0.0639 / 0.9717 |
| final crop | 3×416×560 | 3×413×550 | 413/413 × 550/550 | 0.5348 / 0.2056 / 0.0631 / 0.9717 |

## AdaIR teacher forward trace (same 128×128 crop)

`src/models/teacher_wrapper.py:138-196` passes the identical degraded crop to frozen, eval AdaIR and captures `net.latent` by hook before `fre1`. AdaIR has **three** factor-2 downsamples and **no internal padding** (`third_party/AdaIR/net/model.py:426-474`); the 128×128 training crop meets its divisibility-by-8 requirement. An odd-size full image cannot be sent to this teacher without external padding, but S48 only uses 128×128 training crops for KD. `output + input` is the teacher global residual.

| Forward order | Input C×H×W | Output C×H×W | Output H/input × W/input | Output mean / std / min / max |
|---|---:|---:|---:|---:|
| net.patch_embed | 3×128×128 | 48×128×128 | 128/128 × 128/128 | 0.0005 / 0.1655 / -0.9271 / 0.7744 |
| net.encoder_level1 | 48×128×128 | 48×128×128 | 128/128 × 128/128 | 0.0002 / 0.1412 / -0.5346 / 0.6032 |
| net.down1_2 | 48×128×128 | 96×64×64 | 64/128 × 64/128 | 0.0238 / 0.3476 / -1.0813 / 1.5493 |
| net.encoder_level2 | 96×64×64 | 96×64×64 | 64/128 × 64/128 | 0.0058 / 0.2169 / -0.9350 / 1.0203 |
| net.down2_3 | 96×64×64 | 192×32×32 | 32/128 × 32/128 | -0.0138 / 0.8154 / -3.0405 / 3.4931 |
| net.encoder_level3 | 192×32×32 | 192×32×32 | 32/128 × 32/128 | -0.0027 / 0.7597 / -3.3478 / 3.4036 |
| net.down3_4 | 192×32×32 | 384×16×16 | 16/128 × 16/128 | 0.1751 / 4.0972 / -16.5419 / 20.0823 |
| net.latent | 384×16×16 | 384×16×16 | 16/128 × 16/128 | 0.0073 / 3.2463 / -22.6913 / 19.3443 |
| net.fre1 | 3×128×128 + 384×16×16 | 384×16×16 | 16/128 × 16/128 | 0.0001 / 0.0300 / -0.2573 / 0.2720 |
| net.up4_3 | 384×16×16 | 192×32×32 | 32/128 × 32/128 | -0.0024 / 0.1288 / -1.1155 / 1.0436 |
| net.reduce_chan_level3 | 384×32×32 | 192×32×32 | 32/128 × 32/128 | -0.0037 / 0.7670 / -5.3888 / 3.1629 |
| net.decoder_level3 | 192×32×32 | 192×32×32 | 32/128 × 32/128 | 0.0161 / 1.2839 / -6.1485 / 5.9065 |
| net.fre2 | 3×128×128 + 192×32×32 | 192×32×32 | 32/128 × 32/128 | 0.0002 / 0.0316 / -0.2430 / 0.3179 |
| net.up3_2 | 192×32×32 | 96×64×64 | 64/128 × 64/128 | 0.0063 / 0.1204 / -0.7226 / 0.7083 |
| net.reduce_chan_level2 | 192×64×64 | 96×64×64 | 64/128 × 64/128 | -0.0041 / 0.1436 / -0.7324 / 0.6708 |
| net.decoder_level2 | 96×64×64 | 96×64×64 | 64/128 × 64/128 | -0.0110 / 0.3684 / -1.8806 / 1.9219 |
| net.fre3 | 3×128×128 + 96×64×64 | 96×64×64 | 64/128 × 64/128 | -0.0001 / 0.0101 / -0.0574 / 0.0693 |
| net.up2_1 | 96×64×64 | 48×128×128 | 128/128 × 128/128 | -0.0017 / 0.0426 / -0.2344 / 0.1702 |
| net.decoder_level1 | 96×128×128 | 96×128×128 | 128/128 × 128/128 | 0.0032 / 0.0702 / -0.3614 / 0.4460 |
| net.refinement | 96×128×128 | 96×128×128 | 128/128 × 128/128 | 0.0007 / 0.0391 / -0.2698 / 0.2656 |
| net.output | 96×128×128 | 3×128×128 | 128/128 × 128/128 | 0.0005 / 0.0855 / -0.3314 / 0.3588 |
| global residual: output + input | 3×128×128 | 3×128×128 | 128/128 × 128/128 | 0.4125 / 0.2679 / -0.0210 / 1.0168 |

## KD tensor pairing and spatial handling

| Student capture | Teacher capture | 128-crop shapes (B=16) | Adapter and observed shape | Distance / weight |
|---|---|---|---|---|
| `middle_blks` **before** `mid_strip` | `net.latent` output (`latent_pre`, before `fre1`) | 384×8×8 → 384×16×16 | 1×1 384→384, bilinear `scale_factor=2`, `align_corners=False`; observed 384×16×16 | mean elementwise L1 / 0.01 |
| `encoders.0` output (skip 0) | `encoder_level1` output | 24×128×128 → 48×128×128 | 1×1 24→48, scale 1; observed 48×128×128 | mean elementwise L1 / 0.5 shared across pairs |
| `encoders.1` output (skip 1) | `encoder_level2` output | 48×64×64 → 96×64×64 | 1×1 48→96, scale 1; observed 96×64×64 | mean elementwise L1 / 0.5 shared across pairs |

`FeatureAdapter.match_target` (`src/models/feature_adapter.py:53-85`) first projects channels, then upsamples if scale ≠ 1. It permits only a 1–2 pixel trailing-edge mismatch: replicate-pad if short or crop if long; a larger mismatch raises. **Observed differences for all three pairs: ΔH=0, ΔW=0**, so no correction fired. S48 builds the two encoder scales from a 64×64 probe (`src/train/trainer.py:188-209`). The teacher sees `degraded.float()` from the same batch as the student (`trainer.py:1229-1234,1388-1395`); for 128×128 the student `_pad` is identity, so inputs match exactly. Teacher targets are detached by `no_grad`, frozen parameters, and eval mode.

For the 413×550 image, a hypothetical teacher pad to its factor-8 geometry would be 416×552 while the student pads to 416×560. Its latent would be 52×69; the student's 26×35 bottleneck upsamples to 52×70, so `match_target` would crop one trailing column. The full-resolution encoder pair would differ by eight columns and raise. S48 never runs KD on these validation images, so this is a geometry check, not an observed training mismatch.

## Active S48 loss, measured on one real training micro-batch

Batch composition: 6 denoise, 5 derain, 5 dehaze, all 16×3×128×128. The batch came from the training loader with the same crop, task mix, seed and batch size but a shortened sample budget and zero workers for this one-batch probe; it is not a replay of the actual 90k batch. Values are **raw before accumulation division by 2**. The feature adapter is newly initialized because `last.pth` does not contain it; its measured value is therefore a resume-path probe, **not the trained 90k adapter value**. The encoder adapters are restored from the checkpoint.

| Term | Samples / reduction | Weight | Raw measured | Weighted measured |
|---|---|---:|---:|---:|
| GT Charbonnier, ε=0.001 | all; mean over B,C,H,W | 1 | 0.015211 | 0.015211 |
| Response KD Charbonnier, ε=0.001 | all; mean over B,C,H,W | 1 | 0.007755 | 0.007755 |
| Bottleneck feature L1 | all; mean over B,C,H,W | 0.01 | 2.589285 | 0.025893 |
| Encoder feature L1 | all; mean of two per-pair element means | 0.5 | 0.026811 | 0.013406 |
| Haar L1V/L2V/L3V Charbonnier | derain only; pooled rain-mask coefficient mean | 1 | 0.017676 | 0.017676 |
| **Total** | one micro-step | — | — | **0.079940** |

Encoder per-pair raw L1: enc0 **0.011411**, enc1 **0.042212**. The wavelet mask is `max_c |degraded-clean| > 0.0313725`, dilated 3×3 then max pooled by 2, 4, 8; each selected band uses `sqrt(coefficient²+0.001²)`, sums over selected coefficients/channels and divides by their total count (`src/losses/wavelet.py:69-96`). No task reweighting or KD task filter is configured, so GT and all KD terms cover the full batch. The response and feature targets are not clamped; model output is also unclamped during loss. Configured but **inactive (zero weight/absent)**: teacher spectrum, clean spectrum, mean/DC, low-frequency blur, auxiliary task CE, DFC, progressive supervision, FOLD path loss, and task-specific teacher routing. (`trainer.py:533-665,1235-1493`).

**Log comparison.** At 90k `train.log` gives 3,000-step averaged total `0.05853` and last-batch raw `feat 1.41687`, `encfeat 0.02474`, `wav 0.00943` (`trainer.py:1583-1603,1622-1631`). This probe uses a different, first sampled batch, so GT/response/wavelet differences are expected. Its encoder raw `0.02681` is near the log value. The randomly restarted bottleneck adapter gives `2.60625` versus logged `1.41687`, raising its weighted contribution by about `0.01189` on these non-matched batches; the true per-batch reset effect cannot be isolated from batch variation. The log omits raw response KD and records feature/wavelet values only for the final micro-batch of each interval.

## Optimization and validation mechanics

- Student forward and GT criterion run under CUDA bf16 autocast; `pred.float()` enters the pixel criterion. Wavelet, teacher, adapter feature distances, and any FFT terms run with autocast disabled in fp32 (`trainer.py:1232-1234,1335-1344,1388-1395,1471-1493`). Parameters remain fp32; GradScaler is disabled (`:1183`). Evaluation has `no_grad` and no autocast, so full fp32 inference (`:1080-1177`, `src/eval/evaluate.py:63-114`).
- `accum_steps=2`, micro-batch 16, effective batch 32. Each micro loss is divided by 2 before backward; `it`, LR, EMA and checkpoints advance once per two micro-batches. LR is set before each micro; warmup is `0.001×(it+1)/3000` for `it<3000`, then cosine to `1e-6` by 90k (`trainer.py:930-937,1201-1227,1495-1563`).
- AdamW uses β=(0.9,0.9), ε=1e-8, LR=0.001, WD=1e-4 for every model parameter including biases/norm affine/residual scales, plus separate bottleneck and encoder adapter groups at the same WD. No S48 residual WD override (`trainer.py:680-717,757-762`). Grad norm and clip at 1.0 include **student only** (`:1525-1557`). EMA with decay 0.999 covers floating entries of **student** `state_dict` (parameters and floating buffers), updated only after successful optimizer steps; adapters and non-floating buffers are excluded (`:47-80,790,1557-1559`).
- Validation swaps EMA floating entries into the model, sets eval, runs per-image full-resolution inference, restores original entries in `finally`, then returns to train mode (`trainer.py:1140-1177`). Student pads/crops itself. Metrics clip both prediction and GT to [0,1] after inference; mean task PSNR chooses `best.pth` (`src/eval/metrics.py:141-159`, `trainer.py:1172-1174,1651-1656`). The actual `best.pth` is a full training checkpoint from iteration **87,000** with mean PSNR **32.79718**; `last.pth` is from **90,000**, mean PSNR **32.79262**. `best.pth` is not an EMA-only file.

## Findings, ranked by severity

1. **HIGH — VERIFIED — bottleneck adapter weights are lost on every resume.** `src/train/trainer.py:1046-1061` saves model, optimizer, EMA and conditional `enc_adapters`, but no `self.adapter.state_dict()`; `:1063-1078` reloads no bottleneck adapter. Runtime checkpoint keys confirm `adapter_saved=false`, `enc_adapters_saved=true`. Since `:704-711` still restores AdamW state for newly initialized adapter parameters, resumed KD uses random weights with old moments. S48 resumed at 39k, 45k and 57k in `train.log`; this changes the training objective and prevents an exact continuation. The measured fresh-adapter L1 on the probe batch was 2.60625; log at 90k records trained-adapter 1.41687 on another batch.
2. **HIGH — VERIFIED — best-checkpoint selection uses the named test sets.** `configs/train/s48_enckd.yaml:142-152` and the resolved run config set `eval.val_tasks` to `test/denoise/bsd68`, `test/derain/rain100L`, `test/dehaze/sots_clean`; `src/train/trainer.py:1145-1174,1651-1653` evaluates them every 3k steps and executes `if metrics["psnr"] > self.state.best_psnr: ... save_checkpoint(... "best.pth")`. This is test-set-guided model selection: `best.pth` performance on those same sets is optimistically selected, so they are not independent final tests. This finding concerns checkpoint selection, not dataset leakage.
3. **MEDIUM — VERIFIED — clipping and finite-gradient checks exclude training-only adapters.** `src/train/trainer.py:115-121,1525-1559` calls `grad_norm(self.model)` and `clip_grad_norm_(self.model.parameters(), self.grad_clip)` while `:704-717` puts both adapters in AdamW. Adapter gradients can exceed clip 1.0 independently, and an Inf/NaN confined to them can pass the model-only finite guard into `optimizer.step()`. The possibility of an actual S48 adapter non-finite event is **PLAUSIBLE**, not observed from the available log.
4. **MEDIUM — VERIFIED — spike precision recheck changes adapter gradients and compares different objectives.** `src/train/trainer.py:987-1015` saves only `self.model.named_parameters()` gradients, calls `self.optimizer.zero_grad(set_to_none=True)`, recomputes `self.gt_criterion(self.model(d), c)` only, then restores only student gradients. On a spike (`:1530-1531,1040-1041`), both adapter gradients are cleared before the normal optimizer step, while their optimizer state remains. The log records rechecks at steps 31,480 and 79,948. Its reported bf16/fp32 norm ratio therefore compares full-loss training gradients to GT-only gradients and cannot isolate precision effects.
5. **MEDIUM — VERIFIED — resume does not restore the loader position.** The checkpoint contains iteration and RNG but no loader/sampler cursor (`src/train/trainer.py:1043-1078`); `src/train/train.py:1411-1461,1498-1505` reconstructs a fresh loader before loading the checkpoint. A resume restarts its batch stream while retaining later optimizer/EMA state, so the documented “exact resume” claim is false even apart from the adapter. This is limited to training-state restoration; the separate data review owns sampler behavior.
6. **LOW — VERIFIED — log terms mix aggregation windows.** `src/train/trainer.py:1502-1503,1583-1603` averages `loss` over all micro-batches since validation but reports raw `feat_last`, `encfeat_last`, `wav_last` from only the final micro-batch. Directly summing displayed terms cannot reconstruct displayed loss, and the response-KD raw value is not logged. This makes loss-dominance diagnosis from `train.log` unreliable without a per-batch probe.

**Other checked behavior.** Teacher checkpoint loading rejects missing/unexpected keys, holds all parameters frozen and reasserts eval (`src/models/teacher_wrapper.py:89-106,129-150`). The student has no active S48 task-conditioning, PAFB, frequency, or progressive modules; active gates in the table are `mid_strip`, `dec_strip`, `streak_gates.2/.3`. `best.pth` and `last.pth` contain model, AdamW optimizer, student EMA, RNG states, config, history and encoder adapters. Validation swap/restore is guarded by `finally`; the source shows no EMA state corruption path in normal evaluation.
