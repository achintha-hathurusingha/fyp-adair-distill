# On-device results: S11, S48, S52-PLDB, S52-CTRL (2026-10-05)

Protocol (scripts/npu_bench.py, runs/npu_bench/<label>-fp16s25/): Qualcomm AI Hub, **Samsung Galaxy S25 NPU, FP16**,
`qnn_dlc --compute_unit npu --qairt_version 2.50` (the "v79" protocol of all earlier phone numbers), 1x3x256x256, EMA weights,
the SAME 300 crops for every model (runs/npu_bench_s11/crops.npz). Every ONNX was checked against PyTorch with onnxruntime before
submission (max |diff| <= 7e-7, runs/npu_bench/<label>/parity.json). S52 arms: matched 9k checkpoints.

Why not INT8 / S24: AI Hub no longer accepts `--target_runtime qnn_context_binary` (the runtime of S11's 4.835 ms, reports/npu_bench_s11.json);
INT8 via `qnn_dlc` fails inside AI Hub's own quantized graph ("Node (_q)'s input 0 is marked single but has an empty string", job jprxvjw9p).

## Latency (3 profile jobs per model)
| model | graph nodes | runs (ms) | mean |
|---|---:|---|---:|
| S11-W24-KD seed 0 | 2439 | 13.574 / 13.945 / 13.861 | 13.79 |
| S48-ENCKD 90k | 2439 | 13.768 / 13.616 / 13.663 | 13.68 |
| S52-CTRL 9k | 2439 | 13.571 / 13.557 / 13.651 | 13.59 |
| S52-PLDB 9k | 2467 | 13.164 / 13.553 / 13.258 | 13.33 |
- Cross-check: S11 reproduces the earlier v79 measurement (13.731 ms) within 0.5 %.
- The three identical graphs span 13.56-13.95 ms: that is the run-to-run noise (~0.4 ms).
- PLDB adds **no measurable latency** (+50.9k params, +0.30 GMAC at D2/D1). Its lower mean (-0.3 ms) is inside the noise: not a speed-up claim.

## On-device accuracy: NOT usable for ranking
FP16 device output vs onnxruntime FP32 on the identical crops (S11): denoise rel-L2 median 1.7 % (max 2.9 %); derain median 3.9 %,
**max 27.9 %** (worst crop: 39 % of pixels off by > 0.1). PSNR loss vs FP32 on the same crops: derain -4.1 to -5.6 dB for all four models,
whereas S11 in INT8 on the S24 lost only -0.74 dB (reports/npu_bench_s11.json). -> an FP16 numerical problem in the device path for this
graph family (overflow / precision in some layer), not a property of any model. Needs a per-layer debug before any on-device quality claim.
