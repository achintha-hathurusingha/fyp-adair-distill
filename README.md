# fyp-adair-distill

Edge-deployable all-in-one image restoration via **cross-architecture knowledge
distillation**. Undergraduate final-year research project.

- **Teacher:** [AdaIR](https://github.com/c-yn/AdaIR) (ICLR 2025) — Restormer-style
  transformer, ~29M params, frozen throughout.
- **Student:** NAFNet-family CNN — chosen for clean mobile-NPU export; several widths and
  block variants have been tested.
- **Goal:** distill AdaIR → NAFNet, quantize to INT8, deploy to Qualcomm QNN /
  TFLite / Jetson TensorRT, benchmark on-device latency.
- **Protocol:** AirNet/PromptIR **3-degradation** setting — denoise, derain,
  dehaze. Fixed input/output resolution. No super-resolution.

## Status

**Active (Phase 2: distillation experiments).** Most recent work is on the
`achintha/wavsub-enckd-fieldlayer` branch (218 commits ahead of `main`, last
updated Oct 2026).

Done:

- **Deployment path de-risked:** ONNX export gate passes; 12/12 candidate
  architectures profiled on-device (Qualcomm AI Hub), confirming large-kernel
  depthwise convolutions run on the NPU with zero CPU fallback.
- **Evaluation validated:** metrics match AdaIR's released implementation
  (golden oracle), and the teacher reproduces AdaIR's published table to within
  0.01 dB (gate G3).
- **Baseline and tooling:** seeded, resumable trainer; a cached-teacher pipeline;
  a run dashboard; leakage checks that caught and fixed a train/test leak in the
  multi-task runs.
- **Distillation recipes explored:** output-level, frequency-domain and
  feature-level (wavelet) distillation, plus degradation-aware multi-task variants.
  Negative results are kept and documented in `reports/`.

In progress:

- Student architecture search (field+layer and FOLD-Net variants), snow as an
  optional fourth task, and an on-device NPU benchmark with ONNX parity checks
  for any checkpoint.
Still to do: INT8 quantization of the final student and on-device latency benchmarks.

## Engineering rules

Config-driven (no hardcoded paths/magic numbers) · deterministic (`--seed`
everywhere) · one eval harness (`src/eval/evaluate.py`) · documented metric
conventions · checkpoint-resumable · every run writes a run directory · typed +
docstringed · tested numbers · **no silent fallbacks** (missing checkpoint /
shape mismatch / absent config key → raise).

## Setup

```bash
conda create -y -n adair python=3.11 && conda activate adair
# optional CUDA torch first (see requirements.txt), then:
pip install -r requirements.txt
cp configs/paths.yaml configs/paths.local.yaml   # edit local roots
```

## Layout

See the directory tree; each `src/` subpackage owns one concern (data, models,
losses, train, eval, export, cache, utils). Configs live under `configs/`,
deliverables under `reports/`, tests under `tests/`.
