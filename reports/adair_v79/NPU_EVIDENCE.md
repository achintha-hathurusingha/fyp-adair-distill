# NPU evidence pack — AdaIR on Hexagon v79

Device **Samsung Galaxy S25 / hexagon:v79**, QAIRT **2.50**, `--target_runtime qnn_dlc --compute_unit npu`.
Input fixed at 1x3x256x256. Every job id below is live on Qualcomm AI Hub.

## 1. Exact failing operations

| Artefact | Stage that failed | Verbatim error | Job |
|---|---|---|---|
| `released_original_legacy` | PyTorch -> ONNX (opset 17) | Rank must be 0 or 1, not 2 [Caused by the value '8123 defined in (%8123 : Int(1, 1, strides=[1, 1], requires_grad=0, device=cpu) = onnx::Sub(%8122, %8113), scope: net.model.AdaIR::/net.model.FreModule | local |
| `released_original_dynamo` | torch.export graph capture | Failed to export the model with torch.export. This is step 1/2 of exporting the model to ONNX. Next steps: - Modify the model code for `torch.export.export` to succeed. Refer to https://pytorch.org/do | local |
| `finetuned_soft_legacy` | PyTorch -> ONNX (opset 17) | Exporting the operator 'aten::fft_fft2' to ONNX opset version 17 is not supported. Please feel free to request support or submit a pull request on PyTorch GitHub: https://github.com/pytorch/pytorch/is | local |
| `finetuned_soft_dynamo` | torch.export graph capture | Failed to export the model with torch.export. This is step 1/2 of exporting the model to ONNX. Next steps: - Modify the model code for `torch.export.export` to succeed. Refer to https://pytorch.org/do | local |
| `original_torchscript` | QAIRT 2.50 compile | Rank must be 0 or 1, not 2 [Caused by the value '8099 defined in (%8099 : Int(1, 1, strides=[1, 1], device=cpu) = onnx::Sub(%8098, %h_), scope: net.model.AdaIR::/net.model.FreModule::fre1 # /home/minu | [j5wl1lzjp](https://workbench.aihub.qualcomm.com/jobs/j5wl1lzjp/) |
| `corrected_torchscript` | QAIRT 2.50 compile | Exporting the operator 'aten::fft_fft2' to ONNX opset version 20 is not supported | [jprlnx27p](https://workbench.aihub.qualcomm.com/jobs/jprlnx27p/) |
| `onnx_dft` | QAIRT 2.50 compile | [2026-09-22T08:12:09.058+00:00] [INFO] 2026-09-22 08:12:09,057 - 273 - ERROR - Node node: 'No translation registered for op type onnx_dft.' | [j5wl1lj6p](https://workbench.aihub.qualcomm.com/jobs/j5wl1lj6p/) |
| `onnx_idft` | QAIRT 2.50 compile | [2026-09-22T08:13:10.131+00:00] [INFO] 2026-09-22 08:13:10,130 - 273 - ERROR - Node node: 'No translation registered for op type onnx_dft.' | [jg9zxz6lp](https://workbench.aihub.qualcomm.com/jobs/jg9zxz6lp/) |

**Root causes — exactly two.**

1. `FreModule.fft`, `third_party/AdaIR/net/model.py:349`:
   ```python
   mask[i, :, h//2-h_:h//2+h_, w//2-w_:w//2+w_] = 1
   ```
   `h_`/`w_` are rank-2 tensors; ONNX slice indices must be rank 0 or 1.
   Minimal reproduction: the `original_mask` probe is this line alone on a 1x2x1x1 input and fails identically.
   Its replacement `soft_mask` exports and profiles at NPU:13, 0.060 ms.

2. `torch.fft.fft2` / `ifft2`. QAIRT 2.50 has no DFT translation. Verified independently of PyTorch with
   hand-built ONNX DFT/IDFT graphs that pass `onnx.checker` and match PyTorch in ONNX Runtime.

**Nothing else blocks.** With those two removed the whole graph compiles and runs with all
2,034 operations on NPU (job `jgzl4qrx5`).

## 2. Per-block latency on v79

Whole altered graph: **184.4 s**, 2,034 ops, all NPU, 229 MiB peak.
Hub reports `execution_time`=0 per op but populates `execution_cycles`; shares below are exact cycle
shares, milliseconds are that share of the measured total.

### By stage

| Stage | Ops | Cycle share | Time |
|---|---:|---:|---:|
| `refinement` | 76 | 43.95% | 81.05 s |
| `encoder_level1` | 76 | 42.48% | 78.34 s |
| `decoder_level1` | 76 | 12.79% | 23.58 s |
| `decoder_level2` | 114 | 0.02% | 0.04 s |
| `encoder_level2` | 114 | 0.02% | 0.04 s |
| `node_Gelu_964` | 1 | 0.02% | 0.04 s |
| *everything else* | — | 0.72% | 1.33 s |

### The twelve operations that are the cost

| Operation | Cycle share | Time |
|---|---:|---:|
| `/encoder_level1/encoder_level1.1/attn/MatMul` | 14.11% | 26.02 s |
| `/encoder_level1/encoder_level1.3/attn/MatMul` | 14.07% | 25.94 s |
| `/encoder_level1/encoder_level1.2/attn/MatMul` | 13.97% | 25.77 s |
| `/refinement/refinement.1/attn/MatMul` | 12.22% | 22.54 s |
| `/refinement/refinement.3/attn/MatMul` | 12.15% | 22.41 s |
| `/refinement/refinement.0/attn/MatMul` | 11.63% | 21.44 s |
| `/refinement/refinement.2/attn/MatMul` | 7.92% | 14.61 s |
| `/decoder_level1/decoder_level1.3/attn/MatMul` | 4.36% | 8.04 s |
| `/decoder_level1/decoder_level1.1/attn/MatMul` | 4.06% | 7.48 s |
| `/decoder_level1/decoder_level1.0/attn/MatMul` | 3.36% | 6.20 s |
| `/decoder_level1/decoder_level1.2/attn/MatMul` | 0.98% | 1.81 s |
| `/encoder_level1/encoder_level1.0/attn/MatMul` | 0.31% | 0.57 s |

**99.17% of all cycles is the attention MatMul of 12 full-resolution transformer blocks.**
All 337 Conv operations together take 121 ms.

### Standalone block probes (FP16, verified all-NPU)

| Block | Shape | Ops on NPU | Latency | Peak mem | Device rel. L2 |
|---|---|---:|---:|---:|---:|
| `transformer48` | 1x48x256x256 | 44 | 4611.236 ms | 195 MiB | 3.23e-04 |
| `transformer384` | 1x384x32x32 | 41 | 0.871 ms | 150 MiB | 4.08e-04 |
| `cross_attention` | 1x384x32x32 | 27 | 0.567 ms | 150 MiB | 9.97e-04 |
| `frequency_modulation` | 1x384x32x32 | 25 | 0.317 ms | 149 MiB | 3.48e-03 |
| `downsample` | 1x48x256x256 | 6 | 1.561 ms | 279 MiB | 2.80e-04 |
| `upsample` | 1x384x32x32 | 6 | 0.565 ms | 148 MiB | 2.94e-04 |
| `bilinear_resize` | 1x3x256x256 | 5 | 0.125 ms | 143 MiB | 2.41e-04 |
| `shift` | 1x384x32x32 | 8 | 0.196 ms | 147 MiB | 1.84e-04 |
| `soft_mask` | 1x2x1x1 | 13 | 0.060 ms | 142 MiB | 6.39e-04 |
| `altered_static_split` | — | 2034 | 184428.850 ms | 229 MiB | nan |
| `layer_norm` | 1x384x32x32 | 7 | 0.217 ms | 147 MiB | 4.23e-04 |
| `complex_magnitude` | 1x384x32x32x2 | 10 | 0.513 ms | 157 MiB | 2.92e-04 |

**Optimisation target:** attention at input resolution. `transformer48` (256x256x48) and
`transformer384` (32x32x384) have identical HWC^2 = 150,994,944 yet differ 5294x (4611 ms vs 0.871 ms).
The reduction length (65,536 vs 1,024), not arithmetic volume, is what costs.

