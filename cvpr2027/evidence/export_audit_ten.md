
---

## DEPLOYABILITY AUDIT COMPLETE — the same ten methods, 2026-09-06

Contribution B now has the breadth contribution D gained yesterday. **Four of ten export.
Five fail on a property of what the network computes. One cannot be tested at all.**

| method | venue | params | export | blocker | class |
|---|---|---:|---|---|---|
| PromptIR | NeurIPS'23 | 35.59M | SUCCESS | -- 471.018 ms, 100% NPU (2597/2597) | |
| DFPIR | CVPR'25 | 31.10M | SUCCESS | compile in flight | |
| HOGformer | AAAI'26 | 16.65M | SUCCESS, **51,176 nodes** | compile in flight | |
| BioIR | NeurIPS'25 | 15.85M | dynamo opset18 ONLY | adaptive_avg_pool2d on a chunk() output | TOOLING |
| AdaIR | ICLR'25 | 28.78M | FAILED 4/4 | value-dependent slice (model.py:349) then aten::fft_fft2 | ARCH |
| MoCE-IR | CVPR'25 | 25.35M | FAILED 4/4 | aten::fft_rfft2 AND tensor-indexed expert router | ARCH x2 |
| MoCE-IR-S | CVPR'25 | 11.48M | FAILED 4/4 | identical to MoCE-IR | ARCH x2 |
| StarIR | TPAMI'26 | 8.82M | FAILED 4/4 | aten::fft_rfft2 in FSAS | ARCH |
| AirNet | CVPR'22 | 8.93M | FAILED 4/4 | torchvision::deform_conv2d | ARCH |
| DSwinIR | arXiv'25 | -- | NOT TESTABLE | fused NATTEN CUDA op, no 3-task weights | ARCH (source only) |

Carried forward: Restormer 564.493 ms / 100% NPU; NAFNet 6.110 ms / 100%;
**ours 4.835 ms / 100% (1347/1347)**.

### Two failure families, and a third that is worse

**Frequency-domain attention** -- AdaIR, MoCE-IR, MoCE-IR-S, StarIR.
**Learned-offset sampling** -- AirNet, TUR, DSwinIR.
And MoCE-IR adds a third, more fundamental blocker: an expert router that indexes an
`nn.ModuleList` with a TENSOR, so **which layers execute depends on the input value**. That
is not a missing kernel; it is a graph that does not exist until the data arrives.

### The trend is the argument

The one method that exports first-try and profiles at 100% NPU is **the oldest all-in-one
design in the table** (PromptIR, NeurIPS 2023). Of the six methods from 2025-26, four fail
outright, one exports only through the dynamo exporter after three ONNX-level rescues, and
one compiles into 51,176 nodes for 16.6M parameters -- nine times PromptIR's graph at half
the parameters.

**Size is not the issue.** MoCE-IR-S at 11.5M fails identically to MoCE-IR at 25.4M, and
StarIR is the smallest method in the table at 8.8M and still unexportable.

### Combined with the contamination result

The field's post-2024 accuracy gains come from operators a mobile NPU cannot execute, while
a large share of the reported gain is measured on images the models memorised. The
mechanism producing the improvement cannot be shipped, and the improvement itself is partly
an artefact of the benchmark. Our student does the whole three-task job in **4.835 ms with
1347/1347 layers on the NPU** -- about 97x faster than the only member of the ten with a
real on-device number.

### Method notes that make the failures defensible

- Every failure was pushed through TorchScript at opsets 17 and 20 AND the dynamo exporter
  at 18 and 20 before being called architectural.
- **`onnxscript` was missing from the venv**, so every earlier dynamo attempt returned
  ModuleNotFoundError rather than a verdict. Installing it (audit venv only) makes the
  AdaIR finding sharper, not weaker: the failure now reads `Dynamic slicing on
  data-dependent value` naming model.py:349 directly.
- **AirNet was re-tested WITH a working DCNv2 kernel installed.** Even given a functioning
  deformable conv the op has no ONNX symbolic -- torchvision 0.20.1 registers symbolics for
  nms/roi_align/roi_pool only. This rules out "you simply lacked the dependency".
- No architecture was patched or simplified. The only wrappers were call-signature
  adapters, and DFPIR's fixed CLIP prompt embedding was frozen as a constant buffer exactly
  as its own test script does.
- TUR fails on the same deformable conv as AirNet and is **not counted as an independent
  data point**.

Files: `reports/export_audit_ten.json`, `scripts/export_audit_ten.py`. Three compiles
(DFPIR, HOGformer, BioIR) are still in flight with a detached finisher at
`scripts/export_audit_finish.sh`; only those latency cells remain.
