# Third-party checkpoint inventory

Pulled 2026-09-06 to `third_party/` on devon. ~5.1 GB; disk went 405 -> 400 GB free.
Every file below was loaded with `torch.load(map_location="cpu", weights_only=False)` and
confirmed to be a real PyTorch archive with a tensor state-dict -- not an HTML error page
saved with a `.pth` extension, which is the usual failure when a download needs auth.
**No forward pass was run, so every quality figure here is the authors' claim, not ours.**

## Usable for the standard 3-task audit (denoise / derain / dehaze)

| method | venue | params | checkpoint | provenance |
|---|---|---:|---|---|
| AdaIR | 2024 | 28,784,824 | `weights_stable/models/adair3d.ckpt` | released, epoch 149 / step 650,700 |
| PromptIR | NeurIPS 2023 | 35,592,263 | `PromptIR/weights/promptir_allinone_3task.ckpt` | GH release v1.0, epoch 118 / step 529,669 |
| AirNet | CVPR 2022 | 9,260,000 | `AirNet/ckpt/All.pth` | plain OrderedDict |
| MoCE-IR | CVPR 2025 | 25,350,000 | `MoCE-IR/.../MoCE_IR_AIO3/last.ckpt` | epoch 104 / step 467,355 |
| MoCE-IR-S | CVPR 2025 | 11,480,000 | `MoCE-IR/.../MoCE_IR_S_AIO3/last.ckpt` | |
| DFPIR | CVPR 2025 | 31,100,000 | `DFPIR/weights/DFPIR-3D_*.pth.tar` | detail-prompt and simple-prompt variants |
| HOGformer | AAAI 2026 | 16,740,000 | `HOGformer/weights/HOGformer_3task.pth` | epoch 147 / step 586,968 |
| TUR | AAAI 2025 | 9,800,000 | `TUR/weights/AirNet_TUR_3task.pth` | AirNet backbone, retrained |

**Seven independently-trained methods, three from CVPR 2025 / AAAI 2026.**

## Held with caveats -- do not fold into a cross-method mean

| method | issue |
|---|---|
| **HAIR** (28.56M) | checkpoint is **epoch 5 / step 52,062** against PromptIR's 118/529,669 and HOGformer's 147/586,968. Either a fine-tune from a pretrained init, or not the checkpoint behind the paper's table. **Must reproduce one published number before entering any audit.** |
| **TUR** | shares AirNet's architecture and its deformable convolution. A paired training-method control, NOT an independent architecture sample. Counting both as two data points for the export audit would be double-counting one failure. |
| **InstructIR** (15.84M) | **7-task only** -- language head output dim is 7. The README lists 3-task/5-task uploads as an open TODO that was never shipped. Different protocol. |
| **DA-CLIP** (48.98M + 334.06M CLIP) | 10-degradation universal model, diffusion IR-SDE sampler. Different protocol; will not be a single-graph ONNX export. Needs `open_clip_torch`, which we do not have. |

## Not available

| method | why |
|---|---|
| **Restormer all-in-one** | **Never released.** All four `pretrained_models/` dirs contain only READMEs; the authors published task-specific weights only. The "Restormer all-in-one" rows cited by AdaIR, AirNet and PromptIR are third-party retrainings that were never published. Worth stating in the paper. |
| **DaAIR** | repo is a placeholder: "will not be further maintained, refer to MoCE-IR". No code, no weights. |
| **Histoformer** | adverse-weather setting (Snow100K, RainDrop, Outdoor-Rain), not our 3-task benchmark. |
| **FIT** (arXiv 2608.06832, Aug 2026) | no code link on the arXiv page; GitHub search returns 0 repos; absent from the corresponding author's GitHub. |
| **QuaHaarIR** | Research Square preprint, not peer-reviewed, no arXiv mirror, 0 GitHub repos. Targets a Q2 mathematics journal. |

## Environment notes

Present in `adair-distill`: torch 2.5.1+cu124, onnx 1.17.0, onnxruntime 1.20.1, einops,
gdown. **Missing:** lightning, timm, open_clip, kornia, natten, thop, mamba_ssm --
deliberately NOT installed, because that env is in use by running training jobs.

PromptIR, MoCE-IR, HAIR and HOGformer ship Lightning checkpoints, but their state-dicts
are plain tensors under a `net.` prefix, so stripping the prefix loads them into a bare
`nn.Module` -- evaluation and ONNX export need no Lightning install. This was established
by inspecting key names, not by running their code.

## Second wave, links confirmed live but not pulled

StarIR (TPAMI 2026), DACG-IR (2026), MaskDCPT (HF), BioIR (NeurIPS 2025), CPLIR, DSwinIR.
