# AdaIR → Hexagon v79 investigation: reproduction guide

Branch `codex/adair-v79-investigation`. Nothing here trains a model or modifies
production training code. All commands run from the repository root.

Python environment: `/home/minura/miniforge3/envs/adair-distill/bin/python`.
Three extra packages are installed into a throwaway `--target` directory so the
shared environment is untouched:

```bash
python -m pip install --no-deps --target runs/adair_v79/deps -r scripts/adair_audit/requirements.txt
```

Prefix commands that need them with `PYTHONPATH=runs/adair_v79/deps`.

## 1. Export the two teachers (three routes each)

```bash
python -m scripts.adair_audit.export --arm released_original --route legacy   # expect: fails, model.py:349
python -m scripts.adair_audit.export --arm released_original --route dynamo   # expect: fails, torch.export
python -m scripts.adair_audit.export --arm released_original --route jit      # expect: succeeds
python -m scripts.adair_audit.export --arm finetuned_soft   --route legacy    # expect: fails, aten::fft_fft2
python -m scripts.adair_audit.export --arm finetuned_soft   --route jit       # expect: succeeds
```

Results land in `runs/adair_v79/export/<arm>_<route>/result.json`.
An export failure is an exporter result, not a statement about the NPU.

## 2. Four-way evaluation and full layer traces

```bash
python -m scripts.adair_audit.evaluate --trace
```

Runs all four arms (released/fine-tuned × original/soft mask) over the full test
sets: 68 BSD68 images at σ ∈ {15, 25, 50}, 100 Rain100L, 424 SOTS-clean, each at a
deterministic 256-pixel centre crop. Writes `evaluation_<arm>.json`, a shared
`evaluation_manifest.json` with input/target hashes, and complete module traces for
two images per task in `runs/adair_v79/traces/<arm>/<task>_<name>/`.

**Traces are large — roughly 145 GB for all 24.** Check free space first. Each
trace is resumable: a directory with `verified.json` is reused, not recomputed.
Add `--limit N` for a quick pass, or `--arms released_original` for one arm.

Deduplicate identical tensors across completed traces with hard links:

```bash
python -m scripts.adair_audit.compact
```

Per-layer statistics for every captured layer, degradation and condition are written to
`reports/adair_v79/evidence/layers/<arm>__<task>.csv` by the report step (index, name, kind, shape,
rms, mean, std, min, max, zero_fraction, finite). Start there when you want to find a layer, then
pull the tensor itself.

Inspect any captured layer, or export one to a plain `.npy`:

```bash
python -m scripts.adair_audit.archive runs/adair_v79/traces/released_original/denoise25_101085
python -m scripts.adair_audit.archive runs/adair_v79/traces/released_original/denoise25_101085 \
    --layer fre1.fft_low --output /tmp/low.npy
```

## 3. Gradient, resolution and spectral diagnostics

```bash
python -m scripts.adair_audit.diagnostics
```

Writes `runs/adair_v79/diagnostics.json`: mask coverage at 128/256/512 input,
gradient connectivity on an isolated trainable block copy, integer-truncation
boundaries around widths 128 and 256, and complementary-reconstruction checks on
constant, impulse and sinusoidal signals.

## 4. Operator and block probes on the device

```bash
python -m scripts.adair_audit.probes --submit          # export each probe, submit those that exported
python -m scripts.adair_audit.hub submit --name original_torchscript \
    --path runs/adair_v79/export/released_original_jit/model.pt --shape 1 3 256 256
python -m scripts.adair_audit.hub submit --name corrected_torchscript \
    --path runs/adair_v79/export/finetuned_soft_jit/model.pt --shape 1 3 256 256
python -m scripts.adair_audit.hub collect              # idempotent; re-run until nothing is pending
```

`collect` is resumable and safe to repeat: it advances each job through compile →
profile → on-device inference parity, and merges results into
`runs/adair_v79/hub_jobs.json` under a file lock. Jobs target
**Samsung Galaxy S25 / hexagon:v79, QAIRT 2.50, `--compute_unit npu`**; the
device attribute is asserted before submission.

Placement is only recorded as verified when the profile lists operations and every
one is NPU/HTP. An empty profile or an unknown compute unit stays unverified.

## 4b. Altered-graph diagnostic (what the Fourier barrier was hiding)

```bash
python -m scripts.adair_audit.substitute --route legacy --submit   # export + submit to v79
python -m scripts.adair_audit.substitute --evaluate                # paired quality cost, full test sets
python -m scripts.adair_audit.hub collect
```

Replaces each `FreModule.fft` with a fixed average-pool low/high split, keeping the learned
`conv1`. **This is an altered graph and an approximation** -- it cannot establish anything about
deploying the original or corrected teacher. It answers one question: with the mask and transforms
gone, does the rest of AdaIR compile and run on v79, and what does the substitution cost?

Writes `runs/adair_v79/export/altered_static_split_*/result.json` and
`runs/adair_v79/substitution_quality.json`.

## 5. Figures, tables and the PDF

```bash
python -m scripts.adair_audit.report
cd reports/adair_v79 && latexmk -pdf report.tex
```

`report.py` reads only the JSON produced above and writes `figures/`,
the `*_table.tex` / `*_notes.tex` fragments that `report.tex` includes, and
`evidence/` copies of every manifest it cites. It invents no numbers; if an input
is missing it fails rather than filling a gap.

## 6. Tests

```bash
python -m pytest tests/test_adair_audit.py -q
```

Covers capture neutrality (traced output equals ordinary output, hooks removed
afterwards), gradient semantics (disconnected vs. small), and the evidence gates
that stop an empty or non-NPU profile from being reported as verified.

## Where the evidence lives

| Path | Contents |
|---|---|
| `runs/adair_v79/export/*/result.json` | per-route export outcome and exact exception |
| `runs/adair_v79/evaluation_*.json` | per-image PSNR/SSIM, ablation, per-arm summary |
| `runs/adair_v79/diagnostics.json` | gradients, resolution sweep, boundaries, signals |
| `runs/adair_v79/probes/results.json` | local ONNX export outcome for each probe |
| `runs/adair_v79/hub_jobs.json` | job ids, URLs, status, placement, device parity |
| `runs/adair_v79/hub/<name>/` | downloaded compiler and profile logs |
| `runs/adair_v79/traces/<arm>/<image>/` | `index.json`, `frequency.json`, `not_executed.json`, tensors |
| `reports/adair_v79/evidence/` | copies of the above that the PDF cites directly |

Raw compiler logs are the authority for any operator claim; the tables summarise
them but do not replace them.
