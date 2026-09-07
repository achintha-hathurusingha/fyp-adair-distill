# Block budget — what a candidate frequency block is allowed to cost

Gate: `scripts/block_export_gate.py`. Baseline arch: the `arch` block of
`configs/train/s11_w24_kd.yaml`, built through `src/models/student_v3.py::build_student_v3`.
Measured 2026-09-07 on devon, CPU only (`CUDA_VISIBLE_DEVICES=''`), torch 2.5.1+cu124,
onnx 1.17.0, opset 17, fixed input `(1,3,256,256)`.

---

## 1. Where we actually stand (confirmed, not assumed)

Every number below was read out of `reports/export_audit_ten.json` rather than taken
on trust. The student row lives under `_carried_forward -> "ours (S11-W24-KD)"`; the
rivals under `_table`.

| | value | source |
|---|---:|---|
| student params | **16,632,387** (16.63 M) | `_carried_forward["ours (S11-W24-KD)"].params` — and reproduced by the gate, which builds the arch and counts |
| student latency | **4.835 ms** | same row, `latency_ms`; `note: "INT8, same device and same 256x256 protocol"` |
| layers on NPU | **1347 / 1347** (100.0 %) | same row, `compute_units {"NPU": 1347}`, `npu_pct 100.0` |
| throughput | **206.8 FPS** | 1000 / 4.835 = 206.825 — derived, not measured |
| student MACs | **9.3275 G** @ 256×256 | measured fresh by the gate via `src/models/complexity.py` |
| student ONNX graph | 2645 nodes, **28 op types** | fresh export; matches the cached histogram at `/tmp/base_w24_hist.json` exactly |
| device | Samsung Galaxy S24 (Family), INT8 weights **and** activations, `--target_runtime qnn_context_binary` | `_meta.protocol` |

All six checkable claims hold. The 16.63 M / 4.835 ms / 1347-of-1347 / 206.8 FPS
figures are safe to quote.

### One correction to the framing

The claim as usually stated — *"97× faster than the only audited rival with a real
device number"* — is wrong on the word **only**. Two of the ten audited methods came
back with a genuine on-device profile:

| rival | latency | layers on NPU | params | venue |
|---|---:|---:|---:|---|
| PromptIR | 471.018 ms | 2597 / 2597 | 35,592,263 | NeurIPS 2023 |
| BioIR | 3701.034 ms | 4949 / 4949 | 15,847,328 | NeurIPS 2025 |

The error is in our favour (we are **765.5×** faster than BioIR), but it is still an
error, and it is the kind a reviewer checks. Say **"the fastest audited rival with a
real device number"**. PromptIR is the binding constraint either way, so every headroom
figure below is computed against 471.018 ms.

Our current ratio: 471.018 / 4.835 = **97.4184×**.

---

## 2. Latency headroom before the speed claim degrades

Max latency we may reach and still assert each tier, with the headroom as a percentage
of the 4.835 ms we have:

| claim | max latency | absolute headroom | relative headroom |
|---|---:|---:|---:|
| **≥ 97×** | 4.8559 ms | **+0.0209 ms** | **+0.43 %** |
| ≥ 95× | 4.9581 ms | +0.1231 ms | +2.55 % |
| ≥ 90× | 5.2335 ms | +0.3985 ms | +8.24 % |
| ≥ 75× | 6.2802 ms | +1.4452 ms | +29.89 % |
| ≥ 50× | 9.4204 ms | +4.5854 ms | +94.84 % |
| ≥ 60 FPS | 16.667 ms | +11.832 ms | +244.7 % |
| ≥ 30 FPS | 33.333 ms | +28.498 ms | +589.4 % |

**Read the first row before designing anything.** The "97×" claim has effectively zero
headroom: **0.43 %**, which is smaller than the run-to-run noise on most things we
measure. Any block that adds measurable compute forfeits the number 97 and we have to
re-quote. That is not a reason to refuse every block — it is a reason to stop treating
97× as a free-standing asset and start treating the *tier* as the budget. The gate's
budget threshold is therefore set at the **≥ 90× tier (+8.00 % MACs)**, not the 97× one:
90× is still a two-orders-of-magnitude claim, and pinning the budget to 0.43 % would
reject every candidate before it was designed.

Two caveats on using MACs this way, both real:

* MACs **understate** our cost. `src/models/complexity.py` counts only conv/matmul work;
  our graph is LayerNorm-heavy and bandwidth-bound, and none of that elementwise
  arithmetic is counted. A +6 % MAC delta can be a larger latency delta.
* Latency is not linear in MACs on an NPU at all. Kernel size changes tiling and
  memory traffic; a 7×7 depthwise and an 11×11 depthwise with the same MAC count do not
  cost the same.

So the MAC budget is a **triage signal**. The AI Hub INT8 profile job is the arbiter,
and the gate says so on every verdict, including PASS.

---

## 3. Reference scale for "cheap"

The current DFMG at width 24 costs **+41,912 params, +0.252 %** — the project's own
yardstick for a cheap block. Confirmed two independent ways: the gate builds the arch
and counts, and the same total falls out of the per-layer algebra
(bank `B·C·k²` + squeeze + excite + merge `C·B` + out + `dfc_head`) at the two
highest-resolution decoder stages, C = 48 and C = 24.

Worth knowing, and reported separately by the gate: **1,160 of those 41,912 params are
`dfc_head`**, which runs only under `self.training` and never ships. The **deployed**
cost is **+40,752 (+0.2450 %)**. Parameters are not the interesting axis anyway:

| arch | params | Δ params | Δ deployed | MACs @256² | Δ MACs | claim tier that survives |
|---|---:|---:|---:|---:|---:|---|
| baseline | 16,632,387 | — | — | 9.3275 G | — | 97× (as measured) |
| DFMG k=7, B=4 | 16,674,299 | +41,912 (+0.2520 %) | +40,752 (+0.2450 %) | 9.8749 G | **+5.87 %** | ≥ 90× |
| DFMG k=11, B=4 | 16,695,035 | +62,648 (+0.3767 %) | +61,488 (+0.3697 %) | 10.5543 G | **+13.15 %** | ≥ 75× |

**The asymmetry is the point.** Going k=7 → k=11 costs +0.12 % params and **+7.3 %
MACs**. A depthwise band bank is almost free in weights and expensive in compute,
because its cost is `B·C·k²·H·W` at the two highest-resolution decoder stages, where
H·W is largest. Quoting a frequency block's cost in parameters — as +0.252 % invites —
understates it by more than an order of magnitude. **Judge these blocks on MACs and on
device latency, never on parameter count.**

Practical consequence for the k=11 decision. Project records settled k=11 as the right
value on accuracy grounds (+0.384 dB at k=11 vs +0.385 at k=15 and +0.365 at k=7 —
saturating), and the arms have been running k=7. The gate returns **CONDITIONAL** on
k=11 for exceeding the MAC budget, not FAIL: its op set is byte-identical to the
baseline's, so there is no new compile risk, only an unmeasured latency. The +0.019 dB
that k=11 buys over k=7 costs +7.3 % MACs and drops the defensible claim from ≥ 90× to
≥ 75×. That trade needs a real profile job before it is made, and the accuracy delta
is well inside the reproducibility floor for its window in any case.

---

## 4. The INT8 leg — the one that actually bites

**FP32 export success is not deployability, and neither is FP32 compilation.** Two of
the ten audited methods prove it, and a gate that stopped at FP32 would have passed
both:

| method | ONNX export | FP32 on device | INT8 quantize → compile | jobs |
|---|---|---|---|---|
| **DFPIR** (CVPR 2025) | SUCCESS, opset 17 TorchScript, first try, 5856 nodes | **compiles and profiles**: 290,658 ms on QNN (1974/1974 NPU), 299,862 ms on TFLite (3178/3178) | **FAILED** — `Conversion to context binary failed with exit code 15`, reproduced on two independent submissions | quantize `jpr0kdr7p`, compile `j574znzn5` / `jgk4zkwnp` |
| **HOGformer** (AAAI 2026) | SUCCESS, opset 17 TorchScript, first try, but **51,176 nodes** for 16.6 M params (~9× PromptIR's 5619 at 2.1× fewer params) | — | **FAILED** — `Time limit exceeded in compilation step. The optimization level is 3 (highest is 3). Lowering it with --qnn_context_binary_optimization_level 1 can significantly reduce compile time…` — and AI Hub then **rejects that flag as an unrecognized argument**. Its own error message names a remedy the service will not accept. | quantize `jgk4z01np`, compile `jp41q4q2p` / `j5qy8dxog` |

DFPIR is the sharper lesson: it went all the way through a real device profile in FP32
and still died on the INT8 context binary. Nothing observable before the INT8 job
predicted it.

Two structural notes that generalise into the gate:

* **Graph size, not parameter count, is what the compiler has to swallow.** HOGformer
  has fewer parameters than PromptIR and 9× the nodes, because HOG binning unrolls into
  thousands of `Constant`/`Equal`/`Where`/`ScatterND`/`Mod`/`Atan` nodes. The gate
  therefore reports node count and per-op count deltas, not just op *types*.
* **An error message's suggested fix may not exist.** HOGformer's blocker has no
  documented route around it on this service. Budget for a failure with no workaround.

### How the gate makes the INT8 step explicit

The gate never returns PASS on the strength of an FP32 export. Its three verdicts mean:

* **PASS** — zero new op types versus a graph we have *already* taken through INT8
  quantize → compile → profile at 1347/1347 layers on NPU. **Compile risk is unchanged**:
  the INT8 compiler has already accepted this exact operator repertoire. **Latency is
  not**: a PASS is not a millisecond. Re-profile before quoting any ms or Nx figure.
* **CONDITIONAL** — new op types (all of them ALLOWED or verified-historical), or an
  INT8-caution op count that grew, or a budget overrun. **Not cleared to train.** The
  outstanding evidence is a real AI Hub INT8 job, named below.
* **FAIL** — a new FORBIDDEN or UNKNOWN op type, a new value-dependent shape or index
  input, a leaked training-only parameter, an unwired block, an inexact merge, or an
  export that will not load. Terminal: redesign the block, do not waive the gate.

The INT8-caution set is QNN's, from `src/export/op_coverage.py`:
`ReduceMean, Sqrt, Pow, Div, DepthToSpace, Slice`. Any positive count delta on one of
these escalates to CONDITIONAL, because those are precisely the ops the INT8 leg
stumbles on. Note the baseline already carries `Div 136 / Pow 64 / Sqrt 64 /
ReduceMean 132 / Slice 147 / DepthToSpace 4` from LayerNorm2d and SimpleGate, and
compiles anyway — which is exactly why the gate diffs against the baseline instead of
checking an absolute allowlist. An earlier version of this check did the latter and
flagged the baseline's own `Div`/`Pow`/`Sqrt` as failures.

### The commands — **do not submit these as part of gating**

The gate itself submits nothing. Running these costs real AI Hub quota and hours of
wall clock, so submit only for a candidate that has already cleared C2–C5 and is
actually going to be trained.

Environment. `qai_hub` 0.53.0 lives in `/home/minura/venvs/sots-audit`
(`--system-site-packages`). **Never install into the `adair-distill` or `fyp` conda
envs** — those are the training envs.

```bash
/home/minura/venvs/sots-audit/bin/python -c "import qai_hub; print(qai_hub.__version__)"
# one-time, if not already configured:
#   qai-hub configure --api_token <TOKEN>
/home/minura/venvs/sots-audit/bin/python -m src.export.aihub --list-devices
```

The three stages, exactly as `scripts/npu_bench_s11.py` and
`scripts/export_audit_ten.py` issue them:

```python
import qai_hub as hub

DEVICE = "Samsung Galaxy S24 (Family)"          # scripts/npu_bench_s11.py:52
SHAPE  = (1, 3, 256, 256)

# 1. real INT8 quantization -- weights AND activations
q = hub.submit_quantize_job(
        model=onnx_path,
        calibration_data={input_name: [calib[i:i+1] for i in range(len(calib))]},
        weights_dtype=hub.QuantizeDtype.INT8,
        activations_dtype=hub.QuantizeDtype.INT8,
        name=f"{tag}-quantize")

# 2. device compilation -- this is the step DFPIR and HOGformer die on
c = hub.submit_compile_job(
        model=q.get_target_model(),
        device=hub.Device(DEVICE),
        options="--target_runtime qnn_context_binary",   # export_audit_ten.py:58
        name=f"{tag}-compile")

# 3. on-device profile -- latency AND the compute-unit breakdown
p = hub.submit_profile_job(
        model=c.get_target_model(),
        device=hub.Device(DEVICE),
        name=f"{tag}-profile")
```

Or drive all three resumably: `python -m src.export.aihub_batch --submit`, then
`--status`.

**Calibration data must be real.** `src/export/aihub.py::make_calibration_data`
returns uniform noise and says so in its own docstring: it exercises the quantize path
but makes INT8 *accuracy* meaningless. Latency and op-support conclusions are
unaffected. For an accuracy number use `scripts/npu_bench_s11.py`'s builder, which
draws 64 calibration crops from the **training** split, disjoint from every scored
crop — calibrating on the images you then score flatters the INT8 number.

**Expected turnaround.** `src/export/aihub_batch.py` states the project's own
expectation in its docstring — submitting a dozen architectures serially through
quantize → compile → profile "takes hours" — and its driver defaults encode it:
`poll_seconds=30, max_minutes=180`. So budget **up to ~3 hours** for one ladder,
submit stages concurrently rather than blocking, and expect transient service errors:
`reports/aihub_submit.log` shows four consecutive `Internal API failure` /
`Connection was closed` retries on a single submission with 15/30/60/120 s backoff.
That 3-hour window is not slack — HOGformer's failure *was* a compile time limit.

**Report both halves of the result.** A compile can succeed while layers fall back to
CPU or GPU, so quote latency together with the layers-on-NPU split
(`src/export/aihub.py::_extract_compute_units`). "1347/1347 on NPU" is load-bearing;
a latency alone is not.

---

## 5. The numbers a candidate block must beat

| axis | budget | verdict if exceeded | why this number |
|---|---|---|---|
| new ONNX op types vs baseline | **0** | CONDITIONAL if all ALLOWED / verified-historical; FAIL if any FORBIDDEN or UNKNOWN | zero new types ⇒ the INT8 compiler has already accepted this repertoire |
| new value-dependent shape/index inputs | **0** | FAIL | the blocker class that kills AdaIR and MoCE-IR outright |
| training-only params in the graph | **0** | FAIL | it ships weights that do nothing and perturbs the quantization ranges |
| eval-live params per inserted block | **≥ 1** | FAIL | a block whose params are all eval-dead is not wired in |
| merge error (reparameterisable bank) | **< 1e-5** at a boundary-dominated input | FAIL | the deployed graph must be the trained graph |
| Conv nodes where the branches were | **exactly 1** | FAIL | a merge that does not collapse has not merged |
| Δ params | **≤ +2.00 %** | CONDITIONAL | ~8× the current DFMG's +0.252 %; params are the cheap axis |
| Δ MACs @256² | **≤ +8.00 %** | CONDITIONAL | the ≥ 90× tier's +8.24 % headroom, rounded down |
| INT8-caution op count growth | **0** | CONDITIONAL | `ReduceMean/Sqrt/Pow/Div/DepthToSpace/Slice` — the ops the INT8 leg stumbles on |

---

## 6. Validation record — 2026-09-07

`python scripts/block_export_gate.py --case all --verify-baseline-hist --negative-control`

| case | verdict | note |
|---|---|---|
| C5 merge self-test | **PASS** | 1.43e-06 boundary / 2.86e-06 interior; 1 Conv merged vs 8 unmerged; both traps caught |
| negative control | **PASS** | forbidden ops, value-dependent index, and a training-only leak all rejected |
| baseline | **PASS** | zero op-type diff, zero count deltas, 0 value-dependent, 0 eval-dead |
| DFMG k=7 (current arms) | **PASS** | +41,912 params, +5.87 % MACs; zero new op types; `dfc_head` detected training-only and absent from the graph |
| DFMG k=11 (records' choice) | **CONDITIONAL** | MAC_BUDGET > 8 % (+13.15 %); op set identical to baseline, so no new compile risk — needs a profile job, not a redesign |

Cached baseline histogram `/tmp/base_w24_hist.json` (28 op types, `Conv 250, Mul 398,
Add 291, ReduceMean 132, Div 136, Pow 64, Sqrt 64, Slice 147, Constant 643,
Identity 206, Mod 4`) **matched a fresh export exactly** and was reused. Re-verify any
time with `--verify-baseline-hist`.

Two findings from building the gate, both worth keeping:

* **`DecoderFreqMiningGate.dfc_head` cannot leak, for a reason that will not
  generalise.** Its output goes to `self._last_dfc`, never to a `forward()` return
  value, so the tracer prunes it — even when the module is exported in TRAIN mode
  (measured; the gate records this as negative control N3a). A candidate block that
  *returns* its auxiliary output, as most aux-loss designs do, has no such protection.
  This is why C4 scans ONNX initializer and node names rather than trusting the idiom.
* **The exact-merge boundary test is load-bearing, and it is easy to build one that
  is not.** Measured on the gate's own five-branch stub at k=7, 9×9 input:
  the correct convention gives 1.43e-06; using cross-correlation instead of the full
  linear convolution gives **7.40** at the boundary; padding "same" at each step of a
  separable branch gives **2.28** at the boundary but **1.91e-06** on an interior crop
  — it passes an interior-only test while being wrong. A branch whose two factors are
  purely axis-separable (a `(1,k)` row then a `(k,1)` column) hides the padding trap
  entirely, because the intermediate outside the image really is zero; the stub carries
  a fifth branch, `(3,k-2)` then `(k-2,3)`, whose factors overlap in both axes,
  specifically so the trap is exercised. A merged branch support must also not exceed
  k×k (`h1+h2-1 ≤ k`), or it cannot be folded into a k×k conv at all.
