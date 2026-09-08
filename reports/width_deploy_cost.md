# Width vs deployment cost — does a ~24M or ~29M StudentV3 still ship?

Produced 2026-09-08 on devon. Every number below is tagged **MEASURED** (an
instrument produced it) or **ESTIMATED** (a model produced it from measurements).
No number here is a new on-device profile: **no AI Hub job was submitted.**

Environment: `/home/minura/venvs/sots-audit/bin/python`, torch 2.5.1+cu124,
onnx 1.17.0, qai_hub 0.53.0. Nothing was installed anywhere. Training envs
untouched, no training started or stopped, GPUs left idle.

---

## VERDICT

**Yes — width 28 and width 32 still deploy, and the deployment axis is not the
binding constraint. Training cost is not one either: a 90k KD run costs
~19.7 h at w28 and ~19.8 h at w32 on devon, against 19.5 h MEASURED at w24.
Roughly seven to eleven extra minutes over the whole run.**

Three findings carry the verdict, in descending order of evidential strength:

1. **MEASURED — the ONNX graph does not change at all.** At widths 16, 24, 28
   and 32 the exported graph has the **identical 2645 nodes, identical 28 op
   types, and an identical per-op histogram** — every count, including all six
   INT8-caution ops. Growing width introduces **zero** new op types and **zero**
   op-count deltas. `scripts/block_export_gate.py` returns CONDITIONAL at both
   w28 and w32 tripped **only** by `PARAM_BUDGET>2.0%` / `MAC_BUDGET>8.0%` —
   budgets written for *adding a block at fixed width*, not for a width change.
   C2 (op diff), C3 (backend + value-dependent shapes) and C4 (training-only
   leak) are all clean at both widths.

2. **MEASURED, n=12 paired on-device comparisons — width 24 → 32 costs +76 %
   MACs and +1.7 % latency on the actual target device.** `reports/aihub_jobs.json`
   holds 36 real Galaxy S24 INT8 profile jobs: four block layouts x three norm
   variants x three widths. Every w24→w32 pair lands between **−4.26 % and
   +6.72 %** latency for a +76 % MAC increase. The naive "latency tracks MACs"
   projection is wrong by a factor of ~45 in this regime.

3. **MEASURED — a 29.16M-parameter width-32 NAFNet has already been compiled and
   profiled INT8 on this exact device**: 6.11 ms, 1321/1321 layers on NPU,
   103.4 MB peak (`reports/export_audit_ten.json` -> `_carried_forward.NAFNet`).
   Width-32-scale is not hypothetical on this service; it has shipped.

**The one thing I would not do is pick width 28.** See "Why w28 may be the worst
of the three" below — it is a hypothesis, not a measurement, but it is cheap to
test and expensive to get wrong.

**What is still outstanding.** A PASS on op types is not a millisecond. The only
arbiter of w28/w32 latency is a real AI Hub INT8 quantize -> compile -> profile
submission, exactly as `reports/block_budget.md` section 4 specifies. Budget ~3 h.

---

## 1. Params and MACs at 256x256 — MEASURED

**Method:** `torch.utils.flop_counter.FlopCounterMode` via
`src/models/complexity.py`, which halves the counter's output because it reports
2 FLOPs per multiply-accumulate (convention pinned by `tests/test_complexity.py`).
**`thop` was not used and was not installed.** Batch 1, input `(1,3,256,256)`,
arch = the `arch` block of `configs/train/s11_w24_kd.yaml` verbatim with only
`width` overridden. Script: `/tmp/widthdeploy_macs_export.py`,
results `/tmp/widthdeploy_results.json`.

| width | params | delta params vs w24 | GMACs @256^2 | MACs rel. w24 | ONNX nodes | ONNX op types | .onnx size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 7,447,331 | −55.22 % | 4.2420 | 0.4548 | 2645 | 28 | 30.1 MB |
| **24 (deployed)** | **16,632,387** | — | **9.3275** | **1.0000** | 2645 | 28 | 66.8 MB |
| 28 | 22,590,263 | +35.82 % | 12.6113 | **1.3521** | 2645 | 28 | 90.6 MB |
| 32 | 29,458,371 | +77.11 % | 16.3892 | **1.7571** | 2645 | 28 | 118.1 MB |

Cross-checks that this is the right model: the w24 row reproduces
`reports/block_budget.md`'s **16,632,387 params / 9.3275 G MACs** exactly, and the
w24 op histogram matches the cached baseline `/tmp/base_w24_hist.json`
(`Conv 250, Mul 398, Add 291, ReduceMean 132, Div 136, Pow 64, Sqrt 64,
Slice 147, Constant 643, Identity 206, Mod 4`) exactly. The w28 and w32 param
counts match the figures in the question and `reports/research_plan/plan.md`'s
own budget table.

---

## 2. Is MACs growth exactly width^2 ? — MEASURED: no, it is w^1.96

| transition | MACs exponent | params exponent |
|---|---:|---:|
| w16 -> w24 | 1.9433 | 1.9817 |
| w24 -> w28 | **1.9567** | 1.9862 |
| w24 -> w32 | **1.9593** | 1.9870 |
| w16 -> w32 | 1.9499 | 1.9839 |

**The mechanism, exactly.** MACs are not approximately quadratic — they are
*exactly* a quadratic plus a linear term with zero constant. Fitting on three
widths and predicting the fourth:

    MACs(w) = 15,439,862.5 * w^2  +  18,087,936 * w      (residual 0 at all four widths)

w=28 predicted 12,611,314,408 vs measured 12,611,314,408 — exact to the MAC.
Parameters obey the same form: `params(w) = 28,444.75 w^2 + 10,342 w + 3`
(the `+3` is the output conv's three biases), also exact at w=28.

The linear term is the work that does **not** scale with width^2:

* the **depthwise 3x3 conv inside every NAFBlock** — `groups = C`, so its cost is
  `9*C*H*W`, linear in C. This is the dominant contributor.
* the **stem** `Conv2d(4 -> width, 3x3)` at full resolution (4 input channels: 3
  image + 1 dark-channel prior).
* the **output** `Conv2d(width -> 3, 3x3)` at full resolution.

Linear share of total MACs: 6.82 % at w16 -> 4.65 % at w24 -> 4.02 % at w28 ->
3.53 % at w32. It shrinks as width grows, which is why the exponent creeps
toward 2.

**Practical consequence: a naive width^2 projection is barely wrong.** It
overestimates MACs by **+0.67 %** at w28 and **+1.18 %** at w32. If you are
projecting from MACs, sub-quadratic scaling is not the source of your error —
the MACs->latency step is (section 4).

---

## 3. Provenance of the 4.835 ms — MEASURED and fully traceable

| field | value | source |
|---|---|---|
| model | StudentV3 w24, arm **S11-W24-KD** @ iteration 90,000 | `reports/npu_bench_s11.json` `label`/`iteration` |
| device | **Samsung Galaxy S24 (Family)** — Snapdragon 8 Gen 3, Hexagon v75 | `scripts/npu_bench_s11.py:52` `DEVICE_NAME` |
| runtime | **Qualcomm AI Hub**, `hub.submit_profile_job`, compiled with `options="--target_runtime qnn_context_binary"` | `scripts/npu_bench_s11.py` `submit()` |
| precision | **INT8 weights AND INT8 activations** — `hub.submit_quantize_job(weights_dtype=INT8, activations_dtype=INT8)` | same |
| calibration | 64 real crops from the **training** split, disjoint from every scored crop | `build_calib()` |
| input | fixed **`(1, 3, 256, 256)`**, no dynamic axes, opset 17 | `SHAPE`, `src/export/to_onnx.py` |
| latency | **4.835 ms** -> 206.83 FPS | `reports/npu_bench_s11.json` `latency_ms` |
| residency | **1347 / 1347 layers on NPU (100.0 %)** | `reports/export_audit_ten.json` `_carried_forward["ours (S11-W24-KD)"]` |

Quoting the audit's own protocol block verbatim
(`reports/export_audit_ten.json` `_meta.protocol.device`):

> `"Samsung Galaxy S24 (Family), INT8 weights and activations, --target_runtime qnn_context_binary"`

and the carried-forward row:

> `"ours (S11-W24-KD)": {"latency_ms": 4.835, "compute_units": {"NPU": 1347}, "npu_pct": 100.0, "params": 16632387, "note": "INT8, same device and same 256x256 protocol"}`

**The number is traceable.** It is a real device profile of the trained w24
student, not a simulation, not a projection, and not an FP32 figure.

Two caveats that come with it and are already in the project record:
`reports/two_paper_plan.md` notes 256x256 is **one tile**, a 1080p frame is ~32
tiles, so 4.835 ms must never be quoted as "1080p in 4.8 ms"; and INT8 costs
0.36-0.74 dB against a matched FP32 reference.

---

## 4. Latency at w28 and w32

### 4a. The MACs-proportional projection — ESTIMATED, and an upper bound only

| width | MACs rel. w24 | projected ms | projected FPS | x PromptIR (471.018 ms) | claim tier that survives |
|---:|---:|---:|---:|---:|---|
| 24 | 1.0000 | 4.835 **(MEASURED)** | 206.8 | 97.42x | >=97x as measured |
| 28 | 1.3521 | **6.537** | 153.0 | 72.1x | >=50x (loses >=75x) |
| 32 | 1.7571 | **8.496** | 117.7 | 55.4x | >=50x |

**MACs-proportional latency is an ASSUMPTION, and this project has already
measured it failing badly in both directions.** Three of its own results:

* `cvpr2027/DECISIONS.md` (2026-09-08): the pyramid global-context block costs
  **+26 % wall-clock for +0.56 % MACs** — MACs understate by ~46x.
* `reports/block_budget.md` section 3: DFMG k=7 -> k=11 costs **+0.12 % params
  for +7.3 % MACs** — params understate by ~60x.
* `reports/student_sweep.md`: `w16_sidd` has **3.9x fewer MACs than `w32_b28`
  and is slower on device** (4.74 vs 4.47 ms). Cycle profiling of `w16_b8` puts
  **LayerNorm2d at ~62 % of NPU cycles (`Div` alone ~62 %) against ~3 % for
  `Conv`**. MACs count the 3 %.

So the table above is an **upper-bound-quality estimate**. It is the number to
quote if you must be conservative; it is not a prediction.

### 4b. The device already answered this question — MEASURED, n=12

`reports/aihub_jobs.json` contains 36 completed Galaxy S24 INT8 profile jobs
spanning **four block layouts x three norm variants x widths 16/24/32**, same
device, same 256x256 protocol, same QNN context binary. Twelve of them are
matched w24->w32 pairs that hold everything but width fixed:

| layout | norm | w24 ms | w32 ms | delta latency | delta MACs |
|---|---|---:|---:|---:|---:|
| b8 | FC | 2.252 | 2.250 | **−0.09 %** | +75.8 % |
| b8 | NF | 2.248 | 2.263 | +0.67 % | +75.8 % |
| b8 | NE | 1.536 | 1.489 | **−3.06 %** | +75.8 % |
| b14 | FC | 2.580 | 2.708 | +4.96 % | +76.2 % |
| b14 | NF | 2.576 | 2.679 | +4.00 % | +76.2 % |
| b14 | NE | 1.735 | 1.732 | −0.17 % | +76.2 % |
| b28 | FC | 3.328 | 3.545 | +6.52 % | +76.4 % |
| b28 | NF | 3.320 | 3.543 | **+6.72 %** | +76.4 % |
| b28 | NE | 2.124 | 2.217 | +4.38 % | +76.4 % |
| **sidd** | **FC** | **4.223** | **4.249** | **+0.62 %** | +76.2 % |
| **sidd** | **NF** | **4.225** | **4.226** | **+0.02 %** | +76.2 % |
| **sidd** | **NE** | **2.792** | **2.673** | **−4.26 %** | +76.2 % |
| | | | **mean +1.69 %** | | **+76.2 %** |

`sidd` is the **current student's block layout** (`enc [2,2,4,8] / mid 12 /
dec [2,2,2,2]`) and `FC` is the **current student's norm** (`affine_clamp(8.0)`
at full resolution, `layernorm2d` elsewhere). The `sidd`/`FC` row is therefore
the single most transferable measurement available: **+0.62 %**.

Repeatability floor for these jobs: the FC-vs-NF pairs differ only by `Clip`
nodes and span **−0.57 % to +1.08 %, mean +0.10 %** (n=12). So the `sidd` w24->w32
delta is *inside the measurement floor* — indistinguishable from zero.

Transferred to the deployed student (**ESTIMATED**, by applying the measured
NAFNet width ratio to the measured StudentV3 latency):

| basis | w32 ms | FPS | x PromptIR |
|---|---:|---:|---:|
| sidd/FC ratio (+0.62 %) | **4.865** | 205.6 | 96.8x |
| pooled n=12 mean (+1.69 %) | **4.917** | 203.4 | 95.8x |
| worst observed (+6.72 %) | 5.160 | 193.8 | 91.3x |
| best observed (−4.26 %) | 4.629 | 216.0 | 101.8x |

**Bottom line for w32: the honest interval is ~4.6-5.2 ms MEASURED-adjacent, with
a ~8.5 ms hard upper bound from the naive MACs projection.** Even the upper bound
is 117.7 FPS and clears the >=50x tier and both FPS tiers in
`reports/block_budget.md` section 2 by a wide margin.

The contrast with w16->w24 is what makes this credible rather than lucky. Those
twelve pairs give **+44.5 % latency for +120 % MACs (range +41.0 % to +51.7 %)** —
i.e. latency there tracks *width* (x1.5 width -> x1.445 latency), exactly what a
LayerNorm-dominated, per-element-bound graph predicts. From w24 to w32 that
model predicts +33 % and the device delivered +1.7 %. **The linear-in-width model
holds below w24 and breaks above it.** I do not have a measurement that explains
why; see 4c for the hypothesis and the ASSUMPTIONS list for why it matters.

### 4c. Why w28 may be the worst of the three — HYPOTHESIS, not measured

The w24->w32 discontinuity has an obvious candidate mechanism: **channel
alignment on Hexagon.** HVX vectors are 128 bytes = 128 INT8 lanes. Per-stage
channel counts are:

| width | stage channels | alignment |
|---:|---|---|
| 16 | 16, 32, 64, 128, 256 | all powers of two |
| **24** | 24, 48, 96, 192, 384 | multiples of 8, **not of 32** |
| **28** | 28, 56, 112, 224, 448 | multiples of 4, **not of 8** |
| 32 | 32, 64, 128, 256, 512 | all powers of two |

If w24 is already paying for padded vector tiles it does not fill, w32 fills tiles
it was already paying for — which is exactly the shape of the measurement. Under
that hypothesis **w28 pads to the same tiles as w32 and costs roughly what w32
costs, while carrying 6.9M fewer parameters and 3.8 GMACs less capacity.** That
would make w28 strictly dominated: w32's price for w28's capability.

There is **no measurement of any non-multiple-of-8 width in this repo** — the
whole sweep is 16/24/32. So this is a hypothesis with a plausible mechanism and
no evidence, and it must not be quoted as a finding. It is, however, cheap to
settle: one quantize->compile->profile ladder at w28 and w32 (~3 h, per
`reports/block_budget.md` section 4) answers it and produces the real latency
numbers this report cannot.

---

## 5. Export path and memory — MEASURED, nothing breached

### Op-type diff (the project's actual legality rule)

`reports/block_budget.md` section 5 defines legality as a **diff against the
baseline histogram**, not an allowlist. Result at every width:

| width | op types | nodes | new op types vs w24 | op-count deltas vs w24 | INT8-caution growth |
|---:|---:|---:|---|---|---|
| 16 | 28 | 2645 | **NONE** | **NONE** | 0 |
| 28 | 28 | 2645 | **NONE** | **NONE** | 0 |
| 32 | 28 | 2645 | **NONE** | **NONE** | 0 |

The histograms are byte-identical dicts — I compared them as dicts, not just as
key sets. Every INT8-caution count (`ReduceMean 132, Sqrt 64, Pow 64, Div 136,
DepthToSpace 4, Slice 147`) is unchanged. This is expected — same ops, wider —
but the project's rule is to verify, not assume, and it is now verified.

### `scripts/block_export_gate.py`, run at both widths

    BLOCK_GATE_WORKDIR=/tmp/widthdeploy_gate  python scripts/block_export_gate.py --set width=28 --name w28
    BLOCK_GATE_WORKDIR=/tmp/widthdeploy_gate  python scripts/block_export_gate.py --set width=32 --name w32

| check | w28 | w32 |
|---|---|---|
| C1 BUDGET | params +35.82 %, MACs +35.21 % | params +77.11 %, MACs +75.71 % |
| C2 OP DIFF | 28 types / 2645 nodes, **NEW: NONE, deltas: NONE** | 28 types / 2645 nodes, **NEW: NONE, deltas: NONE** |
| C3 BACKEND | nothing to adjudicate; value-dependent signatures **0**, NEW **NONE** | same |
| C4 LEAK | 0 eval-dead params, **0 leaks** (482 initializers scanned), `streak_gates` 16/16 eval-live | same |
| C5 MERGE | n/a — no reparameterisable bank in this arch | n/a |
| **verdict** | **CONDITIONAL** — `PARAM_BUDGET>2.0%`, `MAC_BUDGET>8.0%` only | **CONDITIONAL** — same two only |

Read that verdict correctly. The 2 % / 8 % budgets exist to bound *what a
candidate frequency block may add at fixed width* (section 3 of
`block_budget.md` calibrates them against DFMG's +0.252 % params / +5.87 % MACs).
A width change is not that kind of change and those thresholds do not adjudicate
it. **The two checks that speak to whether the graph will compile — C2 and C3 —
return a zero diff.** Per `block_budget.md`'s own definition of PASS ("zero new
op types versus a graph we have already taken through INT8 quantize -> compile ->
profile"), the **compile risk is unchanged** at both widths. What is unchanged is
*risk*, not *latency*.

### Size limits in the export path

| limit | w32 value | headroom |
|---|---|---|
| ONNX protobuf 2 GB cap | 118.1 MB file, 117.6 MB of initializers | ~17x |
| largest single initializer | **2.097 MB** | far from any per-tensor cap; external-data not needed |
| ONNX checker | `onnx.checker.check_model` passed at all four widths | — |
| graph node count (the HOGformer failure mode: 51,176 nodes -> "Time limit exceeded in compilation step") | **2645, unchanged from w24** | this failure mode is not approached |
| AI Hub accepted model size | PromptIR at **35,592,263 params** compiled and profiled end-to-end on this device | w32's 29.46M is *smaller* than something the service has already accepted |

### Device memory

`reports/aihub_jobs.json` peak memory across all 36 profiled jobs: **97.42 -
100.68 MB**, with no relationship to width or MACs. Commit `370ea39` states the
conclusion:

> "Total peak footprint is 98-100 MB across a 4.3x MAC range and a 4x parameter
> range, and is unchanged by the normalization scheme -- it is dominated by fixed
> QNN runtime overhead, not by the model. So it cannot be used to choose between
> candidates... This was flagged as a possible binding constraint ahead of
> latency. Measured, it is not one at these model sizes."

Independently: the 29,159,715-param NAFNet in `export_audit_ten.json` profiled at
**103.4 MB**. A width-32-scale model's on-device footprint is a MEASURED quantity
in this repo and it is ~100 MB.

*(Note: the `peak mem MB` column in `reports/student_sweep.md`'s main table shows
7-18 MB for most rows and 100 MB for `w32_sidd`. That column is stale — it
carries the incremental working set for the early rows, which commit `370ea39`
re-harvested. The raw JSON, quoted above, is the authority, and it shows the
w32 row is not an outlier.)*

**Nothing in the export path has a size limit that width 32 breaches, and no new
ONNX op type appears at any width.**

---

## 6. Is there a stated deployment budget? — no ms target exists

I searched `reports/*.md`, `cvpr2027/**`, `configs/`, `README.md` and the full
git log for a latency target. A regex for any "N ms target / budget / ceiling"
phrasing returns **zero hits repo-wide.** What exists instead:

| constraint | value | status |
|---|---|---|
| **parameter ceiling** | **10M** — "Parameter ceiling: **10M** (bounds model size only)... Parameters are a *ceiling*, not a target" (`reports/student_sweep.md`) | **already breached by the deployed model** (16.63M) and superseded |
| **the ceiling's own justification** | "**The 7.4M ceiling was never justified by a measured latency budget** — it was inherited from the family selection." (`reports/research_plan/plan.md`) | explicitly retired |
| **student size policy** | commit `65707e2`: "**student size is a FREE variable**... The 7.45M student was being treated as a fixed constraint in rev1. It is not. Measured budget: w32 StudentV3 is 29,458,371 params, 1.02x the teacher's 28.78M, so **teacher scale IS reachable**." | current policy — **w32 is the registered plan** |
| **claim tiers** (a rhetorical budget, not a hardware one) | >=97x -> 4.856 ms; >=95x -> 4.958 ms; >=90x -> 5.234 ms; >=75x -> 6.280 ms; >=50x -> 9.420 ms; **>=60 FPS -> 16.667 ms; >=30 FPS -> 33.333 ms** (`reports/block_budget.md` section 2) | the only numeric ms figures in the repo |
| **memory floor** | ~98-101 MB fixed QNN runtime overhead | "the floor any edge memory budget must clear" — not a ceiling we approach |

**There is no 5 ms or 10 ms target to fit.** Answering the question as if there
were one anyway:

| target | w24 (MEASURED 4.835) | w28 | w32 |
|---|---|---|---|
| **5 ms** | fits | fits on the device-ladder estimate (~4.87 ms); **fails** on the MACs bound (6.54 ms) | fits on the device-ladder estimate (4.87-4.92 ms, worst observed 5.16 ms); **fails** on the MACs bound (8.50 ms) |
| **10 ms** | fits | **fits on every estimate including the MACs upper bound** | **fits on every estimate including the MACs upper bound** |
| **60 FPS (16.67 ms)** | fits | fits with >=2.5x margin | fits with >=1.9x margin |

A 5 ms target would be genuinely at risk and could only be settled by a profile
job. A 10 ms target is safe at both widths under every assumption I can
construct, including the deliberately pessimistic one.

The claim that actually degrades is the **97.4x headline**. `block_budget.md`
already warns that tier has **+0.43 % headroom, "smaller than the run-to-run
noise on most things we measure"**. On the device-ladder estimate w32 lands at
95.8-96.8x — so **">=95x" survives and "97x" does not**. That is a sentence to
rewrite, not a deployment failure.

---

## 7. Training cost for a 90k KD run

### The anchor — MEASURED, from S11-W24-KD's own wall clock

`runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/train.log`,
timestamps between logged iterations (these intervals **include** validation and
checkpointing every 3000 iterations):

| segment | host | wall clock | iterations | ms/iteration |
|---|---|---|---:|---:|
| 01:00:25 -> 11:43:47 (it 0 -> 45k) | qbits (4080 S) | 10 h 43 m 22 s | 45,000 | **857.8** |
| 12:10:59 -> 22:20:01 (it 45k -> 90k) | **devon (4090)** | 10 h 09 m 02 s | 45,000 | **812.0** |
| 18:25:02 -> 21:40:13 (it 72k -> 87k, steady state) | **devon** | 3 h 15 m 11 s | 15,000 | **780.7** |

One optimizer iteration = `accum_steps: 2` x `batch_size: 16` x 128 px = 32
samples, with one live fp32 teacher forward per micro-batch.

> **Correction worth flagging.** `cvpr2027/DECISIONS.md` (2026-09-08) states
> "S11-W24-KD ran at **406.0 s/1000it** on the 4090". That is **exactly half the
> true rate**: 406.0 = 36,542.3 / 90, but `history.json`'s `elapsed_s` counter
> **resets on resume**, and those 36,542.3 s cover the 45,000 iterations from
> 45k to 90k, not 90,000. The devon rate is **812.0 s/1000it**. The same error
> propagates into that note's "qbits is 2.11x slower than devon" — this arm's own
> qbits leg ran at 857.8 s/1000it against its devon leg's 812.0, i.e. **~1.06x**.
> Anyone planning a run off the 406 figure will under-budget by 2x. I have not
> edited that file; it is not mine.

### The width delta — MEASURED, bounded GPU probe

`/tmp/widthdeploy_fullstep.py` reproduces one full Trainer KD iteration
(2 micro-batches, each: student forward under bf16 autocast + teacher
`forward_with_latent` in fp32 outside autocast + response KD + FeatureAdapter
feature KD + the trainer's `float(loss)` syncs; then `grad_norm`,
`clip_grad_norm_`, `opt.step()`, `EMA.update`). Synthetic tensors, no dataloader,
no checkpoints, ~3 min of GPU on an otherwise idle 4090. **This is a probe, not a
training run.**

| | w24 | w28 | w32 |
|---|---:|---:|---:|
| teacher forward alone, fp32, no autocast | 163.0 ms | 163.0 ms | 163.0 ms |
| student fwd+bwd+opt.step alone | 64.8 ms | 65.5 ms | 66.5 ms |
| **full KD iteration (2 micro-batches)** | **481.7 ms** | **486.9 ms** | **491.3 ms** |
| relative to w24 | 1.000 | **+1.08 %** | **+1.99 %** |
| peak VRAM | 5.87 GB | 6.50 GB | 7.10 GB |

The teacher forward is measured once and is **identical at every width** — it does
not see the student. The probe's w24 VRAM (5.87 GB) sits just above the real
run's logged `peak_vram_gb` 5.48 GB, which is the cross-check that the probe is
faithful.

**Why growing the student is nearly free:** the teacher forward is **326.0 ms of
every 481.7 ms compute-only iteration (67.7 %) and is completely fixed** — it
runs in fp32 outside autocast because `aten::fft_fft2` has no bf16 kernel, and it
does not care how wide the student is. Going w24->w32 adds +75.7 % MACs to the
student and 3.4 ms to a 481.7 ms iteration.

Two further reasons the delta is smaller even than the MAC ratio suggests, both
structural: at batch 16 x 128 px the student is launch- and bandwidth-bound on a
4090, not FLOP-bound (student-alone cost moves only 64.8 -> 66.5 ms for +75.7 %
MACs); and `EMA.update` and `grad_norm` are Python loops over `state_dict()` /
`parameters()`, so their cost tracks **tensor count**, which width does not change.

### Days to 90k — ESTIMATED (measured anchor + measured probe delta)

Projection is **additive**: `iter_ms(w) = measured_devon_iter_ms + [probe(w) -
probe(w24)]`. Additive rather than multiplicative because the ~299 ms/iteration
that the probe does not reproduce is the input pipeline and host-side overhead,
which is width-independent. (The multiplicative form is given as a pessimistic
bound and changes nothing.)

| width | delta probe | ms/iter (steady-state anchor 780.7) | **hours to 90k** | **days** | ms/iter (conservative anchor 812.0) | hours | days |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **24** | — | 780.7 **(MEASURED)** | **19.52** | **0.813** | 812.0 **(MEASURED)** | 20.30 | 0.846 |
| **28** | +5.2 ms | 785.9 | **19.65** | **0.819** | 817.2 | 20.43 | 0.851 |
| **32** | +9.6 ms | 790.3 | **19.76** | **0.823** | 821.6 | 20.54 | 0.856 |

Pessimistic multiplicative bound (assume *everything*, loader included, scales
with the probe ratio): w28 20.52 h, w32 20.70 h. Same conclusion.

**Answer: ~19.7 h (0.82 d) at w28 and ~19.8 h (0.82 d) at w32 on devon, against a
MEASURED 19.5 h at w24. Call it 20-21 hours for any of the three, and budget a
full day of wall clock per arm.** Growing the student to 29.46M adds about
**11 minutes** to a 90k run. Training cost is not a reason to stay at w24.

Three operational notes:

* **VRAM is not a constraint.** 7.10 GB peak at w32 against devon's 24.5 GB. Even
  w32 leaves room for a second arm, though sharing will slow both.
* **The run is input-bound, not student-bound.** Compute-only is ~12.0 h
  (481.7 ms/it x 90k) against 19.5 h actual — ~299 ms/iteration goes somewhere
  the probe does not model, almost certainly the multi-task dataloader
  (`num_workers: 6`, `cache_budget_gb: 0.75`, per-draw haze/rain/noise synthesis).
  Validation cannot account for it: 268 full-resolution images every 3000
  iterations amortises to ~1 ms/iteration. **This is a bonus finding, not part of
  the width question — if that pipeline were unblocked, every arm would get ~7 h
  faster regardless of width.** I have not confirmed it and it should not be
  quoted without its own measurement.
* qbits (4080 SUPER) ran this same arm at 857.8 ms/it -> **~21.4 h for 90k**. Only
  ~6 % slower than devon for this workload — but per CLAUDE.md it is seized by a
  collaborator's vLLM server and has already OOM-killed two arms. Unattended
  w28/w32 runs belong on devon.

---

## ASSUMPTIONS THAT COULD BE WRONG

1. **The width ladder in `aihub_jobs.json` is NAFNet, not StudentV3.** All 36
   profile jobs are the plain NAFNet family. The deployed student adds
   `use_dcp_prior`, `use_strip_pool` and `use_oriented_streak`: at w24 that is
   4.835 ms / 1347 NPU layers versus `w24_sidd_FC`'s 4.223 ms / 1273 layers —
   **+0.612 ms and +74 layers of operators whose width-scaling behaviour has
   never been profiled.** I assumed they scale like the backbone. If the strip
   and oriented gates scale worse (their 1xk / kx1 depthwise convs and 1x1
   projections are a different shape of work), the w32 estimate is low. This is
   the single largest weakness in 4b.

2. **The w24->w32 near-zero latency delta is unexplained, and I have offered a
   mechanism I cannot test.** The linear-in-width model that fits w16->w24
   (+44.5 % observed vs +50 % predicted) predicts +33 % for w24->w32; the device
   gave +1.7 %. Twelve independent pairs agree, so it is not a single bad job —
   but "consistent" is not "understood". If the true cause is something that stops
   applying at 29.46M parameters or at StudentV3's larger graph, the estimate
   breaks. **The alignment hypothesis in 4c is a hypothesis.**

3. **Width 28 has never been profiled at any block layout.** Every w28 latency
   figure here is interpolation or projection. If 4c's alignment reasoning is
   right, w28 costs what w32 costs — and the whole "24M as a middle option" idea
   is a false economy. If it is wrong, w28 sits between them. **Nothing here
   measures w28 on a device.**

4. **The AI Hub jobs are from an earlier measurement generation.** The
   `aihub_jobs.json` sidd rows (4.223 ms at w24) and the `student_sweep.md` main
   table (6.09 ms at w24) are two different generations with different node
   counts (1273 vs 1321). I used the newer, norm-matched generation because its
   `FC` variant matches the deployed student's `affine_clamp(8.0)` config. Both
   generations give the same *ratio* answer (+1.15 % and +0.62 % for w24->w32), so
   the conclusion does not depend on the choice — but the absolute milliseconds
   in 4b are not directly comparable to 4.835 ms.

5. **A zero op-type diff removes compile *risk*, not compile *failure*.**
   `block_budget.md` section 4's own lesson: DFPIR exported clean, compiled FP32,
   and profiled on a real device at 290,658 ms — and then died on the INT8 context
   binary with "exit code 15", reproduced twice, with **nothing observable before
   the INT8 job predicting it**. A wider graph is a bigger allocation problem for
   the same compiler. I cannot rule out a width-triggered INT8 compile failure
   from static analysis, and neither can the gate.

6. **The GPU probe omits the dataloader, and I attributed the 299 ms/iteration
   residual to it without measuring it.** If some of that residual actually does
   scale with student width — a plausible candidate is host-side per-tensor work
   I mis-modelled — the additive projection understates. The multiplicative bound
   (w32 20.70 h) covers the case where *all* of it scales, and it is still under
   21 hours, so the conclusion is robust to this being wrong.

7. **90k iterations is assumed to be the right budget at every width.** A wider
   student may need more iterations to reach its own optimum, or may reach a
   given PSNR sooner. Nothing here measures convergence rate versus width. The
   day counts are for a fixed 90k schedule, and `research_plan/plan.md` already
   flags that the teacher trained for 285k+ iterations against our 90k.

8. **Devon is assumed idle and stays idle.** The probe ran on an empty GPU
   (0 MiB used, 2 % utilisation). The measured 780.7 ms/it anchor came from a run
   that had devon to itself. Two concurrent arms will not both hit these numbers.

9. **The 4.835 ms is one device, one shape, one tile.** Galaxy S24 / Hexagon v75
   at exactly 256x256. Everything in this report inherits that. A different
   Snapdragon tier, a different resolution, or a tiled 1080p pipeline is a
   different measurement, and `reports/two_paper_plan.md` already says so.

10. **`reports/aihub_jobs.json` records no repeat profiles of the same graph, so
    the +/-1 % repeatability floor I quoted is a proxy** — it comes from FC-vs-NF
    pairs, which are *nearly* but not exactly the same graph (FC adds `Clip`
    nodes). True job-to-job variance on an identical binary is unmeasured and
    could be larger.

---

### Artifacts

Read-only analysis; nothing in the repo was modified and no AI Hub job was
submitted. Scratch outputs live in `/tmp` under a `widthdeploy_` prefix
(`widthdeploy_macs_export.py`, `widthdeploy_gpu_probe.py`,
`widthdeploy_fullstep.py`, `widthdeploy_results.json`, `widthdeploy_gpu.json`,
`widthdeploy_fullstep.json`, `widthdeploy_onnx/`, `widthdeploy_gate/`).
