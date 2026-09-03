# B0V3-KD-FEAT — model dossier
### Build lineage, module justification, resource paths, and the PCA-16 → distillation chain
**Compiled 2026-09-03 by direct inspection of the repo and `teacher-experiments/`, not from memory.**

---

## 1. Identity and resource paths

| item | path / value |
|---|---|
| Arm name | `B0V3-KD-FEAT` |
| Description | *Student v3 + response+feature KD (all_in_one teacher) — pure architecture comparison vs B0V2-KD-FEAT* |
| Config | `configs/train/b0v3_kd_feat.yaml` |
| Model config | `configs/model/nafnet_locked.yaml` |
| Model code | `src/models/student_v3.py` |
| Sub-blocks | `src/models/theory_blocks.py`, `src/models/nafnet.py`, `src/models/norms.py` |
| KD adapter | `src/models/feature_adapter.py` |
| Trainer / KD loss | `src/train/trainer.py` (adapter build L251-290; feature loss L800-816) |
| Run directory | `runs/b0v3_kd_feat/B0V3-KD-FEAT/B0V3-KD-FEAT_seed0_20260831_083259/` |
| Checkpoints | `best.pth`, `last.pth` — 120,892,254 bytes each, **both at iteration 90,000** |
| History | `history.json` (30 checkpoints) |
| Git commit | `a57f610952e75430c3e31558d1df89e4a7c63d68` |
| Seed | 0 |
| Parameters | **7,447,331** |
| Teacher | AdaIR all-in-one, `adair3d.ckpt` (frozen, eval mode) |

### Architecture block (from the config)

```yaml
arch: student_v3      width: 16
enc_blk_nums: [2,2,4,8]   middle_blk_num: 12   dec_blk_nums: [2,2,2,2]
norm_type: layernorm2d    full_res_norm_type: affine_clamp
clamp_bound: 8.0          enc_clamp_stages: [3]   deep_clamp_bound: 32.0
use_dcp_prior: true       use_strip_pool: true    use_oriented_streak: true
```

### Distillation block

```yaml
distill:
  teacher_task: all_in_one
  weight: 1.0          # response KD (output-level)
  feat_weight: 0.01    # feature KD on the teacher's latent_pre
```

Training: 90,000 iters, batch 16, patch 128, AdamW lr 1e-3, cosine + 3k warmup,
EMA 0.999, AMP, accum_steps 2, Charbonnier loss.

---

## 2. Results

**⚠️ The `history.json` values are on the LEAKED `demo` eval sets** (`test/derain/demo`,
`test/dehaze/demo` were carved from training). Use the clean re-score.

| source | denoise | derain | dehaze | mean |
|---|---:|---:|---:|---:|
| `history.json` @90k (**leaked**) | 30.793 | 36.241 | 34.315 | 33.783 |
| **clean re-score** (`reports/clean_eval_rescore.json`) | **30.794** | **35.159** | **29.744** | **31.899** |
| leak inflation | 0.000 | +1.082 | +4.571 | — |

**Versus the all-in-one AdaIR teacher** (measured fresh 2026-09-03 on the same clean
sets, `scripts/eval_teacher_all_tasks.py`, log `reports/teacher_all_tasks_eval_20260903.log`):

| task (clean set) | teacher | B0V3-KD-FEAT | gap |
|---|---:|---:|---:|
| denoise (BSD68) | 31.2534 | 30.794 | **0.459** |
| derain (Rain100L) | 38.6412 | 35.159 | **3.482** |
| dehaze (SOTS-clean) | 30.0719 | 29.744 | **0.328** |

Derain is the only gap above half a decibel.

---

## 3. Build lineage — from plain NAFNet, step by step

**Step 0 — the base.** Plain NAFNet, width 16, `[2,2,4,8]` / 12 / `[2,2,2,2]` —
**7,371,923 parameters**.

**Step 1 — the no-confound identity gate.** `student_v3.py` is built so that with all
three operator flags **off** it is *byte-identical* to plain NAFNet.
Verified by `scripts/smoke_student_v3.py`: **max output diff 0.0**, identical 7,371,923
params, `state_dict` loads with **0 missing / 0 unexpected**. This is load-bearing —
it means any PSNR delta is attributable to the added operators, not to an accidentally
different backbone.

**Step 2 — add the three degradation-matched operators** (+75,408 params, **+1.02%**):

| operator | where | params |
|---|---|---|
| `dark_channel_prior` | 4th input channel before the intro conv | **0** (parameter-free) |
| `StripPoolingGate` ×2 | bottleneck + first decoder stage | small |
| `OrientedStreakGate` ×2 | two highest-resolution decoder stages | small |

→ **7,447,331 params** = B0V3 (GT-only arm).

**Step 3 — add distillation** → B0V3-KD-FEAT. Response KD (weight 1.0) + feature KD on
the teacher's `latent_pre` (weight 0.01). The KD adapter is **training-time only** and
never enters the exported graph, so the parameter count of the deployable model is
unchanged at 7,447,331.

**Other verified properties** (`scripts/smoke_student_v3.py`): all **688** parameter
tensors receive finite gradient; odd-size input `(1,3,130,71)` round-trips; **no banned
ops** in the exported graph (DFT, MatMul, Softmax, ReduceL2, ReduceMin, Neg, Expand,
Where, Equal); whole-model op coverage has **zero new risk categories** vs the baseline.

---

## 4. Why each module — the measurement behind each decision

**Design principle:** *match the operator to the degradation's mathematical structure,
and add **nothing** where the baseline already ties.*

Measured per-task gap, student vs its own GT-only baseline
(`reports/kd_feature_multitask/cond_regression.md`):

| task | student | GT-only baseline | gap | action taken |
|---|---:|---:|---:|---|
| denoise | 30.69 | 30.69 | **tie** | **add nothing** |
| derain | 36.07 | 36.83 | −0.76 dB | oriented operator |
| dehaze | 34.10 | 34.65 | −0.55 dB | global operator + physical prior |

Independently corroborated by a controlled backbone study (arXiv:2310.11881): NAFNet
loses **1.7 dB / 2.9 dB** to Restormer on derain / dehaze but **wins** on deblur. Their
stated mechanism — depthwise conv has "relatively weak spatial mapping capability", and
derain/dehaze need "large-range or even global information" — is why the project treats
**global context**, not "frequency", as the real gap.

### Dehaze → physics + global context

- **`dark_channel_prior`** (He, Sun & Tang, CVPR'09/TPAMI'11). Koschmieder's scattering
  model `I = J·t + A·(1−t)` gives haze a closed form; the dark channel turns it into a
  **zero-parameter per-pixel transmission estimate**. The network does not have to
  rediscover from data what physics supplies directly. *AdaIR has no equivalent.*
- **`StripPoolingGate`** (Hu et al., CVPR'20). Pools along one *full* spatial axis at a
  time — genuinely global along that axis, not a bigger local window — from
  `AveragePool`+`Conv` rather than attention.

### Derain → orientation

- **`OrientedStreakGate`**. Rain decomposition (Kang, TIP'12; Li, CVPR'16) models
  `I = B + R` with `R` sparse and **directionally anisotropic**. Every NAFBlock kernel is
  square and 4-fold symmetric — structurally the wrong shape for a signal whose defining
  property is orientation. Freeman & Adelson (TPAMI'91) supply the theory: a small basis
  of oriented filters plus learned angle weights synthesises any orientation. Implemented
  as four depthwise kernels (0/45/90/135°, diagonals masked at init and **held by a
  gradient hook**) combined through an SE-style gate.
  Placement is deliberate: streaks are 3–10 px structures that do not survive to the
  bottleneck, so the operator sits where they are still resolvable.

### Denoise → nothing

The baseline already ties. Adding capacity would risk regression and confound later
ablations. **Restraint recorded as a design decision.**

---

## 5. What was deleted, and why

**`LaplacianFrequencyGate` is not in the default path.** Its sole justification was
AdaIR's Table-7 claim that frequency mining is worth **+1.58 dB**. That claim was
disproved by this project:

- AdaIR's frequency mask is **mathematically zero** at the resolution it trains at —
  `h_ = (h // 128 * threshold).int()` floors to 0 below 256 px, and AdaIR trains on
  128 px patches. The module degenerates to `torch.abs()`. Confirmed on 300 images
  (**TEST01**), and independently re-derived in **TEST18** and **TEST20**.
- Repaired properly (resolution-independent + differentiable) and retrained with a
  control arm, full network unfrozen: the fix is worth **~0.00 dB** — every arm within
  0.02 dB of baseline.
- Two independent SOTA lines have since dropped forward-pass FFT (SFNet ICLR'23 /
  FSNet TPAMI; EvoIR removes FFT+IFFT).

It remains importable from `theory_blocks` for ablation only.

---

## 6. NPU constraint — empirically enforced

Targets QNN (Hexagon) / TFLite / TensorRT, checked by **real ONNX export** through
`src/export/op_coverage.py`. This methodology caught **three bugs that reasoning alone
missed**:

1. `torch.min(dim=1)` + `−MaxPool(−x)` → lowered to `ReduceMin`/`Neg`, **absent from all
   three backend tables**. Rewritten as `min(a,b) = a − relu(a−b)` and `1 − MaxPool(1−x)`.
2. `.expand()` on a runtime shape → `Equal`/`Where`/`ConstantOfShape`, all UNKNOWN.
   Replaced by native `Add` broadcasting.
3. `adaptive_avg_pool2d` with a traced dynamic size → **export failure that appeared only
   inside the full model**, not in the isolated probe. Replaced by `mean(dim=…, keepdim=True)`.

Banned with evidence: `torch.fft` (absent everywhere); MDTA attention
(`scripts/probe_mdta.py` → `MatMul`/`Softmax`/`ReduceL2`, in no curated table).

**Known remaining risk, deliberately unchanged:** `LayerNorm2d` decomposes into
`ReduceMean`/`Pow`/`Sqrt`/`Div` — ~394 CAUTION ops, the dominant NPU risk, and finding F1
records that *normalisation, not convolution*, dominates INT8 Hexagon latency.

---

## 7. The distillation mechanism

Two terms, both against the frozen all-in-one AdaIR teacher.

**(a) Response KD** — weight **1.0**, output-level, student vs teacher pixels.

**(b) Feature KD** — weight **0.01**, on the teacher's **`latent_pre`**: AdaIR's
bottleneck tensor (`self.latent`'s output, `net/model.py:441`), captured **before**
`self.fre1`'s frequency modulation is applied. Captured by a `register_forward_hook`
(non-invasive; forward logic never reimplemented).

**The shape mismatch is real and measured**, not assumed:

| | teacher `self.latent` | student `middle_blks` |
|---|---|---|
| channels | 384 (`dim=48 · 2³`) | 256 (`width=16 · 2⁴`) |
| downsamples | 3 | 4 |
| resolution | 1/8 | 1/16 |

**`FeatureAdapter`** (`src/models/feature_adapter.py`): 1×1 conv 256→384 + bilinear
upsample ×2. The *student* is pulled **up** into the teacher's space (FitNets practice —
don't discard resolution/channels the teacher actually carries). It is **training-time
only** and never enters the exported graph, so it does not reopen the F7 export gate.

**The loss** (`trainer.py:800-816`): `L1 = mean|adapter(student.middle) − teacher.latent_pre|`,
masked by the *same* `kd_mask` as the response term (so the feature term does not distil
tasks that `kd_tasks` excluded), then `loss += feat_weight · feat`.

---

## 8. PCA-16 — the findings, and exactly how they drive the distillation

**What `e_D` is.** `e_D` = the **PCA-16 projection of the teacher's `latent_pre`**, taken
over a **768-dim** descriptor (GAP + GMP over the 384 channels), retaining **76.8%** of
variance. It is the *compact degradation code* the whole distillation design rests on.

### The evidence chain (`teacher-experiments/`, indexed in `AdaIR_Testing_Report.md`)

| test | question | finding |
|---|---|---|
| **TEST02** | are internal representations degradation-discriminative? | yes, up to ~100% — but confounded with dataset identity |
| **TEST03** | does it survive a same-scene control? | yes — 66.7%→100%→37.0% across stages; genuine, not a dataset artifact |
| **TEST05** | which representation, and how compact? | degradation-specificity concentrates in a **channel subset**; individual channels reach 4.7–4.8 degradation/scene ratio — **first evidence a compact projection, not the full tensor, carries the signal** |
| **TEST05.5** | is the signal frequency-dependent? (14-phase adversarial audit) | degradation-probe accuracy, **PCA-16 accuracy**, and output quality are **statistically indistinguishable across 4 teacher frequency variants** — evidence *against* the frequency-causal hypothesis. Also found and corrected a **PCA leakage risk**: leakage-safe **99.67%** vs 99.7% original (the original was not inflated) |
| **TEST19** | does PCA-16(`latent_pre`) separate the SAME image by degradation, or is it dominated by content? | **it separates by degradation** — see below |

### TEST19 — the decisive result (`teacher-experiments/test19/report.md`)

Data: TEST05's cached `latent_pre.npz`, 100 real scenes × {Rain, Haze, Noise} = 300 rows,
each scene's three variants sharing identical content.

| check | result |
|---|---:|
| same-scene, **different**-degradation mean distance | 34.469 |
| different-scene, **same**-degradation mean distance | 19.928 |
| **ratio** | **1.73×** |
| points closer to their same-scene twin than to a same-degradation point | 19/300 (**6.3%**) |
| **leave-scene-out** classification (GroupKFold by scene, kNN k=5) | **99.0% ± 1.3%** (chance 33.3%) |

The same photo degraded three ways lands **1.73× farther apart** in the compact code than
two different photos sharing a degradation. 93.7% of points have a closer
same-degradation neighbour than their own same-scene counterpart. And it generalises to
scenes never seen with any of their variants in training — **not a per-scene shortcut**.

> **TEST19's own stated consequence:** *"direct, positive supporting evidence that `e_D`
> (the compact `latent_pre` projection being distilled into the student's `middle_blks`)
> carries robust, generalizable degradation information rather than incidental
> image-specific structure."*

### How this drives B0V3-KD-FEAT

1. TEST05 → a **compact projection** carries the degradation signal.
2. TEST05.5 → that projection is **leakage-safe (99.67%)** and **not frequency-dependent**
   — so the student needs no FFT to inherit it.
3. TEST19 → the code separates by **degradation, not content**, and generalises across scenes.
4. ⇒ Therefore the distillation target is **`latent_pre`** (the tensor `e_D` is computed
   from), aligned into the student's **`middle_blks`** — which is exactly what
   `feat_weight: 0.01` implements.

### ⚠️ An important precision: PCA-16 is the *evidence*, not the *loss*

**B0V3-KD-FEAT does not distil the 16-dim code itself.** The implemented loss is an **L1
on the full 384-channel `latent_pre`** through `FeatureAdapter`. PCA-16 is the
**diagnostic that justified choosing `latent_pre` as the target** and the instrument used
to audit it. Distilling `e_D` directly was considered and deliberately deferred:
`src/models/degradation_head.py` records it as *"the other design … distill the teacher's
continuous PCA-16 `e_D` code instead of a discrete ground-truth label"*, chosen against
because ground-truth-label conditioning isolates the variable more cleanly, and
*"kd_feat's existing `latent_pre` loss already covers that"*. **The `DegradationHead` is
not active in this arm** (zero `degradation` keys in its config).

### S0.3 — the same instrument turned on the *student* (`reports/reparam_gate/s0_3_pca_dims.md`)

**Question:** would a *wider* post-decoder representation beat PCA-16? **Answer: no —
KILL, keep PCA-16.**

Method: GAP over `middle_blks` + 4 decoder stages of B0V3-KD-FEAT @81k; **5-fold
leave-scene-out**; **PCA and scaler fitted on the train fold only** (fitting on everything
leaks, and the leak grows with dimension — the exact axis under test); multinomial
logistic probe, 3-way, chance 33.3%; 400 scenes → 1,200 samples.

Accuracy vs PCA dimension (%):

| source | dim | 2 | 4 | 8 | **16** | 32 | 64 | 128 | full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| middle | 256 | 95.92 | 97.58 | 98.25 | **98.50** | 99.08 | 99.42 | 99.67 | 99.58 |
| dec0 | 128 | 89.00 | 91.92 | 97.33 | **98.58** | 98.92 | 99.25 | 99.25 | 99.25 |
| dec1 | 64 | 98.67 | 98.67 | 98.83 | **99.17** | 99.25 | 99.42 | — | 99.42 |
| dec2 | 32 | 97.08 | 97.67 | 98.08 | **98.92** | 99.17 | — | — | 99.17 |
| dec3 | 16 | 96.67 | 96.42 | 97.83 | **98.58** | — | — | — | 98.58 |
| **concat** | 496 | **99.67** | 99.67 | 99.75 | **99.67** | 99.75 | 99.58 | 99.75 | 99.67 |

Gain over 16 dims: middle +1.17 pp, dec0 +0.67, dec1 +0.25, dec2 +0.25, dec3 +0.00,
concat +0.08. **Fold sd is 0.3–1.9 pp, so all but possibly `middle` are inside fold noise.**
`concat` reaches 99.67% at **two** dimensions.

**Controls, both clean:** clean images labelled as if degraded → **33.33% (sd 0.00)**,
i.e. *exactly* chance; shuffled labels → 35.25%. A sanity gate ran first — the loaded
model must actually restore (**+11.50 dB** on denoise) — so garbage features could not
have produced a plausible-looking number.

**Consequence:** 16 dimensions already saturate. Any premise of the form *"a richer
degradation representation replacing PCA-16"* has no headroom to exploit.

---

## 9. The KD record — honest summary

Feature/latent KD has a **mixed and largely negative** history in this project:

- **TEST07-B** (50 epochs, 3 seeds, scene-disjoint): **NO-GO for simple KD.** The student
  matched the teacher's representation almost perfectly (**cosine ≈ 0.99, probe ≈ 96.2%**)
  yet restoration was **worse** — **−0.79 dB** mean, negative in all 3 seeds. Non-obvious
  exception: **noise favoured KD (+1.24 dB)** while rain/haze favoured the baseline.
- Reproduced with **both** teachers: −0.79 dB (released) and −0.64 dB (frequency-fixed).
- This is precisely why **B0V3 is deliberately GT-only** (`design.md` §6) — including a KD
  term would confound an architecture result with a distillation term that had not worked.
- In this repo's own later measurement the per-task KD effect was
  **dehaze +0.577 / denoise +0.144 / derain −0.388** — the same shape as TEST07-B's
  "noise likes KD, rain doesn't".
- **2026-09-03 update:** `DERAIN-ONLY-KD` (single-task, 90k) settled the sign question —
  KD on derain **in isolation** is **+0.047 dB, inside the 0.108–0.192 floor = neutral**.
  The −0.388 penalty is therefore a **multi-task competition effect**, not intrinsic to KD.

---

## 10. Report index — every supporting file

**In `fyp-adair-distill/`:**

- `reports/student_v3/design.md` — module justification (primary source for §4–6)
- `reports/kd_feature/plan.md` — feature-KD design, shape mismatch, adapter plan
- `reports/kd_feature_multitask/cond_regression.md` — the per-task gaps that motivated the operators
- `reports/kd_feature_multitask/plan.md`, `plan_v2_decoder_film.md`, `plan_cached_teacher.md`
- `reports/reparam_gate/s0_3_pca_dims.md` + `s0_3_pca_dims.json` + `s0_3_console.txt` — PCA-16 on the student
- `reports/clean_eval_rescore.json` — the authoritative leak-free numbers
- `reports/teacher_all_tasks_eval_20260903.log` — fresh teacher reference
- `reports/student_arch/findings.md`, `reports/student_approach/report.md` (+ `.pdf`)
- `reports/findings.md` — F1 (normalisation dominates NPU latency), F7 (export gate)
- `reports/export_smoke_test.md`, `reports/eval_conventions.md`, `reports/checkpoint_audit.md`
- `scripts/smoke_student_v3.py` (identity gate), `scripts/pca_dim_probe.py` (S0.3),
  `scripts/probe_mdta.py`, `scripts/eval_teacher_all_tasks.py`

**In `/home/minura/teacher-experiments/`:**

- `AdaIR_Testing_Report.md` — master index, TEST01–17
- `test05/` — compact representation discovery (`results/feature_analysis/latent_pre.npz`)
- `test05_5/` — adversarial audit; PCA leakage correction (99.67% leakage-safe)
- `test19/report.md` + `scripts/same_image_pca16.py` + `results/` — the same-image PCA-16 separation test
- `test07_b/` — the KD NO-GO (−0.79 dB, 3 seeds)
- `test01/`, `test18/`, `test20/` — the frequency-mask degeneracy chain
- `test15/`–`test17/` — NPU / hardware thread
- `embeddings.npz`, `manifest.csv`
