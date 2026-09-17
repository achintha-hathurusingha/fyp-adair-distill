# PAFB — export legalisation

**LEGALISER agent, 2026-09-17.** Scripts and raw JSON: `scripts/pafb_legal/`.
Edited: `src/models/pafb.py` only. `src/models/spatial_lowpass/` is **untouched**
(md5 of every vendored body still equals upstream's, checked after the edit).

---

## VERDICT

1. **The gate now returns CONDITIONAL, not FAIL**, in both modes. New op types
   went **7 → 2** (`AveragePool`, `Resize`, both SUPPORTED); `Softmax`,
   `ReduceMax`, `Equal`, `Expand`, `Where` are all gone.
2. **Two of the three substitutions are BITWISE EXACT** on real decoder
   features — max|diff| **0.0**, not "small". Only the softmax replacement
   changes the function.
3. **The softmax replacement is small where the model currently lives and large
   where a trained head would go**: 0.0045 max abs (1.4e-4 rel RMS) on the block
   output now, but at ±5 selector logits it reaches a different filter
   (σ_eff 50.5 vs 60.0 on the global branch). Expressiveness is unchanged; the
   parameterisation is not.
4. Invariants hold: weights sum to 1 to **5.96e-8**, DC gain **1.0 ± 1.2e-7**,
   identity at init **0.0**, mode separation still **bitwise 0.0**, parameter
   count **unchanged** (16,781,505 both).
5. **Safe to train? Not yet, and not because of legality.** The cutoff head at
   dec3 has only **3** unbiased hidden ReLU units and dies completely on
   **2 of 12 seeds** — that is the reported zero gradient, and it is structural,
   not underflow. Separately, its fp32 gradient is below the **fp16 subnormal
   floor on 12 of 12 seeds** at `para1_init=1e-3`, and the arm runs `amp: true`.
6. CONDITIONAL is also the ceiling: `AveragePool`/`Resize` cannot be removed
   without deleting the pooled ladder, and the gate's contract requires a real
   AI Hub INT8 job before training either way.

---

## 1. The gate, before and after

Real gate, not a reimplementation:

```
python scripts/block_export_gate.py --name pafb_scalar_AFTER \
  --set 'pafb_stages=[dec1,dec2,dec3]' --set 'pafb_spatial=false' \
  --set 'pafb_para1_init=1.0e-3' \
  --set 'pafb_feat_sizes={dec1: 32, dec2: 64, dec3: 128}' \
  --no-merge-selftest --verify-baseline-hist
```

Baseline histogram re-verified against a fresh export in the same run:
`/tmp/base_w24_hist.json vs fresh export: MATCH`. Baseline 16,632,387 params,
9.3275 G MACs, 28 op types, 2645 nodes.

| | BEFORE (scalar) | AFTER (scalar) | AFTER (spatial) |
|---|---|---|---|
| verdict | **FAIL** | **CONDITIONAL** | **CONDITIONAL** |
| fails | FORBIDDEN_OP, UNKNOWN_OP | — | — |
| op types | 35 | **30** | **30** |
| nodes | 3653 | **3554** | **3554** |
| NEW op types | AveragePool, **Equal**, **Expand**, **ReduceMax**, Resize, **Softmax**, **Where** | AveragePool, Resize | AveragePool, Resize |
| n FORBIDDEN / UNKNOWN | 1 / 4 | **0 / 0** | **0 / 0** |
| value-dependent shapes | 0 new | 0 new | 0 new |
| leaked train-only params | none | none | none |
| params | 16,781,505 (+0.8966%) | 16,781,505 (+0.8966%) | 16,781,505 (+0.8966%) |
| MACs @256² | 10.7855 G (+15.63%) | 10.7855 G (+15.63%) | 10.8024 G (+15.81%) |

**Full op-type diff** (counts; only ops that differ from the baseline in either
direction, plus the five that were the problem):

| op | baseline | BEFORE | AFTER | note |
|---|---:|---:|---:|---|
| **Softmax** | 0 | **3** | **0** | FORBIDDEN → gone |
| **ReduceMax** | 0 | **6** | **0** | UNKNOWN → gone |
| **Equal** | 0 | **3** | **0** | UNKNOWN → gone |
| **Expand** | 0 | **3** | **0** | UNKNOWN → gone |
| **Where** | 0 | **3** | **0** | UNKNOWN → gone |
| AveragePool | 0 | 12 | 12 | SUPPORTED, unavoidable |
| Resize | 0 | 15 | 15 | SUPPORTED, unavoidable |
| MaxPool | 1 | 1 | **7** | +6 = the exact re-lowering, 2/site |
| Div | 136 | 136 | **160** | +24 = the normalise-by-sum, 8/site |
| Clip | 24 | 24 | **27** | +3 = the sigmoid floor |
| Split | 1 | 1 | **4** | +3 = the static 8-way split |
| Sigmoid | 2 | 8 | **11** | +3 = the blend nonlinearity |
| Slice | 147 | 213 | **189** | −24 vs BEFORE (Split replaced 8 slices/site) |
| Concat | 6 | 72 | 69 | the diagnostic `cat` is dead-code-eliminated |
| ConstantOfShape | 1 | 31 | 28 | −3, the `.expand()` lowering |
| Constant | 643 | 1060 | 958 | |
| Unsqueeze | 4 | 40 | 34 | |
| Reshape | 2 | 59 | 62 | +3, the channel-max view |
| Shape | 73 | 103 | 100 | |
| Add / Mul / Sub / Conv / Relu / Pad / Transpose / Cast / Gather / GlobalAveragePool / ReduceMean | — | — | unchanged vs BEFORE except Add 321→342, Mul 437→434 | |

Remaining CONDITIONAL reasons (all three were already true BEFORE):
`NEW_OP_TYPES:AveragePool,Resize`, `INT8_CAUTION_GROWTH:Div+24,ReduceMean+3,Slice+42`,
`MAC_BUDGET>8.0%`.

> **On the MAC number.** +15.63% at the gate's 256² export, against the
> verifier's +4.55%. Not a contradiction and not caused by anything here: the
> gate exports at 256² while the arm's `pafb_feat_sizes` are the 128²-patch
> sizes, so each site runs at 2× the linear resolution the config names. The
> figure is identical before and after my edits. It is still over the gate's 8%
> budget and is an independent CONDITIONAL that the coordinator owns.

---

## 2. Substitution 1 — `Equal` / `Expand` / `Where`: EXACT

`PoolingBranchLowPass.forward` ended with
`F.adaptive_avg_pool2d(x, 1).expand(-1, -1, h, w)`. With `h, w` traced off the
tensor that lowers to `Shape → ConstantOfShape → Equal → Where → Expand` —
precisely the pattern `src/models/student_v3.py:82-93` already records as
unsupported. `_LegalPoolingBank` deletes the `.expand()` and leaves the global
branch at `(B, C, 1, 1)`; it broadcasts into the blend's `Mul`/`Add` for free.

Guard added: the bank must emit at least one full-resolution branch before the
global one, so the accumulator is `(B, C, H, W)` when the `(B, C, 1, 1)` term
arrives. Upstream always does (identity branch first); it is now asserted rather
than assumed.

| measured on | max abs diff | rel RMS |
|---|---:|---:|
| block output, para1=1.0, dec1/dec2/dec3 real features | **0.0** | **0.0** |
| gated low band / high band | **0.0** | **0.0** |
| blend weights | **0.0** | — |
| per-branch transfer function H(f), all 8 branches | **0.0** | — |

**Behaviour change: none.** 3 illegal op types removed for nothing.

---

## 3. Substitution 2 — `ReduceMax`: EXACT, and NOT the mean-only precedent

The brief pointed at `src/models/separable_band_gate.py:49`, which dropped the
max branch in favour of mean-only. I did not do that, because a strictly better
option exists and it costs nothing:

* `ChannelGate`'s `x.amax(dim=(-2,-1))` is a global maximum over a **static**
  spatial extent → `F.max_pool2d(x, (H, W))` → ONNX **`MaxPool`**.
* `SpatialGate`'s `x.max(dim=1)` is a maximum over a **static** channel extent →
  view `(B,C,H,W)` as `(B,1,C,H·W)` and pool a `(C,1)` window → **`MaxPool`**.

`MaxPool` is in the curated ALLOWED table **and already in the baseline graph**
(1 node). Upstream's own comment explains it avoided `adaptive_max_pool2d`
because that exports as `GlobalMaxPool`; a static-kernel `max_pool2d` does not.

> **One trap, hit and fixed.** The first version wrote `kernel_size=(c, 1)` with
> `c = x.shape[1]`. Under `torch.jit.trace` that stays a traced Long and the
> export dies outright — `SymbolicValueError … prim::ListConstruct … not
> constant. Please try to make things (e.g. kernel sizes) static`. Every extent
> is now forced through `int()`. Recorded because it fails loudly at export, not
> quietly at runtime, but only once inside the full model.

| `gate_reduce` | out max abs (dec1, para1=1) | out rel RMS | gated low rel RMS | verdict |
|---|---:|---:|---:|---|
| **`"maxpool"` (default)** | **0.0** | **0.0** | **0.0** | exact |
| `"mean"` (the SBG precedent) | 0.1162 | 0.00969 | **0.1418** | approximation |

The mean-only variant is kept (`gate_reduce="mean"`) but is **not** the default,
and the numbers say why: dropping the channel/spatial max changes the **gated
low band by 14.2% relative RMS** at dec1 and the block output by ~1%. Parameter
count is preserved either way (the channel max is replaced by a second copy of
the channel mean so `Conv2d(2,1,7)` keeps its shape; `ChannelGate` becomes
`sigmoid(2·mlp(avg))`).

A second, unplanned argument against mean-only: in a 12-configuration smoke test
it was the **only** setting that produced dead parameters —
`channel_gate.mlp.{0,2}.weight` with zero gradient — because feeding the *same*
descriptor down both MLP branches doubles the chance its 3-unit ReLU is dead.
`maxpool` feeds two different descriptors and did not.

**Behaviour change: none, at the default.** 1 illegal op type removed for
nothing.

---

## 4. Substitution 3 — `Softmax` → `signorm`: THIS ONE CHANGES THE FUNCTION

`weight_norm="signorm"`, now the default:

```
w = clip(sigmoid(logits), min=1e-4)        # Sigmoid (2 in baseline) + Clip (24)
parts = split(w, 1, dim=1)                 # Split (1 in baseline), static 8-way
total = parts[0] + ... + parts[7]          # 7 Add
w_k = parts[k] / total                     # 8 Div (136 in baseline)
```

**Zero new op types.** The `Clip` floor exists so the denominator cannot be zero
in fp16 (`sigmoid` flushes below ≈ −12 there); it is applied *before* the sum, so
sum-to-1 stays exact.

### What is preserved

| property | required | measured |
|---|---|---|
| weights sum to 1 | <1e-5 | **5.96e-8** (scalar), 2.38e-7 (spatial) |
| DC gain of the composite low-pass | <1e-5 | **1.0 ± 1.2e-7**, every case |
| every weight positive | — | min 1.25e-5 (the clip floor) |
| `low + high == feat` | — | 2.38e-7 |
| per-branch transfer functions | unchanged | **0.0** (the bank is untouched) |
| identity at `para1=0` | 0.0 | **0.0** at all three sites |
| **reachable set of blend vectors** | — | **identical**. For any target `w`, `l_k = logit(t·w_k)` with `t = 0.5/max(w)` reproduces it; over 512 Dirichlet(0.4) targets the max reconstruction error is **2.5e-4**. signorm can express every blend softmax can. |

### What is NOT preserved

**Shift-invariance.** Softmax is invariant to adding a constant to all logits;
signorm is not.

| logit shift | softmax Δw | signorm Δw |
|---|---:|---:|
| +1.0 | 1.19e-7 | **0.0838** |
| +3.0 | 1.79e-7 | **0.1647** |

**Peakedness at a given logit scale.** Same logits, 4096 draws:

| logit sd | softmax entropy (bits) | signorm entropy | softmax max w | signorm max w | mean total variation |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 2.994 | 2.998 | 0.144 | 0.134 | 0.019 |
| 1.0 | 2.484 | 2.875 | 0.362 | 0.200 | 0.200 |
| 3.0 | 1.235 | 2.522 | 0.683 | 0.255 | 0.462 |
| 10.0 | 0.352 | 2.134 | 0.903 | 0.284 | 0.634 |

Read that as: **signorm needs the head to push the losing logits strongly
negative, not merely lower.** Softmax concentrates on *relative* logit
differences; signorm concentrates only on *absolute* sign and magnitude. Eight
iid logits at sd 10 leave ~3.5 of them saturated at sigmoid ≈ 1, so the blend
stays spread.

### Effect on the actual filter

Per-branch effective σ (white-noise transfer fit, 24 draws at 128², full-plane
Gaussian fit) — **unchanged by all three substitutions**, max |ΔH| = 0.0:

| branch | 0 id | 1 fine | 2 fine | 3 pool2 | 4 pool4 | 5 pool8 | 6 pool16 | 7 global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| σ | 0.001 | 0.772 | 1.041 | 1.923 | 4.085 | 8.079 | 15.293 | 60* |
| f₆dB | — | 0.250 | 0.182 | 0.099 | 0.047 | 0.025 | 0.016 | 0.008 |
| DC gain | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

\* the global branch is a frequency-domain delta; 60 is the fit's upper bound,
not a σ.

**Composite** effective σ, softmax vs signorm on the same logits:

| logits | softmax σ_eff | signorm σ_eff | Δ | max abs ΔH(f) |
|---|---:|---:|---:|---:|
| sd 0.10 — *what the trained baseline's features actually produce* | 1.196 | 1.225 | **+0.029** | 0.006 |
| sd 1.0 | 1.426 | 1.496 | +0.070 | 0.080 |
| sd 3.0 | 0.522 | 0.792 | **+0.270** | 0.184 |
| sd 10.0 | 1.903 | 1.481 | **−0.422** | 0.273 |

Reachable σ_eff by a one-branch selector at ±amplitude:

| amp | softmax range | signorm range |
|---|---|---|
| ±2 | 0.163 … **41.06** | 0.417 … **3.53** |
| ±5 | 0.008 … **60** | 0.100 … **50.50** |
| ±10 | 0.001 … 60 | 0.012 … 60 |

**Plain statement of what changed.** The block can still reach every filter it
could before, but it needs roughly **2–2.5× larger logits** to get to the sharp
end of the range. At ±2 logits softmax already reaches σ_eff 41 while signorm
caps at 3.5. If the trained head settles at small logits — and the baseline's
features currently give logit sd **0.004–0.13** — the two are nearly the same
function; if it learns to select hard, signorm will need a larger-magnitude head
to do it. That is a real change in the optimisation landscape, not only in the
output.

### Measured difference on real decoder features

Trained S11-W24-KD checkpoint, 9 real images (3 rain100L, 3 bsd68, 3 sots_clean)
at 128², features hooked at the PAFB input of each site. All variants built from
a bitwise-identical `state_dict` (`state_dict_maxdiff = 0.0`).

`signorm + maxpool` (the shipped default) vs the original block:

| site | dim | out max abs (para1=1) | out rel RMS | out rel max | gated low rel RMS | weights max abs Δ | out max abs at **para1=1e-3** |
|---|---:|---:|---:|---:|---:|---:|---:|
| dec1 | 96 | 0.00450 | 1.37e-4 | 7.50e-3 | 5.86e-3 | 0.0170 | 4.53e-6 |
| dec2 | 48 | 0.00210 | 1.23e-4 | 6.85e-3 | 5.96e-3 | 0.0214 | 2.10e-6 |
| dec3 | 24 | 1.02e-4 | 8.9e-5 | 7.5e-3 | 3.0e-4 | 7.79e-4 | 5.96e-8 |

The blend weights the real head emits are near-uniform in both norms
(softmax 0.109–0.138, signorm 0.116–0.131 at dec2), total variation 0.0007–0.020.

`mean` instead of `maxpool` costs **~25× more** than the softmax substitution on
the block output (0.1162 vs 0.0045 max abs at dec1), which is the whole argument
for keeping `maxpool`.

---

## 5. Mode separation re-check — at `para1=1.0`, not at the default

The verifier's trap, avoided: at `para1_init=0.0` the block is an exact identity
and every mode comparison passes vacuously. Everything below is at **para1=1.0**.
(One further detail the verifier's script has and my first run did not: `proj`
must be switched to replicate padding before the constant-cutoff test, or a
spatially constant `ref` is not constant after a zero-padded 3×3 conv and the
modes legitimately differ at the border. My first run reported 4.3e-4 for
exactly that reason; with the padding fixed it is 0.0.)

| test | signorm+maxpool | softmax+maxpool | signorm+mean | ORIGINAL |
|---|---:|---:|---:|---:|
| random input, modes DIFFER (max abs) | 2.43e-3 | 5.63e-3 | 2.90e-4 | 5.63e-3 |
| …relative RMS | 1.15e-4 | 2.59e-4 | 1.03e-5 | 2.59e-4 |
| flip `pafb_spatial` on the spatial instance → scalar | **0.0** | **0.0** | **0.0** | — |
| **constant cutoff map → modes AGREE** | **0.0** | **0.0** | **0.0** | **0.0** |
| spatial weight-map spatial std under a constant map | **0.0** | **0.0** | **0.0** | — |
| zero input → modes agree | **0.0** | **0.0** | **0.0** | — |
| `low + high − feat` (raw bands) | 2.38e-7 | 2.38e-7 | 2.38e-7 | — |
| param count scalar / spatial | 9074 / 9074 | 9074 / 9074 | 9074 / 9074 | 9074 |
| identity at para1=0 | **0.0** | — | — | — |

**The one-variable property survives intact.** Note that signorm halves the raw
size of the mode difference (2.43e-3 vs 5.63e-3) — consistent with it being a
flatter map of the same logits — so the two arms start even closer together than
the verifier measured. Given the pre-registered bar and a single-draw SE of
0.284 dB, that is a risk for the experiment, not for the legality.

---

## 6. The two zero-gradient parameters at dec3 — SOLVED, and it is not underflow

The reported symptom: with PAFB at dec1/dec2/dec3 and `para1_init=1e-3`, exactly
`pafb.dec3.block.mining.rate.0.weight` and `.2.weight` come back with zero
gradient.

Three hypotheses were tested. **H3 is the answer.**

**H1 — disconnected? No.** `torch.autograd.grad(..., allow_unused=True)` returns
a tensor, not `None`, for all six rate parameters at all three sites. The graph
is connected.

**H2 — fp32 underflow? No.** float64 gives the *same* magnitudes (dec3
7.85e-11 vs fp32 7.73e-11); scaling the loss by 1e12 scales the grads by exactly
1e12; halving/×10-ing `para1_init` scales them exactly linearly
(1e-3 → 7.7e-11, 1e-2 → 7.7e-10, 0.1 → 7.7e-9, 1.0 → 8.6e-8). Nothing is being
lost to fp32 dynamic range. These gradients are simply small.

**H3 — dead ReLU. Yes.** `mining.rate` is
`Conv2d(dim, hidden, 1, bias=False) → ReLU → Conv2d(hidden, L, 1, bias=False)`
with `hidden = max(1, dim // reduction)` and **no bias anywhere on the path**
(`mining.proj` is also `bias=False`). Hidden units per site: dec1 (dim 96) → 12,
dec2 (dim 48) → 6, **dec3 (dim 24) → 3**. If all hidden pre-activations are ≤ 0
for every sample, the ReLU output is identically zero, so `rate.2`'s gradient
(`dL/dlogits ⊗ hidden = 0`) and `rate.0`'s gradient (blocked by the ReLU) are
**exactly zero, in any precision, and there is no bias term that can move the
unit back**.

12 seeds, real images, full StudentV3, `para1_init=1e-3`:

| | dec1 (12 units) | dec2 (6 units) | dec3 (**3 units**) |
|---|---:|---:|---:|
| seeds with ALL hidden units dead, random init | 0/12 | 0/12 | **2/12** |
| seeds with grad EXACTLY 0.0 | 0/12 | 0/12 | **2/12** |
| same, with the trained backbone loaded | 0/12 | 0/12 | **1/12** |

The correspondence is **1:1 at every site and every seed**: grad is exactly zero
if and only if all hidden units are dead. Seeds 1 and 8 (random init) and seed 6
(trained backbone) reproduce the reported symptom precisely — two parameters,
dec3 only, exactly 0.0.

**It is not strictly permanent.** `mining.proj` still receives gradient through
the branch bank, so the descriptor keeps moving and the frozen `rate.0` filter
can eventually see a positive pre-activation. But nothing guarantees it, it can
take arbitrarily long, and while it lasts `logits ≡ 0` → the blend is a **fixed
uniform average of all 8 branches**. The block still filters; the *adaptive
cutoff*, which is the entire point of the arm, is inert.

**A second, independent problem: fp16.** The arm runs `amp: true`. On
**12 of 12 seeds at all three sites**, the fp32 rate gradient is below fp16's
smallest positive subnormal (5.96e-8): typical values are 1e-12 … 1e-9. With a
GradScaler at 2^16 a 1e-12 gradient becomes 6.5e-8 — one or two bits of
subnormal. So even on a seed with a live ReLU, the cutoff head's gradient is at
or below the representable floor of the backward pass.

### What would fix it — NOT changed here, the recipe is the coordinator's

Ordered by how little they disturb the comparison:

1. **Widen the head at dec3.** `hidden = max(4, dim // reduction)` instead of
   `max(1, ...)` takes dec3 from 3 units to 4 and roughly squares the survival
   odds. Costs 24 params per site. **Cheapest real fix.**
2. **Give `rate` a bias** (`bias=True` on both convs). A dead unit can then
   recover on its own. +hidden+L params per site; `Conv` with bias is already
   everywhere in the graph, so no gate impact.
3. **Reject-and-reseed at construction**: build, check `rate[0](GAP(proj(x)))`
   has at least one positive unit on a calibration batch, re-draw if not. Zero
   params, zero op changes, but adds data dependence to construction.
4. **Raise `para1_init`** to ~0.1. It does *not* fix the dead ReLU (the zero is
   structural) but it lifts the live-seed gradients by 100×, clear of the fp16
   floor. It also makes the block less of an identity at step 0, which is a
   change to the arm, not a bug fix.
5. Do **not** swap ReLU for LeakyReLU: `LeakyRelu` is in neither curated list and
   would put the gate straight back to FAIL.

I would not launch either arm until (1) or (2) is in, because a seed that draws
the dead head trains a *different block* from a seed that does not — and with
one seed per arm that is indistinguishable from an effect.

---

## 7. What I changed, precisely

`src/models/pafb.py` only. New classes, all replacing a `forward` and **never** a
parameter:

* `_LegalPoolingBank(PoolingBranchLowPass)` — global branch left at `(B,C,1,1)`.
* `_LegalSpatialGate(SpatialGate)` — channel max via reshape + `MaxPool(C,1)`,
  or mean-only under `gate_reduce="mean"`.
* `_LegalChannelGate(ChannelGate)` — spatial amax via full-extent `MaxPool`, or
  the avg branch reused under `gate_reduce="mean"`.
* `blend_weight_list` / `blend_weights` — adds `"signorm"`; `"softmax"` and
  `"expdiv"` kept for measurement.
* `_mining_forward` — consumes the weight list directly (Split, not 8 Slices)
  and concatenates only for the optional `return_bands` dict, which ONNX DCE
  removes.

**New defaults**, and they change what `configs/train/s31_pafb.yaml` and
`s32_pafb_sp.yaml` build, because neither config sets these keys and
`student_v3.py` does not pass them:

| arg | was | now |
|---|---|---|
| `weight_norm` | `"softmax"` | **`"signorm"`** |
| `gate_reduce` | (did not exist) | **`"maxpool"`** |

Parameter count, state_dict keys and shapes, RNG draw order: **unchanged**
(9,074 at dim 48; 16,781,505 for the whole model, identical before and after).

Vendored package: `md5(tail -n +12 <file>)` still equals upstream's md5 for
`adaptive.py`, `pooling_pyramid.py`, `pyramid.py`, `blend.py`. The verifier's AC1
bit-identity result still holds.

---

## 8. WHAT I COULD NOT VERIFY

1. **That the gate's verdict means the block deploys.** CONDITIONAL is not PASS.
   `AveragePool` and `Resize` are "SUPPORTED" by a curated table, and this repo's
   own export audit records two published methods that exported fine and then
   failed the INT8 leg. The real AI Hub INT8 quantize→compile→profile job on
   Galaxy S24 with `qnn_context_binary` is still outstanding, and the gate says
   so explicitly.
2. **That `MaxPool` with a `(C,1)` or `(H,W)` window is efficient — or even
   accepted — on Hexagon.** It is in the ALLOWED table and one node exists in the
   baseline, but a 24×1 or 256×256 pooling window is not the 2×2 the baseline
   uses. If a backend rejects it, `gate_reduce="mean"` is the fallback and its
   cost is quantified in §3.
3. **Anything about training.** No arm was run. Every number here is a forward or
   a single backward on CPU; the GPU was occupied.
4. **fp16/AMP behaviour on device.** The fp16 underflow claim in §6 is an
   arithmetic comparison of measured fp32 gradients against fp16's subnormal
   floor, plus the knowledge that the arm sets `amp: true`. I did not run an
   actual autocast+GradScaler step on CUDA.
5. **The `.expand()` deletion under a bank configuration upstream does not use.**
   It is exact for `use_identity=True` (always, in this repo). With
   `use_identity=False` **and** `fine_blurs=0` **and** `num_pool_levels=0` the
   accumulator would start at `(B,C,1,1)`; `PAFB.__init__` now raises instead.
6. **Whether signorm and softmax converge to the same solution.** I showed the
   reachable set is identical and the current-operating-point difference is
   ~1e-4 relative. I did not and cannot show that the optimiser finds the same
   place. The shift-invariance loss is a genuine change to the landscape.
7. **The MAC overshoot.** +15.6% at 256² exceeds the gate's 8% budget. It is
   unchanged by my edits and I did not try to reduce it.

---

## ADDENDUM — 2026-09-17 22:10, after a second writer edited `pafb.py`

**`src/models/pafb.py` was edited by another session at 20:14**, nine minutes
after this report landed at 20:05. The edit applies §6 recommendations 1 and 2
together: `mining.rate` is rebuilt as `hidden = max(4, dim // reduction)` with
`bias=True` on both convs, output bias zeroed (so `logits == 0` at init, i.e. the
same uniform blend as upstream) and input bias set to +0.1 (so every hidden unit
starts on the live side of the ReLU). Its comment records that bias alone was not
enough — a dead unit blocks its own `rate[0].bias` — which matches the mechanism
in §6.

That change is **not mine**, and two claims above are now stale. Re-measured
against the file as it now stands:

| | as I shipped it (20:05) | current file (20:14) |
|---|---:|---:|
| hidden units dec1 / dec2 / dec3 | 12 / 6 / **3** | 12 / 6 / **4** |
| `rate` bias | none | present |
| PAFB params dec1 / dec2 / dec3 | 113,378 / 28,514 / 7,226 | 113,398 / 28,528 / **7,270** |
| whole model params | 16,781,505 (+0.8966%) | **16,781,583 (+0.8970%)** |
| ONNX nodes | 3554 | 3556 |
| **gate verdict (scalar)** | CONDITIONAL | **CONDITIONAL** |
| NEW op types | AveragePool, Resize | **AveragePool, Resize** |
| seeds with all dec3 hidden units dead, random init | **2/12** | **0/12** |
| …trained backbone | **1/12** | **0/12** |
| seeds with grad exactly 0.0, any site | 2/12 | **0/12** |
| seeds whose fp32 rate grad is below the fp16 subnormal floor | 12/12 | **12/12** |

So: **§7's "parameter count unchanged" no longer holds** — it is +78 parameters
over the three sites, +0.0004 percentage points of budget, and the legality
result is untouched (same two new op types, same CONDITIONAL, same three
CONDITIONAL reasons). **§6's dead-ReLU failure is fixed**; 0/12 seeds dead on
both random init and the trained backbone.

**What is NOT fixed, and I want this on the record:** the fp16 problem in §6 is
unchanged at **12/12 seeds**. Widening the head does nothing for it, because the
gradient is small for a different reason (`para1_init=1e-3` scales it linearly).
At the arm's `amp: true` the cutoff head's gradient is still at or below the
representable floor of the fp16 backward. That is recommendation 4
(`para1_init` ≈ 0.1), and it has not been applied.

Raw output of the re-run: `scripts/pafb_legal/pafblegal_gate_after_coordfix.{txt,json}`;
the dead-ReLU sweep was re-run in place and
`scripts/pafb_legal/pafblegal_deadrelu.json` now holds the post-fix numbers (the
pre-fix numbers are the ones quoted in §6 above).

I did not re-measure §2–§4 (the substitution diffs) against the edited file. The
edit touches only `mining.rate`, which is upstream of all three substitutions and
common to both modes, so it should not move them — but that is reasoning, not a
measurement, and it is listed here rather than assumed silently.
