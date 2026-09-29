# Why we can't reach the top of the table — diagnosis + research program

Written 2026-09-24 (session fyp-96). Companion to RESEARCH_STORY.md. Purpose: stop polishing a
story around modules that don't exist, rigorously diagnose the SOTA gap, and do deep CV research
to invent a genuinely new mechanism. Heavy knowledge/math work → fyp-37; measurements → SSH session.

## 0. The honest gap
- Our best model: **S11-W24-KD = 32.52 clean mean** (16.6M distilled student).
- Our teacher: **AdaIR = 33.32 clean**.
- SOTA (published, dehaze inflated): **ClusIR 34.27, DACG-IR 34.09, DFPIR 33.94** → clean likely ~33.5–33.8.
- **Gap to SOTA ≈ 1.5–1.8 dB published (~1.0–1.3 clean).** We need to explain every tenth of it.

## Part A — Why we can't reach the top (5 causes, each with a falsifiable test)

1. **We build students, not SOTA models.** Distillation structurally caps us at ≈ the teacher
   (33.32); a 16.6M student under a 28M teacher cannot top a board of 25–35M from-scratch models.
   → TEST: train our backbone from scratch at teacher scale (25–30M), GT-only, no KD; measure its
   standalone ceiling vs AdaIR. If it lands ≈ AdaIR, the cap is the backbone, not KD.
2. **No working novel module (zero-for-five).** Frequency mining (inert), oriented bases (regressed),
   FiLM (regressed), DFMG (null), DFC-loss (inert). Every real gain we hold = width + KD, neither a
   contribution. → We have no mechanism that converts extra capacity into dB.
3. **Capacity is NOT the bottleneck; inductive bias is.** w24→w32 (+77% params) = +0.012 dB.
   → TEST: confirm the dB-per-param curve is flat for our backbone but steeper for SOTA backbones
   (SOTA extracts more dB/param → better inductive bias, not more params).
4. **Task interference is unaddressed.** ~2 dB derain lost to 3-task sharing (measured). SOTA uses
   MoE/routing to mitigate; we use a single shared net. → TEST: our interference vs a routed variant.
5. **We lack the mechanisms SOTA actually uses:** MoE/complexity-routing (MoCE-IR, ClusIR),
   degradation-aware frequency/physics modulation that *executes* (DFPIR, ClusIR). Our analogues were
   inert or null. → TEST: ablate what each buys by scoring released SOTA checkpoints per-task on our
   clean harness.

## Part B — Methodological evaluation (proper identification) [fyp-37 designs, SSH runs]

Decompose the gap and ATTRIBUTE it:

    SOTA − ours  =  [SOTA − AdaIR]                (missing mechanism, SOTA side)
                 +  [AdaIR − our_from_scratch@sameparams]   (backbone quality)
                 +  [task interference]           (sharing cost)
                 +  [capacity]                    (≈0, already shown)
                 +  [data]                        (Rain100L saturated; SOTS contaminated)

Rules (the project's own, non-negotiable): matched controls, **multi-seed ≥3**, **clean/
decontaminated eval only**, iteration-matched deltas, pre-registered bars, no single-pair claims,
no undefined quantities. Oracle bounds to compute: per-task specialist ceiling; MoE-oracle-routing
ceiling. **Deliverable:** a quantified attribution table — "X dB is teacher-ceiling, Y is
interference, Z is missing-mechanism, W is data" — so we know which lever actually moves the number.

## Part C — Deep CV research for a genuinely new module (the "something new") [fyp-37 leads]

Grounded in strong CV knowledge + first principles, not incrementing our dead attempts.

**Hard measured inputs the module MUST respect:**
- Restoration headroom is **low / low-mid band** (rain 86%, haze 99% of the *best model's remaining
  error*; high frequencies already solved). → The new module must improve **global, low-frequency**
  modeling — where conv/window-attention are weakest.
- Degradations have distinct spectral signatures (rain/haze low-band, noise broadband).
- Amplitude/phase asymmetry is proven single-task but **unclaimed in all-in-one**.
- SOTA leans on MoE-routing + frequency/physics modulation.
- Forbidden (proven dead here): magnitude-only loss, uniform complex spectral loss (Parseval-
  redundant), fixed oriented dictionaries, explicit degradation classifier+FiLM, raw width.

**First-principles question:** *what inductive bias does all-in-one LOW-FREQUENCY restoration need
that convolution, window-attention, and current frequency modules lack?* Research rigorously and
propose **2–3 novel modules**, each with: the mechanism + math; why it targets the low-band headroom;
why it beats DFC-IR/ClusIR/MoCE specifically; why it is NOT on our failed list; and the killer
ablation that isolates it. Candidate seeds (extend or replace):
  a. Global low-frequency operator (FNO/spectral) engineered to *execute* at 128px train res.
  b. Amplitude/phase-decoupled processing + physics (atmospheric-scattering) low-band operator.
  c. Degradation-adaptive routing by *signal statistic* (spectral signature), not a label — MoE
     that dodges the classifier+FiLM failure.
  d. Cross-domain imports done properly: implicit neural representations, operator learning,
     generative priors as a *regulariser* (not a PSNR-killing sampler), test-time adaptation.

## Division of labor
- **fyp-37 (Opus 5.5, deep CV/math, no SSH):** Part B methodology design + Part C deep CV research
  and module proposals. Web + first-principles.
- **This session (SSH to devon):** run all measurements — from-scratch ceiling, gap decomposition,
  SOTA per-task ablations, oracle bounds — under the project's clean-eval + multi-seed rules.
