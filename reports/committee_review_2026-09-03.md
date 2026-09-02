# Examining-Committee Review — StudentV3 / AdaIR Distillation FYP
### Senior-professor synthesis, 2026-09-03. Seven independent reviewers, audited against the file record.

## Overall verdict

**Completable and defensible — but only as a systems + measurement-methodology thesis, not as the architecture paper the title implies, and only if the actual candidate model is finally trained and measured on the NPU.** Six of seven reviewers converged independently on this; the seventh (negatives) found the negative-results portfolio is a genuine *strength*, not a liability.

The project has spent its effort discovering, rigorously, what does **not** work — and has never assembled or measured the one artifact it is named after.

## The number that was challenged, and the ruling

Reviewer 3 reported the flagship **+1.864 dB dilution** result failed re-derivation (→ +1.051). **This was verified false by direct re-score:** `b0v3` seed-0 @69k on clean rain100L = **35.243** (claim 35.238), epoch-matched dilution **+1.859**. The number is sound. R3's error was a mixed-regime comparison forced by an under-provisioned bundle (leaked histories, no clean re-scores). **Ruling: +1.864 stands.** But R3 surfaced a real, if minor, reproducibility gap — that clean baseline (35.238) lives only in an ad-hoc re-score, not in any committed history/JSON, so it is not trivially auditable. Fix by committing the clean re-scores.

## What the thesis actually is (defensible, verified)

1. **F7 — the teacher is *categorically* undeployable**, not merely slow. 5 real export attempts (2 exporters × 3 opsets), `aten::fft_fft2` + data-dependent slicing isolated independently. This is the project's premise and it is empirically proven.
2. **F1 — on real Snapdragon INT8, normalization dominates latency (62% of cycles vs 3.4% for all convolution).** The single strongest result: correlational (r=0.87 vs GMACs r=0.66), a matched-pair control (38% latency gap at identical MACs), *and* a controlled intervention (2.510→1.572 ms). Credible partly because it sits beside a documented negative (F4) and a self-caught misreading (F3).
3. **Dilution is real (+1.864 dB, verified).** Single-task derain recovers most of the teacher gap — but it is **not deployable as an all-in-one model**, and DERAIN-W50 proved the benefit **does not interpolate** (50% share recovers 2.7%).
4. **An exemplary negative-results + methodology record:** unlimited-data distillation closed by held-out pre-registration; the withdrawal-with-mechanism of the "generalises off-distribution" claim (traced to one compositing line); S0.5/DERAIN-W50 clean negatives; a 14-instance measurement-failure catalogue.

## What the thesis is NOT (the gaps that must close)

- **StudentV3 (7.45M, the named contribution) has never been trained.** `student_v3_design.md §7`: "Not yet trained." S3.3 `[!] ABANDONED`. Every Phase-4 stage `[ ]`.
- **The flagship 2.885 ms / 39× latency belongs to `w16_sidd`** — a superseded 7.37M NAFNet proxy, not StudentV3. **S4.4 (real NPU latency of the actual model) is unmeasured.**
- **INT8 accuracy is measured nowhere.** The deployability claim has no quality number for any deployed model.
- **Capacity is dead** (S1.1 turns over at ~16M; w32 at 29.46M — larger than the teacher — is net worse). The spatial-frequency route is an oracle bound on radial geometry only (S3.4), not a reachable predictor.

## The three sharpest examiner attacks, and whether there's an answer

| Attack | Answer in the record? |
|---|---|
| "Where is the deployed model's quality / real latency?" | **No.** Genuinely open. S4.1 + S4.4 must be run. |
| "Isn't the spatial-frequency-mining novelty pre-empted (SFNet/FSNet) and self-refuted (S0.4g: −0.001 dB)?" | **Yes, self-refuted** — must reframe around the operator budget, not the domain. |
| "All your rain is synthetic — where is 'real-world' evidence?" | **None exists.** Rain100L is itself rendered. Drop all "real-world / off-distribution" language; scope every derain claim to the benchmark. |

## Statistical & reproducibility standing

- **Floors are screening-grade, not confirmatory.** The reproducibility floor rests on one accidental n=5 pair; present all bands as approximate screens (as the source docs already do), never as inferential statistics.
- **Half-applied determinism is the highest reproducibility threat** — `cudnn.deterministic` set, `use_deterministic_algorithms`/`CUBLAS_WORKSPACE_CONFIG` not. Same-seed runs diverge ~0.11 dB; every sub-0.2 dB delta is untrustworthy without the deterministic pair.
- **Integrity cleanup (all zero-GPU):** patch the dead `run_s33.sh` comment citing the withdrawn −1.335 phantom; flag/withdraw the leaked-set JSONs in `reports/`; fix `trainer.py:958` best.pth selection for single-task arms; commit the clean re-scores that back +1.864.

## The forward plan (ranked, and the exploration stops here)

1. **FREEZE the S4.1 config today:** w16 StudentV3, GT-only (KD decision pending the DERAIN-ONLY-KD read-out), **no S3.3 block** (never converged), band-gate only if S3.4-radial lands cleanly — else drop. One decision, made now.
2. **Train S4.1, single seed** on devon (now free). ~1 GPU-day.
3. **S4.4 — export that exact checkpoint to AI Hub, FP32 + INT8, Samsung S24.** The harness exists (12+ prior jobs); marginal cost is minutes. **Do it the moment the checkpoint exists — do not gate behind S4.2/S4.3.** This closes the thesis's one unmeasured headline.
4. **S4.2 — two more seeds** of the frozen config → PSNR becomes reportable, not single-seed.
5. **S4.3 — composite/unseen eval** (mostly CPU once a model exists).

**Drop as sunk cost:** S1.1 rescue, S3.3 in original form, DERAIN-W50 follow-ups, reconciling the dilution win into an all-in-one model, S3.4 oriented perfectionism.

## Risk register

1. **S4.4 never measured** (highest) → export the moment a checkpoint exists, don't wait.
2. **GPU contention** (qbits blocked by a collaborator's vLLM) → serialise S4.1→S4.2 on devon; treat qbits as bonus.
3. **Scope creep** → hard-freeze the S4.1 architecture this week regardless of whether S2.x/S3.x resolve.

## The single next action

**Freeze the S4.1 config and launch the full-model run on devon (now idle).** In parallel, zero-GPU: run the integrity-cleanup checklist. That is the whole remaining thesis: assemble one model, train it, measure it on the phone.

## The thesis's strongest sentence, if reframed honestly

> *AdaIR's teacher cannot be exported to a mobile NPU at all — not slowly, at all — and once a purely-convolutional student is measured on real Snapdragon INT8 hardware, it is normalization, not convolution, that dominates latency, inverting the intuition that motivated compressing the architecture in the first place.*
