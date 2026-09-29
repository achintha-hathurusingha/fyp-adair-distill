# Review of Minura's spatial low-pass work

> Attribution correction (2026-09-22): S11/S31 and the student integration below are Achintha's work, not Minura's five experiments. This earlier review mixed those scopes. The focused five-candidate study and new teacher-mimicry diagnostics are in `/home/minura/FYP/Tests/minura_five_candidates/README.md`. Use that study for the user's requested comparison of Minura's work.

Reviewed 2026-09-22. Scope: `Workspace/Minura/Spatial-Lowpass-Filter`, its local PAFB integration, saved S11/S31 checkpoints, and the completed AdaIR v79 audit. This review does not rerun training or device jobs. It distinguishes stored results from fresh checks and leaves existing code and reports unchanged.

## Verdict

The fixed filter-bank design is a credible way to retain input-dependent low/high feature separation in a static computation graph. The adapted S31 implementation has demonstrated all-NPU execution on v79. However, the measured S31 checkpoint does not improve the current quality/latency tradeoff over S11. The evidence supports a deployable research contribution; it does not yet support making this block the final student's default.

## What the design achieves

The chosen bank contains identity, two full-resolution binomial blur branches, four progressively pooled branches with blur before and after downsampling, and a global-average branch. A learned head predicts mixture coefficients:

`low(x) = sum_k w_k(x) B_k(x)` and `high(x) = x - low(x)`.

The operators and convolution kernels are fixed; the mixture remains input dependent. This is compatible with static graph compilation. Exact reconstruction of the input feature by adding the two bands follows from subtraction; it is not evidence of restoration quality. Cross-band spatial/channel gates and learned fusion perform additional processing.

The standalone project's saved final-bank results report 6.8% mean error against the tested Gaussian targets, 0.9969 low-branch cosine similarity against the matched box split, and 10.8% high-branch leakage. These are useful filter-design measurements, with the split comparison covering four images and eight cutoffs. They do not establish equivalence to AdaIR on arbitrary learned features or establish restored-image PSNR. The analysis knob also constrains mixtures differently from the learned head's arbitrary branch weights.

## The deployed port is a modified experiment

The upstream block mines a projected degraded RGB reference and combines the result with decoder features. The student calls PAFB without a reference, so it mines the decoder feature itself. The adapter also changes softmax to normalized clamped sigmoid, widens the prediction head and adds biases, and uses a nonzero residual initialization. These are meaningful functional or training changes, beyond the exact export lowerings of broadcasting and max reductions. S32's per-pixel prediction is another extension; S31 uses global per-image coefficients.

Consequently, S31 evaluates this integration of Minura's idea, not a faithful standalone-block transplant. Its result cannot isolate the filter bank, conditioning input, normalization, fusion, or training initialization as the cause of a gain or loss.

## Measured student comparison

Saved audit results use the same 256-pixel crop and metric protocol. PSNR below is from GPU evaluation, while latency and placement are from device profiling of the FP16 graphs on Galaxy S25/v79. Dataset-wide device quality was not evaluated; device parity used one image.

| Metric | S11-W24-KD | S31-PAFB | S31 minus S11 |
|---|---:|---:|---:|
| Noise 15 PSNR | 33.4276 | 33.4384 | +0.0108 dB |
| Noise 25 PSNR | 30.7628 | 30.7795 | +0.0167 dB |
| Noise 50 PSNR | 27.4757 | 27.4968 | +0.0211 dB |
| Rain PSNR | 35.7299 | 35.7542 | +0.0243 dB |
| Haze PSNR | 30.0448 | 29.3443 | -0.7005 dB |
| Three-task mean PSNR | 32.1100 | 31.8900 | -0.2200 dB |
| Profiled latency | 13.731 ms | 26.361 ms | +12.630 ms |
| Parameters | 16,632,387 | 16,781,583 | +149,196 |
| NPU operations / total | 1019/1019 | 1319/1319 | All NPU for both |

The mean gives equal weight to denoising, rain and haze, averaging the three noise levels within denoising. S31 costs approximately 1.92 times the latency for under 1% additional parameters: parameter count alone misses the cost of feature-map operations.

Fresh checkpoint inspection found both at iteration 90,000. Their serialized configurations differ only in experiment labels and PAFB model fields. This strengthens the comparison, but there are no repeated-seed results here. Tiny noise/rain gains should not be treated as established improvements. This is evidence against the current S31 configuration, not proof that every version of PAFB will fail.

## Adaptivity: what is and is not demonstrated

The saved S31 measurements show different predicted weights between the five evaluated conditions: noise 15/25/50, rain and haze. Between-condition SD divided by within-condition SD is 6.92. Rain, haze and noise use different scene sets, so this cannot distinguish degradation recognition from scene or dataset recognition. Noise-severity comparisons on the same BSD scenes are more informative, but still involve only three severities and aggregate means.

The script defines `monotonic_fraction` as the fraction with absolute Pearson correlation above 0.99. That measures near-linear association, not monotonicity. A fresh check of the stored, six-decimal mean weights finds 21/24 branches nondecreasing or nonincreasing across the three noise levels; the reported 10/24 is the correlation threshold count. Rounded ties and tiny changes require caution. Neither measure demonstrates that changing weights improves restoration.

Many saved branch means are close to the normalization floor or tied at large values. Inspect individual logits and gradients before concluding that every branch is useful. Aggregate weight variation alone does not rule out saturation or redundant branches.

`reports/dfmg_adaptivity.json` concerns a different DFMG checkpoint. Its frozen-weight interventions cannot be used as causal evidence for PAFB.

## Corrections needed in the explanation

1. With coefficients held fixed, the bank is linear. With coefficients predicted from the input, the complete mapping is generally nonlinear.
2. Global coefficients do not make the pooled bank exactly shift invariant. Fresh CPU testing with seeded random 256x256 input, a one-pixel horizontal shift and a 64-pixel interior margin found relative RMS differences of 6.93%, 4.13%, 2.22% and 1.45% for the four pooled branches. Identity, fine blurs and global average agreed in the interior. This is a structural diagnostic, not a restoration benchmark. All branches preserved a constant-one input in this test.
3. Half amplitude is approximately -6 dB; half power is approximately -3 dB. The supervisor brief calls -6 dB half power.
4. Compiler failures establish limitations of the tested export/backend path, not impossibility on every NPU. Likewise, a local operator allowlist is not equivalent to measured device support. The audit's successful softmax probe makes a blanket softmax prohibition too broad.
5. The successful fixed-shape FP16 S31 profile establishes that implementation's placement. It does not prove every standalone option, arbitrary shape, or INT8 conversion works.

## Next experiment

Before another long training run, evaluate the existing S31 checkpoint with its predicted mixture weights replaced by calibration-set global means, then task means, and then weights shuffled between images. Keep the rest of the block unchanged and use separate evaluation images. Report per-task PSNR and paired changes. This directly tests whether its input-dependent mixtures help; it also distinguishes the contribution of the block from the contribution of adaptation.

If adaptation helps, test controlled degradation changes on the same scenes and investigate keeping PAFB at only the coarsest stage to reduce cost. A narrower design needs matched retraining and device profiling. If adaptation does not help, retain S11 as the deployment baseline and report the filter-bank study as a tested design whose current integration did not improve the final system.

## Evidence

- Original design: `/home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/research/SUPERVISOR-BRIEF.md` and `research/split-fidelity-results.md`.
- Integration: `src/models/pafb.py`, `src/models/student_v3.py`, `src/models/spatial_lowpass/pooling_pyramid.py`.
- Quality: `runs/adair_v79/student_eval_s11_w24_kd.json` and `student_eval_s31_pafb.json`.
- Device evidence: `reports/adair_v79/evidence/hub_jobs.json` and the completed audit report.
- Adaptivity: `scripts/adair_audit/adaptivity.py`, `runs/adair_v79/adaptivity_s31_pafb.json`.
- Checkpoint locations: `scripts/adair_audit/student.py::STUDENTS`.
