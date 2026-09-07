# Models we trained

Every run with a surviving checkpoint. Built by walking `runs/` and reading each run's OWN
saved config -- not the authored YAML, because the config builder silently drops unknown
top-level keys, which is how one loss stayed inert for an entire run.

**eval column.** LEAKED means that run validated on the demo sets carved out of training
data, which inflate derain by +1.08 and dehaze by +4.58 dB. Its *history* numbers are
unusable for comparison; the checkpoint itself is fine and can be re-scored. `?` means the
run's saved config records no eval root at all, so nothing can be asserted either way --
it is not a synonym for clean. Two config schemas exist in `runs/` (the current
`eval.val_tasks` mapping and an older single-task `eval.val_root`) and both are now parsed
as YAML: an earlier version scanned 300 characters after the literal string `val_tasks`,
which on old-schema configs degenerated into matching the word "demo" anywhere near the
top of the file. That marked six `M-DEHAZE*` arms clean when they had in fact validated on
`test/dehaze/demo`, and marked `M-DEHAZE`/`M-DERAIN` LEAKED only because "(gap demo)"
happens to appear in their description field.

**clean dn/dr/dh** is a clean re-score where one exists. Blank means no re-score has been
run, NOT that the arm failed. Matching is exact and seed-aware: an earlier fuzzy prefix
match assigned one arm's scores to every arm sharing its prefix, which is worse than a
blank.
| arm | seed | iters | idea | clean dn/dr/dh | eval | checkpoint |
|---|---|---:|---|---|---|---|
| B0 | 0 | 28,654 | B0 baseline: locked N-F on w16_sidd, GT only, no teacher | -- | ? | `runs/trace/B0/B0_seed0_20260801_150903/last.pth` (119 MB) |
| B0 | 0 | 300,000 | B0 baseline: locked N-F on w16_sidd, GT only, no teacher | -- | ? | `runs/b0_final/B0/B0_seed0_20260802_021452/last.pth` (119 MB) |
| B0 | 0 | 21,967 | B0 baseline: locked N-F on w16_sidd, GT only, no teacher | -- | ? | `runs/b0/B0/B0_seed0_20260801_150903/last.pth` (119 MB) |
| B0 | 0 | 28,654 | B0 baseline: locked N-F on w16_sidd, GT only, no teacher | -- | ? | `runs/retry/B0/B0_seed0_20260801_150903/last.pth` (119 MB) |
| B0 | 1 | 300,000 | B0 baseline: locked N-F on w16_sidd, GT only, no teacher | -- | ? | `runs/b0_final/B0/B0_seed1_20260802_185303/last.pth` (119 MB) |
| B0 | 2 | 300,000 | B0 baseline: locked N-F on w16_sidd, GT only, no teacher | -- | ? | `runs/b0_final/B0/B0_seed2_20260802_191342/last.pth` (119 MB) |
| B0-QA | 0 | 300,000 | Q-A control: full LayerNorm2d on w16_sidd, B0 schedule | -- | ? | `runs/qa_control/B0-QA/B0-QA_seed0_20260801_182153/last.pth` (119 MB) |
| B0V2 | 0 | 300,000 | B0-v2: 3-degradation all-in-one baseline, GT only | -- | ? | `runs/b0v2/B0V2/B0V2_seed0_20260803_210918/last.pth` (119 MB) |
| B0V2-KD-FEAT | 0 | 90,000 | NAFNet backbone + response&feature KD -- architecture control for B0V3 | 30.693 / 35.133 / 29.171 | LEAKED | `runs/b0v2_kd_feat/B0V2-KD-FEAT/B0V2-KD-FEAT_seed0_20260828_193951/last.pth` (120 MB) |
| B0V2-KD-FEAT-CACHED | 0 | 12,000 | B0V2-KD-FEAT, speed variant: response/latent_pre from a precomputed cache instead of a live teacher forward | -- | LEAKED | `runs/b0v2_kd_feat_cached/B0V2-KD-FEAT-CACHED/B0V2-KD-FEAT-CACHED_seed0_20260829_181115/last.pth` (120 MB) |
| B0V2-KD-FEAT-COND | 0 | 69,000 | B0V2 TREATMENT: B0V2-KD-FEAT + DegradationHead/FiLM conditioning (aux_weight=0.1) | -- | LEAKED | `runs/b0v2_kd_feat_cond/B0V2-KD-FEAT-COND/B0V2-KD-FEAT-COND_seed0_20260828_200459/last.pth` (120 MB) |
| B0V2-KD-FEAT-COND-DECFILM | 0 | 3,000 | B0V2 TREATMENT v2: B0V2-KD-FEAT + per-decoder-stage FiLM conditioning (aux_weight=0.1, classifier reads middle_blks read-only) | -- | clean | `runs/b0v2_kd_feat_cond_decfilm/B0V2-KD-FEAT-COND-DECFILM/B0V2-KD-FEAT-COND-DECFILM_seed0_20260902_213848/last.pth` (120 MB) |
| B0V3 | 0 | 69,000 | baseline: StudentV3 architecture, GT-only, 3 tasks | -- | LEAKED | `runs/b0v3/B0V3/B0V3_seed0_20260830_141103/last.pth` (120 MB) |
| B0V3 | 0 | 90,000 | baseline: StudentV3 architecture, GT-only, 3 tasks | 30.586 / 35.328 / 28.304 | clean | `runs/b0v3_s0_clean/B0V3/B0V3_seed0_20260903_121102/last.pth` (120 MB) |
| B0V3 | 1 | 90,000 | baseline: StudentV3 architecture, GT-only, 3 tasks | -- | LEAKED | `runs/b0v3/B0V3/B0V3_seed1_20260830_180851/last.pth` (120 MB) |
| B0V3 | 2 | 90,000 | baseline: StudentV3 architecture, GT-only, 3 tasks | 30.591 / 35.038 / 28.327 | clean | `runs/b0v3_s2/B0V3/B0V3_seed2_20260903_024109/last.pth` (120 MB) |
| B0V3-DFMG | 0 | 51,000 | frequency mining via the Plancherel identity (conv-square-pool) | -- | clean | `runs/b0v3_dfmg_fresh/B0V3-DFMG/B0V3-DFMG_seed0_20260904_022533/last.pth` (120 MB) |
| B0V3-DFMG | 0 | 90,000 | frequency mining via the Plancherel identity (conv-square-pool) | -- | clean | `runs/b0v3_dfmg/B0V3-DFMG/B0V3-DFMG_seed0_20260903_031753/last.pth` (120 MB) |
| B0V3-DFMG | 2 | 90,000 | frequency mining via the Plancherel identity (conv-square-pool) | -- | clean | `runs/b0v3_dfmg_s2/B0V3-DFMG/B0V3-DFMG_seed2_20260907_003041/last.pth` (120 MB) |
| B0V3-DFMG-BANK | 0 | 6,000 | DFMG with a fixed oriented basis (DCFNet-style) -- regressed derain | -- | clean | `runs/b0v3_dfmg_bank/B0V3-DFMG-BANK/B0V3-DFMG-BANK_seed0_20260903_222012/last.pth` (120 MB) |
| B0V3-DFMG-DFC | 0 | 69,000 | DFMG + degradation-frequency-curve loss (DFC loss DID run: dfc_last logged and decreasing) | 30.521 / 35.097 / 28.366 | clean | `runs/b0v3_dfmg_dfc/B0V3-DFMG-DFC/B0V3-DFMG-DFC_seed0_20260903_234956/last.pth` (120 MB) |
| B0V3-DFMG-V2 | 0 | 24,000 | basis bank + DFC supervision; identical to BANK once the dropped key was found | -- | clean | `runs/b0v3_dfmg_v2/B0V3-DFMG-V2/B0V3-DFMG-V2_seed0_20260903_180258/last.pth` (120 MB) |
| B0V3-KD-FEAT | 0 | 90,000 | StudentV3 + response&feature KD from AdaIR -- the w16 workhorse | -- | LEAKED | `runs/b0v3_kd_feat/B0V3-KD-FEAT/B0V3-KD-FEAT_seed0_20260831_083259/last.pth` (121 MB) |
| B0V3-KD-FEAT | 0 | 90,000 | StudentV3 + response&feature KD from AdaIR -- the w16 workhorse | 30.794 / 35.159 / 29.744 | clean | `runs/s33_ctrl_live/B0V3-KD-FEAT/B0V3-KD-FEAT_seed0_20260901_045505/last.pth` (121 MB) |
| B0V3-KD-FEAT-LN | 0 | 90,000 | as above but LayerNorm at full resolution -- isolates the norm swap | 30.756 / 35.179 / 29.278 | clean | `runs/b0v3_kd_feat_ln/B0V3-KD-FEAT-LN/B0V3-KD-FEAT-LN_seed0_20260903_182128/last.pth` (121 MB) |
| B0V3-KD-K11 | 0 | 42,000 | B0V3-KD-FEAT + plain 11x11 depthwise block (S3.3 receptive-field CONTROL) | -- | clean | `runs/s33_b0v3_kd_k11_v2/B0V3-KD-K11/B0V3-KD-K11_seed0_20260901_034333/last.pth` (121 MB) |
| B0V3-KD-K11 | 0 | 15,000 | B0V3-KD-FEAT + plain 11x11 depthwise block (S3.3 receptive-field CONTROL) | -- | clean | `runs/s33_b0v3_kd_k11/B0V3-KD-K11/B0V3-KD-K11_seed0_20260831_231418/last.pth` (121 MB) |
| B0V3-KD-ORI | 0 | 3,000 | B0V3-KD-FEAT + reparameterizable oriented block, decoder stages (S3.3) | -- | clean | `runs/s33_b0v3_kd_ori_v2/B0V3-KD-ORI/B0V3-KD-ORI_seed0_20260901_145048/last.pth` (121 MB) |
| DERAIN-ONLY-KD | 0 | 90,000 | single-task derain + KD -- KD is neutral in isolation | -- | clean | `runs/derain_only_kd/DERAIN-ONLY-KD/DERAIN-ONLY-KD_seed0_20260902_115254/last.pth` (121 MB) |
| DERAIN-ONLY-KD | 1 | 3,000 | single-task derain + KD -- KD is neutral in isolation | -- | clean | `runs/derain_only_kd_s1/DERAIN-ONLY-KD/DERAIN-ONLY-KD_seed1_20260902_213949/last.pth` (121 MB) |
| DERAIN-ONLY-W16 | 0 | 39,000 | single-task derain, GT-only -- measures task interference | -- | clean | `runs/derain_only/DERAIN-ONLY-W16/DERAIN-ONLY-W16_seed0_20260901_133425/last.pth` (120 MB) |
| DERAIN-ONLY-W16 | 1 | 90,000 | single-task derain, GT-only -- measures task interference | -- | clean | `runs/derain_only_s1/DERAIN-ONLY-W16/DERAIN-ONLY-W16_seed1_20260902_022113/last.pth` (120 MB) |
| DERAIN-W50 | 0 | 90,000 | 50% derain share, GT-only -- the first evidence sampling matters | -- | clean | `runs/derain_w50/DERAIN-W50/DERAIN-W50_seed0_20260902_021217/last.pth` (120 MB) |
| M-DEHAZE | 0 | 60,000 | single-task dehaze baseline (early phase) | -- | LEAKED | `runs/demo_dehaze/M-DEHAZE/M-DEHAZE_seed0_20260805_000102/last.pth` (119 MB) |
| M-DEHAZE | 1 | 60,000 | single-task dehaze baseline (early phase) | -- | LEAKED | `runs/demo_dehaze/M-DEHAZE/M-DEHAZE_seed1_20260805_095704/last.pth` (119 MB) |
| M-DEHAZE | 2 | 60,000 | single-task dehaze baseline (early phase) | -- | LEAKED | `runs/demo_dehaze/M-DEHAZE/M-DEHAZE_seed2_20260805_110712/last.pth` (119 MB) |
| M-DEHAZE-ECA | 0 | 38,000 | M on dehaze, GT only, SCA -> ECA channel attention | -- | LEAKED | `runs/1p5b/M-DEHAZE-ECA/M-DEHAZE-ECA_seed0_20260828_103942/last.pth` (103 MB) |
| M-DEHAZE-GROUPNORM | 0 | 10,000 | M on dehaze, GT only, LayerNorm2d -> GroupNorm | -- | LEAKED | `runs/1p5b/M-DEHAZE-GROUPNORM/M-DEHAZE-GROUPNORM_seed0_20260828_144448/last.pth` (119 MB) |
| M-DEHAZE-KD | 0 | 60,000 | single-task dehaze + KD (early phase) | -- | LEAKED | `runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed0_20260805_002104/last.pth` (119 MB) |
| M-DEHAZE-KD | 1 | 60,000 | single-task dehaze + KD (early phase) | -- | LEAKED | `runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed1_20260805_095707/last.pth` (119 MB) |
| M-DEHAZE-KD | 2 | 60,000 | single-task dehaze + KD (early phase) | -- | LEAKED | `runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed2_20260805_111813/last.pth` (119 MB) |
| M-DEHAZE-KD-FEAT | 0 | 60,000 | M on dehaze, GT + response KD + latent_pre feature KD | -- | LEAKED | `runs/1p5b/M-DEHAZE-KD-FEAT/M-DEHAZE-KD-FEAT_seed0_20260828_021810/last.pth` (120 MB) |
| M-DEHAZE-KD-FREQ | 0 | 60,000 | M on dehaze, GT + response KD + spectrum KD | -- | LEAKED | `runs/1p5b/M-DEHAZE-KD-FREQ/M-DEHAZE-KD-FREQ_seed0_20260827_230724/last.pth` (119 MB) |
| M-DEHAZE-KD-W05 | 0 | 60,000 | M on dehaze, GT + response KD, weight=0.5 | -- | LEAKED | `runs/demo_dehaze_kdweight/M-DEHAZE-KD-W05/M-DEHAZE-KD-W05_seed0_20260809_014334/last.pth` (119 MB) |
| M-DEHAZE-KD-W20 | 0 | 60,000 | M on dehaze, GT + response KD, weight=2.0 | -- | LEAKED | `runs/demo_dehaze_kdweight/M-DEHAZE-KD-W20/M-DEHAZE-KD-W20_seed0_20260809_014748/last.pth` (119 MB) |
| M-DERAIN | 0 | 60,000 | M on derain, ground truth only (gap demo) | -- | LEAKED | `runs/demo_derain/M-DERAIN/M-DERAIN_seed0_20260806_195021/last.pth` (119 MB) |
| M-DERAIN-KD | 0 | 60,000 | M on derain, GT + response KD from AdaIR (gap demo) | -- | LEAKED | `runs/demo_derain_kd/M-DERAIN-KD/M-DERAIN-KD_seed0_20260806_195028/last.pth` (119 MB) |
| S11-W16-DEEP | 0 | 90,000 | deeper not wider, GT-only -- capacity sweep | -- | clean | `runs/s11_w16_deep/S11-W16-DEEP/S11-W16-DEEP_seed0_20260901_042534/last.pth` (233 MB) |
| S11-W24 | 0 | 90,000 | width 24, GT-only -- the control that separates width from width x KD | 30.738 / 35.928 / 29.047 | clean | `runs/s11_w24_gt/S11-W24/S11-W24_seed0_20260904_163008/last.pth` (267 MB) |
| S11-W24-KD | 0 | 90,000 | width 24 + KD -- the project's strongest student (seeds 0,1,2) | 30.959 / 36.222 / 30.372 | clean | `runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth` (268 MB) |
| S11-W24-KD | 1 | 90,000 | width 24 + KD -- the project's strongest student (seeds 0,1,2) | 30.940 / 36.058 / 29.811 | clean | `runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211/last.pth` (268 MB) |
| S11-W24-KD | 2 | 90,000 | width 24 + KD -- the project's strongest student (seeds 0,1,2) | -- | clean | `runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth` (268 MB) |
| S13-DW | 0 | 90,000 | derain sampling weight 2.0 (25/50/25) -- RECIPE only, no arch change | 30.924 / 36.569 / 29.564 | clean | `runs/s13_dw/S13-DW/S13-DW_seed0_20260905_155340/last.pth` (268 MB) |
| S16-NODCP | 0 | 15,000 | dark-channel prior REMOVED -- the other half of that confound | -- | clean | `runs/s16_nodcp/S16-NODCP/S16-NODCP_seed0_20260905_222608/last.pth` (268 MB) |
| S17-W24-DFMG | 0 | 30,000 | S11-W24-KD + DFMG frequency block; paired control S11-W24-KD | -- | clean | `runs/s17_w24_dfmg/S17-W24-DFMG/S17-W24-DFMG_seed0_20260907_071901/last.pth` (269 MB) |
| S33-CTRL-CACHED | 0 | 21,000 | S3.3 no-block control, CACHED teacher (pairs with S33-K11-CACHED) | -- | clean | `runs/s33_ctrl_cached/S33-CTRL-CACHED/S33-CTRL-CACHED_seed0_20260901_024016/last.pth` (121 MB) |

total runs with a checkpoint: 56, 7.8 GB
