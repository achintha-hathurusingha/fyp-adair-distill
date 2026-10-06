"""Training entry point for the Task 1.5b normalization ablation.

    python -m src.train.train --arm Q-A --iters 50000
    python -m src.train.train --arm Q-E --resume runs/1p5b/Q-E/last.pth

Every arm is identical except for the normalization (and, for the escalation
ladder, the optimiser settings). Data, augmentation, seed and schedule are fixed
so the only free variable is the thing under test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.build import (build_multitask_loader, build_train_loader,
                            resolve_task_sources)
import src.models.norms as norms
from src.models.nafnet import NAFNet
from src.train.trainer import Trainer
from src.utils.config import REPO_ROOT, load_paths, load_yaml
from src.utils.run_dir import create_run_dir, record_resume, write_metrics
from src.utils.seeding import seed_everything

#: The arms. Normalization is the variable; everything else is held fixed.
ARMS: dict[str, dict] = {
    "Q-A": {"norm": {"norm_type": "layernorm2d"},
            "desc": "LayerNorm2d everywhere (reference, 2.510 ms)"},
    "Q-F": {"norm": {"norm_type": "layernorm2d", "full_res_norm_type": "affine"},
            "desc": "affine at full resolution, LayerNorm deeper (1.60x)"},
    "Q-E": {"norm": {"norm_type": "affine"},
            "desc": "affine everywhere (floor, 2.35x)"},
    # Normalisation-free go/no-go (reports/magnet/STATE_2026-09-29.md; both reviews of the
    # MAG-Net proposal named this the killer experiment). Same W16_B8 geometry and CLI
    # protocol as Q-A (batch 32, patch 128, lr 1e-3, --iters 30000); only the gate/norm/block
    # changes. Pass: trains to 30k without divergence and lands within 0.05 dB of Q-A.
    "NF-QA": {"norm": {"norm_type": "layernorm2d"}, "config": "configs/train/nf_gonogo.yaml",
              "desc": "same-protocol LayerNorm control for the NF-* arms (Q-A re-run)"},
    "NF-SGLU": {"norm": {"norm_type": "affine", "gate_type": "sigmoid"}, "config": "configs/train/nf_gonogo.yaml",
                "desc": "norm-free NAFNet: bounded GLU gates + sigmoid SCA (the cheap candidate)"},
    "NF-DYT": {"norm": {"norm_type": "dyt"}, "config": "configs/train/nf_gonogo.yaml",
               "desc": "NAFNet with DyT (CVPR'25 norm-free baseline) instead of LayerNorm"},
    "NF-FIXC": {"norm": {"norm_type": "affine_clamp", "clamp_bound": 8.0}, "config": "configs/train/nf_gonogo.yaml",
                "desc": "NAFNet with affine+clip(8) everywhere (Fix-C, norm-free)"},
    "NF-MAG": {"norm": {"norm_type": "affine", "block_type": "mag"}, "config": "configs/train/nf_gonogo.yaml",
               "desc": "MAG-Net: gradient-energy gated blocks, affine only (norm-free)"},
    # Escalation ladder — identical architecture to Q-E, different optimisation.
    "Q-E1": {"norm": {"norm_type": "affine"}, "lr_scale": 0.5, "warmup_scale": 2.0,
             "desc": "Q-E + half LR + extended warmup"},
    "Q-E2": {"norm": {"norm_type": "affine"}, "lr_scale": 0.5, "warmup_scale": 2.0,
             "grad_clip": 1.0, "desc": "Q-E' + gradient clipping (norm 1.0)"},
    "Q-E3": {"norm": {"norm_type": "affine"}, "lr_scale": 0.5, "warmup_scale": 2.0,
             "grad_clip": 1.0, "residual_init": 0.1,
             "desc": "Q-E'' + residual scaling init 0.1"},
    # M spot-check — the norm ablation ran on S (w16_b8), but M (w16_sidd) is
    # the config the Phase 02 grid runs on AND the one carrying the most
    # full-resolution normalization, so a quality cost from N-F surfaces here
    # first. Short run: trend, not convergence.
    "M-A": {"norm": {"norm_type": "layernorm2d"},
            "desc": "M spot-check: LayerNorm2d everywhere on w16_sidd"},
    "M-F": {"norm": {"norm_type": "layernorm2d", "full_res_norm_type": "affine"},
            "desc": "M spot-check: affine at full resolution on w16_sidd"},
    # B0 — the reference baseline. LOCKED architecture (N-F on the M arm),
    # ground truth only, no teacher. Effective batch 32 via accumulation, and a
    # loose grad clip as tail insurance. See configs/train/b0_baseline.yaml.
    "B0": {"norm": {"norm_type": "layernorm2d",
                    "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0},
           "config": "configs/train/b0_baseline.yaml",
           "desc": "B0 baseline: locked N-F on w16_sidd, GT only, no teacher"},
    # Q-A control for the B0 divergence: identical to B0 in every respect except
    # LayerNorm2d at EVERY stage. Distinguishes "N-F caused the growth" from
    # "NAFNet at this depth grows regardless of per-block normalization".
    # Fix-C integration test: B0 with a magnitude clamp at the full-resolution
    # stages. See findings F9.
    "B0-FIXC": {"norm": {"norm_type": "layernorm2d",
                         "full_res_norm_type": "affine_clamp",
                         "clamp_bound": 8.0},
                "config": "configs/train/b0_fixc.yaml",
                "desc": "B0 + Fix-C: affine_clamp(8.0) at full resolution"},
    "B0-QA": {"norm": {"norm_type": "layernorm2d"},
              "config": "configs/train/b0_qa_control.yaml",
              "desc": "Q-A control: full LayerNorm2d on w16_sidd, B0 schedule"},
    # B0-v2 — the ALL-IN-ONE baseline, which is the one the protocol actually
    # asks for. Same locked architecture as B0-denoise so the two are directly
    # comparable, plus the enc3 clamp insurance and continuous sigma (F10).
    # B0-denoise is retained as the single-task control, not as this (F11).
    "B0V2": {"norm": {"norm_type": "layernorm2d",
                      "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                      # enc3 insurance (F10). Listed here as well as in the YAML
                      # because the drift guard compares the two and refuses to
                      # merge them — which is what caught this being absent.
                      "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
             "config": "configs/train/b0v2_multitask.yaml",
             "desc": "B0-v2: 3-degradation all-in-one baseline, GT only"},
    # Demo arms: single-task dehazing, GT-only and its distilled counterpart.
    # Same locked architecture as B0-v2 so the only difference is the loss.
    "M-DEHAZE": {"norm": {"norm_type": "layernorm2d",
                          "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                          "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                 "config": "configs/train/m_dehaze_baseline.yaml",
                 "desc": "M on dehaze, ground truth only (gap demo)"},
    "M-DEHAZE-KD": {"norm": {"norm_type": "layernorm2d",
                             "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                             "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                    "config": "configs/train/m_dehaze_kd.yaml",
                    "desc": "M on dehaze, GT + response KD from AdaIR (gap demo)"},
    # student_arch experiment (reports/student_arch/findings.md): architecture
    # variants against M-DEHAZE's own already-measured GT-only baseline
    # (32.8898dB, 3-seed mean) -- no teacher, no distill block, one arch key
    # changed each. "norm" here must match the YAML's `arch:` section
    # key-for-key or _apply_yaml_overrides's drift guard raises.
    "M-DEHAZE-ECA": {"norm": {"norm_type": "layernorm2d",
                              "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                              "enc_clamp_stages": [3], "deep_clamp_bound": 32.0,
                              "attn_type": "eca"},
                     "config": "configs/train/m_dehaze_eca.yaml",
                     "desc": "M on dehaze, GT only, SCA -> ECA channel attention"},
    "M-DEHAZE-GROUPNORM": {"norm": {"norm_type": "groupnorm",
                                    "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                                    "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                           "config": "configs/train/m_dehaze_groupnorm.yaml",
                           "desc": "M on dehaze, GT only, LayerNorm2d -> GroupNorm"},
    # Third arm of the KD ablation: response term PLUS a frequency-domain term.
    # Differs from M-DEHAZE-KD by exactly two config keys.
    "M-DEHAZE-KD-FREQ": {"norm": {"norm_type": "layernorm2d",
                                  "full_res_norm_type": "affine_clamp",
                                  "clamp_bound": 8.0,
                                  "enc_clamp_stages": [3],
                                  "deep_clamp_bound": 32.0},
                         "config": "configs/train/m_dehaze_kd_freq.yaml",
                         "desc": "M on dehaze, GT + response KD + spectrum KD"},
    # kd_feature experiment (reports/kd_feature/plan.md): response term PLUS
    # a feature-level term on the teacher's internal `latent_pre` bottleneck,
    # instead of kd_freq's final-output spectrum term. Motivated by kd_freq's
    # own early result (near-zero, oscillating delta) and TEST05.5
    # (teacher-experiments), which found latent_pre — not the frequency
    # pathway — is the well-supported distillation signal. Phase A: plain L1
    # feature match, isolated from kd_freq exactly like kd_freq isolated the
    # frequency term from plain response KD.
    "M-DEHAZE-KD-FEAT": {"norm": {"norm_type": "layernorm2d",
                                  "full_res_norm_type": "affine_clamp",
                                  "clamp_bound": 8.0,
                                  "enc_clamp_stages": [3],
                                  "deep_clamp_bound": 32.0},
                         "config": "configs/train/m_dehaze_kd_feat.yaml",
                         "desc": "M on dehaze, GT + response KD + latent_pre feature KD"},
    # Same methodology on derain, so the two tasks are directly comparable.
    # Much less gap available: the specialist comparison measured +0.25 dB on
    # derain against +1.6 dB on dehaze.
    "M-DERAIN": {"norm": {"norm_type": "layernorm2d",
                          "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                          "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                 "config": "configs/train/m_derain_baseline.yaml",
                 "desc": "M on derain, ground truth only (gap demo)"},
    "M-DERAIN-KD": {"norm": {"norm_type": "layernorm2d",
                             "full_res_norm_type": "affine_clamp", "clamp_bound": 8.0,
                             "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                    "config": "configs/train/m_derain_kd.yaml",
                    "desc": "M on derain, GT + response KD from AdaIR (gap demo)"},
    # Item 3: KD-weight robustness check. Same config as M-DEHAZE-KD in every
    # respect except distill.weight -- confirms whether the 3-seed result
    # (weight=1.0, untuned) is sensitive to that choice across a 4x range.
    "M-DEHAZE-KD-W05": {"norm": {"norm_type": "layernorm2d",
                                 "full_res_norm_type": "affine_clamp",
                                 "clamp_bound": 8.0,
                                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                        "config": "configs/train/m_dehaze_kd_w05.yaml",
                        "desc": "M on dehaze, GT + response KD, weight=0.5"},
    "M-DEHAZE-KD-W20": {"norm": {"norm_type": "layernorm2d",
                                 "full_res_norm_type": "affine_clamp",
                                 "clamp_bound": 8.0,
                                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                        "config": "configs/train/m_dehaze_kd_w20.yaml",
                        "desc": "M on dehaze, GT + response KD, weight=2.0"},
    # kd_feature_multitask (reports/kd_feature_multitask/plan.md): kd_feat's
    # validated dehaze-only feature-KD term (33.695dB, best PSNR, full 60k
    # iters), extended to the REAL 3-degradation B0V2 protocol. Two-arm
    # design isolating exactly one variable, degradation-conditioning,
    # against the literature's catastrophic-interference prediction for the
    # naive (control) version.
    # Student v3 (reports/student_v3/design.md): degradation-matched
    # operators placed only where the student measurably fails its own
    # GT-only baseline. GT-only by design -- KD has never helped on this
    # protocol (test07_b NO-GO with BOTH teachers), so including it would
    # confound an architecture result. Compare against the B0V2 GT-only
    # baseline, single-variable: architecture.
    # B0V3M: identical to B0V3 except the global operator is interleaved
    # after every 4th middle block instead of applied once after the
    # bottleneck. Single variable: number of injection points.
    # B0V3-KD-FEAT: StudentV3 + the SAME response+feature KD as
    # B0V2-KD-FEAT. Holds the training regime fixed so the comparison
    # against B0V2-KD-FEAT isolates ARCHITECTURE alone -- the current
    # B0V3-vs-B0V2-KD-FEAT gap is confounded by differing in both.
    # LayerNorm control for the full-res norm swap (see configs/train/b0v3_kd_feat_ln.yaml).
    # Paired with the existing B0V3-KD-FEAT seed-0 run, which is the affine_clamp side.
    "B0V3-KD-FEAT-LN": {"norm": {"arch": "student_v3", "width": 16,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "layernorm2d",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_kd_feat_ln.yaml",
              "desc": "LayerNorm @ full-res control vs B0V3-KD-FEAT's affine_clamp; 3-task"},
    "B0V3-KD-FEAT": {"norm": {"arch": "student_v3",
                                "use_dcp_prior": True,
                                "use_strip_pool": True,
                                "use_oriented_streak": True,
                                "norm_type": "layernorm2d",
                                "full_res_norm_type": "affine_clamp",
                                "clamp_bound": 8.0,
                                "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                       "config": "configs/train/b0v3_kd_feat.yaml",
                       "desc": "Student v3 + response+feature KD (all_in_one teacher) "
                               "-- pure architecture comparison vs B0V2-KD-FEAT"},
    # S3.3: B0V3-KD-FEAT + plain 11x11 depthwise block (S3.3 receptive-field CONTROL)
    "S33-K11-CACHED": {"norm": {"arch": "student_v3",
                     "use_dcp_prior": True,
                     "use_strip_pool": True,
                     "use_oriented_streak": True,
                     "use_reparam_oriented": True,
                     "reparam_k": 11,
                     "reparam_variant": "plain",
                     "reparam_middle": False,
                     "norm_type": "layernorm2d",
                     "full_res_norm_type": "affine_clamp",
                     "clamp_bound": 8.0,
                     "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s33_k11_cached.yaml",
              "desc": "S3.3 receptive-field control, 11x11 depthwise, CACHED teacher"},
    "S33-CTRL-CACHED": {"norm": {"arch": "student_v3",
                     "use_dcp_prior": True,
                     "use_strip_pool": True,
                     "use_oriented_streak": True,
                     "norm_type": "layernorm2d",
                     "full_res_norm_type": "affine_clamp",
                     "clamp_bound": 8.0,
                     "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s33_ctrl_cached.yaml",
              "desc": "S3.3 no-block control, CACHED teacher (pairs with S33-K11-CACHED)"},
    "B0V3-KD-K11": {"norm": {"arch": "student_v3",
                     "use_dcp_prior": True,
                     "use_strip_pool": True,
                     "use_oriented_streak": True,
                     "use_reparam_oriented": True,
                     "reparam_k": 11,
                     "reparam_variant": "plain",
                     "reparam_middle": False,
                     "norm_type": "layernorm2d",
                     "full_res_norm_type": "affine_clamp",
                     "clamp_bound": 8.0,
                     "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_kd_k11.yaml",
              "desc": "B0V3-KD-FEAT + plain 11x11 depthwise block (S3.3 receptive-field CONTROL)"},
    # S3.3: B0V3-KD-FEAT + reparameterizable oriented block, decoder stages (S3.3)
    "B0V3-KD-ORI": {"norm": {"arch": "student_v3",
                     "use_dcp_prior": True,
                     "use_strip_pool": True,
                     "use_oriented_streak": True,
                     "use_reparam_oriented": True,
                     "reparam_k": 11,
                     "reparam_variant": "oriented",
                     "reparam_middle": False,
                     "norm_type": "layernorm2d",
                     "full_res_norm_type": "affine_clamp",
                     "clamp_bound": 8.0,
                     "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_kd_ori.yaml",
              "desc": "B0V3-KD-FEAT + reparameterizable oriented block, decoder stages (S3.3)"},
    # S3.3: B0V3-KD-FEAT + oriented block, decoder + middle (S3.3 placement)
    "B0V3-KD-ORI-MID": {"norm": {"arch": "student_v3",
                     "use_dcp_prior": True,
                     "use_strip_pool": True,
                     "use_oriented_streak": True,
                     "use_reparam_oriented": True,
                     "reparam_k": 11,
                     "reparam_variant": "oriented",
                     "reparam_middle": True,
                     "norm_type": "layernorm2d",
                     "full_res_norm_type": "affine_clamp",
                     "clamp_bound": 8.0,
                     "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_kd_ori_mid.yaml",
              "desc": "B0V3-KD-FEAT + oriented block, decoder + middle (S3.3 placement)"},
    # S1.1 scaling: w16 DEEPER (blocks doubled), GT-only (14,469,731 params)
    "S11-W16-DEEP": {"norm": {"arch": "student_v3",
                 "width": 16,
                 "enc_blk_nums": [4, 4, 8, 16],
                 "middle_blk_num": 24,
                 "dec_blk_nums": [4, 4, 4, 4],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w16_deep.yaml",
              "desc": "S1.1 scaling: w16 DEEPER (blocks doubled), GT-only"},
    # S1.1 scaling: w24, GT-only (16,632,387 params)
    "S11-W24": {"norm": {"arch": "student_v3",
                 "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w24.yaml",
              "desc": "S1.1 scaling: w24, GT-only"},
    # DERAIN-W50: 3-task GT-only with derain given 50% of every batch (2:1:1).
    # Dilution is worth +1.864 dB epoch-matched but DERAIN-ONLY is single-task
    # and not deployable; this asks how much is recoverable while staying
    # all-in-one. Control is b0v3 (GT-only, already trained). Two-sided
    # criterion and both matchings pre-registered in the config header.
    "DERAIN-W50": {"norm": {"arch": "student_v3",
                 "width": 16,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/derain_w50.yaml",
              "desc": "derain-weighted 50% sampling, GT-only, control is b0v3"},
    # B0V3-DFMG: StudentV3 + Decoder Frequency-Mining Gate (the novelty block).
    # Identical arch to b0v3 plus 2 DFMG gates (+22,184 params, +0.30%); control
    # is b0v3. FFT-free frequency mining via the Plancherel band-power identity.
    "B0V3-DFMG": {"norm": {"arch": "student_v3","width":16,
                 "enc_blk_nums":[2,2,4,8],"middle_blk_num":12,"dec_blk_nums":[2,2,2,2],
                 "use_dcp_prior":True,"use_strip_pool":True,"use_oriented_streak":True,
                 "use_decoder_freq_mining":True,"dfmg_bands":4,"dfmg_kernel":7,
                 "norm_type":"layernorm2d","full_res_norm_type":"affine_clamp",
                 "clamp_bound":8.0,"enc_clamp_stages":[3],"deep_clamp_bound":32.0},
              "config":"configs/train/b0v3_dfmg.yaml",
              "desc":"StudentV3 + Decoder Frequency-Mining Gate; control is b0v3"},
    # basis bank ONLY, no DFC loss; isolates v2 change 1
    "B0V3-DFMG-BANK": {"norm": {"arch": "student_v3", "width": 16,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "use_decoder_freq_mining": True, "dfmg_bands": 4,
                 "dfmg_kernel": 7, "dfmg_basis_bank": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_dfmg_bank.yaml",
              "desc": "basis bank ONLY, no DFC loss; isolates v2 change 1"},
    # DFC loss ONLY, free-weight bank; isolates v2 change 2
    "B0V3-DFMG-DFC": {"norm": {"arch": "student_v3", "width": 16,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "use_decoder_freq_mining": True, "dfmg_bands": 4,
                 "dfmg_kernel": 7, "dfmg_basis_bank": False,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_dfmg_dfc.yaml",
              "desc": "DFC loss ONLY, free-weight bank; isolates v2 change 2"},
    # V2: fixed-basis oriented bank (cannot drift) + wired DFC supervision.
    "B0V3-DFMG-V2": {"norm": {"arch": "student_v3", "width": 16,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "use_decoder_freq_mining": True, "dfmg_bands": 4,
                 "dfmg_kernel": 7, "dfmg_basis_bank": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3_dfmg_v2.yaml",
              "desc": "DFMG-V2: basis-parameterised bank + DFC supervision; control is b0v3_dfmg"},
    # S1.2: the w24 student WITH KD re-attached. Identical to S11-W24 in every
    # architectural respect -- same width, blocks, dcp/strip/streak operators,
    # norms and clamps -- so S11-W24 is its matched GT-only control and no
    # control needs to be trained. The only difference is the distill block in
    # its config. Tests whether the KD derain penalty (-0.388 dB at w16
    # multi-task) is capacity contention or task interference.
    # The frequency block on the strongest student. B0V3-DFMG showed +0.42 dB dehaze
    # paired at seed 0 (t=11.1) on the 7.45M model; this asks whether that survives at
    # width 24 where KD has already closed the dehaze gap. Paired control: S11-W24-KD,
    # same seed, identical in every other respect.
    "S17-W24-DFMG": {"norm": {"arch": "student_v3",
                 "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "use_decoder_freq_mining": True,
                 "dfmg_bands": 4,
                 "dfmg_kernel": 7,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s17_w24_dfmg.yaml",
              "desc": "S11-W24-KD + DFMG frequency block; paired control S11-W24-KD"},
    "FL-V2": {"norm": {"arch": "fieldlayer", "width": 24, "enc_blk_nums": [2, 2, 4, 8],
                       "middle_blk_num": 12, "dec_blk_nums": [2, 2, 2, 2],
                       "deep_norm": "layernorm2d", "deep_from_level": 2},
              "config": "configs/train/fl_v2.yaml",
              "desc": "Field+Layer v2: FL-V1 architecture refined from its diagnosis -- LayerNorm in the 1/4..1/16 "
                      "BGBlock stages (affine+clip at full/half res), S11-matched capacity, bottleneck feature KD"},
    "FL-V1": {"norm": {"arch": "fieldlayer", "width": 24, "enc_blk_nums": [2, 2, 4, 6],
                       "middle_blk_num": 8, "dec_blk_nums": [2, 2, 2, 2]},
              "config": "configs/train/fl_v1.yaml",
              "desc": "Field+Layer v1 (THEORY.md rules 1-4,6): J = mu + d + a*(I - L_hat - mu), K=4 tent bank, log-gain, exact projector; "
                      "BGBlocks (no NAFBlock, no LayerNorm); GT + response KD + S47 wavelet loss"},
    # FOLD-Net (FL-V3, reports/field_layer/v3/ARCH_DESIGN.md s.6-7): the 30k block/macro split. Both use S11-FL's
    # recipe exactly (configs/train/s11_fl.yaml) plus the per-path targets (loss.fold_path_weight 0.5 -> 0 by 20k);
    # the band-limited gain gradient is inside FOLDNet.forward (training only). FOLD-NAF = new macro with S11's
    # NAFBlock (vs S11-FL: the macro); FOLD-HSB = new macro with the HaarShrinkBlock (vs FOLD-NAF: the block).
    "FOLD-NAF": {"norm": {"arch": "fold", "width": 24, "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 11,
                          "dec_blk_nums": [2, 2, 2, 2], "block": "naf"},
                 "config": "configs/train/fold_naf.yaml",
                 "desc": "FOLD-Net macro + S11 NAFBlock; control S11-FL (same recipe)"},
    "FOLD-HSB": {"norm": {"arch": "fold", "width": 24, "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 11,
                          "dec_blk_nums": [2, 2, 2, 2], "block": "haar", "alternate_shift": True},
                 "config": "configs/train/fold_hsb.yaml",
                 "desc": "FOLD-Net macro + HaarShrinkBlock (alternating shift); control FOLD-NAF"},
    "S11-FL": {"norm": {"arch": "student_v3_fl",
                 "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_fl.yaml",
              "desc": "FL ablation arm B: S11-W24-KD body + FL-V1 field/layer head; S11 recipe; control S11-W24-KD"},
    "S11-W24-KD": {"norm": {"arch": "student_v3",
                 "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w24_kd.yaml",
              "desc": "S1.2: w24 + response+feature KD, control is S11-W24"},
    # S1.3: the Separable Band Gate, distilled from our OWN 16.63M student rather
    # than AdaIR. SBG reproduces the teacher's repaired frequency mask exactly --
    # that mask is separable, and a separable frequency mask IS a separable spatial
    # convolution (verified 5.551e-16) -- so unlike DFMG it carries phase, not just
    # band energy. Gating is AdaIR's own cross-wise design plus a per-pixel high-band
    # gate, the one change our derain adaptivity ablation actually justifies.
    # NOTE: block and teacher both change vs B0V3-KD-FEAT, so S12-SBG-OFF (same
    # student-teacher, gate disabled) is required before attributing any win.
    "S12-SBG": {"norm": {"arch": "student_v3",
                 "width": 16,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "use_separable_band_gate": True,
                 "sbg_levels": 3,
                 "sbg_kernel": 5,
                 "sbg_tau": 0.15,
                 "sbg_spatial_high": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s12_sbg.yaml",
              "desc": "S1.3: separable band gate + self-distillation from S11-W24-KD"},
    # S1.4: RECIPE ONLY -- derain sampling weight 2.0 on the best architecture. No
    # architectural change. Control is S11-W24-KD (two seeds). This is the recipe-only
    # control the reproducibility literature requires before any architectural claim.
    # S18: pyramid global context at the bottleneck. 75% of the measured derain gap to
    # the teacher lies in the two LOWEST radial bands, which is the signature of too little
    # effective receptive field -- the teacher has full-image attention, we have local convs.
    # Not a band gate: that family has no DC response and its oracle is +0.87 dB derain.
    "S18-GCTX": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "use_global_context": True, "gctx_scales": [1, 2, 4],
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s18_gctx.yaml",
              "desc": "S11-W24-KD + pyramid global context; paired control S11-W24-KD"},
    # S19: loss-only. A pixel loss weights every frequency equally; this adds the same
    # criterion on a low-passed pair so the objective sees the band the gap is in.
    # Identical architecture to S11-W24-KD, so zero inference cost and zero export risk.
    # S18B: the pyramid REPLACES strip pooling rather than stacking on it.
    # S18-GCTX put pyramid global context immediately after StripPoolingGate, which is
    # itself a global-context mechanism (it pools along full H and W axes). Two global
    # paths back to back gave dehaze -0.613 dB by 15k and worsening, with nothing on
    # derain -- the task it was aimed at. This asks the cleaner question: is pyramid
    # global context BETTER than strip pooling, rather than does a second one help.
    # Net cost vs the control: -161,280 (strip removed) +258,576 (pyramid) = +97,296.
    # S15-NOSTRIP is the existing reference for removing strip pooling alone.
    "S18B-GCTX": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": False,
                 "use_oriented_streak": True,
                 "use_global_context": True, "gctx_scales": [1, 2, 4],
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s18b_gctx.yaml",
              "desc": "pyramid global context REPLACING strip pooling; control S11-W24-KD"},
    # S20: the student applied THREE times, each pass refining the last, with stage t
    # supervised against the target low-passed at cutoff t -- coarse first, fine last.
    # This is the sequential band-removal idea. It differs from every earlier frequency
    # block in that the band assignment is imposed by stage ORDER rather than learned, which
    # removes the permutation symmetry that made DFMG a per-seed coin flip. Weights are
    # SHARED across stages, so parameters are identical to the control and the paired
    # comparison isolates the staging alone. The teacher forward runs once regardless of
    # stage count and is 60% of a step, so this costs ~1.5x the control, not 3x.
    "S20-FCASCADE": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "prog_stages": 3,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s20_fcascade.yaml",
              "desc": "3-stage recurrent progressive student, band supervision OFF; "
                      "control S11-W24-KD"},
    "S19-LFW": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s19_lfw.yaml",
              "desc": "S11-W24-KD + low-frequency reconstruction loss; control S11-W24-KD"},
    "S13-DW": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s13_dw.yaml",
              "desc": "S1.4: derain-weighted sampling, recipe-only, control S11-W24-KD"},
    # S1.5: S13-DW plus per-task decoder FiLM. S14 minus S13 isolates the block.
    "S14-DWF": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "use_task_film": True},
              "config": "configs/train/s14_dwf.yaml",
              "desc": "S1.5: derain-weighted sampling + per-task decoder FiLM"},
    # S1.6 / S1.7: break the DCP-vs-strip-pooling confound. Single variable each,
    # against S11-W24-KD, the only control here with two seeds.
    "S15-NOSTRIP": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "use_dcp_prior": True, "use_strip_pool": False},
              "config": "configs/train/s15_nostrip.yaml",
              "desc": "S1.6: strip pooling OFF, DCP on; control S11-W24-KD (n=2 seeds)"},
    "S16-NODCP": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d", "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "use_dcp_prior": False, "use_strip_pool": True},
              "config": "configs/train/s16_nodcp.yaml",
              "desc": "S1.7: DCP prior OFF, strip pooling on; control S11-W24-KD (n=2 seeds)"},
    # S1.1 scaling: w32, GT-only (29,458,371 params)
    "S11-W32": {"norm": {"arch": "student_v3",
                 "width": 32,
                 "enc_blk_nums": [2, 2, 4, 8],
                 "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w32.yaml",
              "desc": "S1.1 scaling: w32, GT-only"},
    # S1.2 at w32: the capacity x KD cell that has never been run. Single
    # variable against S11-W24-KD (width 24 -> 32). 29,458,371 params.
    # Pre-registered bar: > 0.402 dB of mean gap vs S11-W24-KD's -0.8046.
    "S11-W32-KD": {"norm": {"arch": "student_v3", "width": 32,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w32_kd.yaml",
              "desc": "S1.2 at w32: capacity x KD, the empty cell; control S11-W24-KD"},
    # Same arm, 180k instead of 90k. Tests whether our capacity and KD results
    # are a training-budget artifact -- 90k is under half the field standard.
    "S11-W24-KD-LONG": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w24_kd_long.yaml",
              "desc": "S1.2 at 180k: is the 90k budget the confound? control S11-W24-KD"},
    # Per-task GT LOSS weight, derain 4.0 -- a mechanism this repo did not have.
    # NOT data.task_weights (the SAMPLER weight S13-DW and DERAIN-W50 used):
    # batch composition stays byte-identical to the control at 5.33 slots per
    # task. Motivated by a measurement on our own checkpoint rather than an
    # argument: per-task gradients are near-ORTHOGONAL (all 24 pairwise cosines
    # across 8 module groups within ~2 SE of zero, derain|dehaze if anything
    # POSITIVE at +0.045), so there is no destructive interference for gradient
    # surgery to remove -- but derain writes only 3.5% of the shared encoder
    # against dehaze's 89.5%, and 1.8% of `intro` against 94.9%. Derain is not
    # losing a tug-of-war; it has almost no vote. Because the gradients are
    # orthogonal, up-weighting it ADDS its direction without cancelling others.
    # Zero deployment cost: no params, no MACs, no ONNX ops.
    # BAR: derain >= 36.44 dB clean rain100L @90k (+0.30 vs the 3-seed control
    # mean 36.1428 = 3.2 SE); GUARD mean3 must not fall more than 0.20 dB.
    "S21-DLW": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s21_dlw.yaml",
              "desc": "S2.1: per-task GT loss weight, derain 4.0; control S11-W24-KD"},
    # Global-mean loss term. Dehaze error is dominated by a smooth veil: one
    # global scalar per image is worth +2.290 dB on dehaze against +0.052 on
    # derain, and 78.3% of the dehaze residual's energy is in 64px block means.
    # Charbonnier targets the median and ignores the global mean; PSNR punishes
    # it. Bar: dehaze > +1.00 dB (0.30 dB would need 30 seeds to resolve).
    "S26-GML": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s26_gml.yaml",
              "desc": "S2.6: global-mean loss term; control S11-W24-KD"},
    # Task-gated static channel routing -- the first block to PASS the export
    # gate (zero new ONNX op types, +0.069% params, +3.64% MACs). Motivated by
    # a causal ablation of the teacher: the best possible DIAGONAL gate costs
    # MDTA 15.153 dB on derain, and the useful routing is static and
    # task-selected (a per-task fixed matrix recovers 71.6% of that), living at
    # the half-res decoder and full-res encoder, not the bottleneck.
    # Bar: derain >= 36.44 dB (+0.30 vs the 3-seed control mean 36.1428).
    "S27-TGR": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "task_routing_sites": ["enc0", "dec2", "dec3"],
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s27_tgr.yaml",
              "desc": "S2.7: task-gated static channel routing; control S11-W24-KD"},
    # The "beat the teacher" arm. NPU legality deliberately set aside: MDTA
    # needs Softmax and MatMul. Composes width 32 (+0.230 derain) and a 180k
    # schedule (+0.522, our largest measured lever) with the teacher's own
    # channel-mixing operator, placed at the stages its stage-wise ablation
    # says routing matters and skipped at the bottleneck where it is free.
    # PRIMARY BAR: derain >= 37.50. Task reweighting excluded on purpose.
    "S30-MAX": {"norm": {"arch": "student_v3", "width": 32,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "mdta_stages": ["enc0", "enc1", "dec1", "dec2", "dec3"],
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s30_max.yaml",
              "desc": "S3.0: w32 + MDTA at the measured stages + 180k; beat-the-teacher arm"},
    # The collaborator's PAFB as designed. NOT export-legal (Softmax FORBIDDEN
    # + 4 UNKNOWN ops); run as a science arm, precedent S30-MAX. Bar: derain
    # >= 36.44 against the S11-W24-KD 3-seed mean of 36.1428.
    "S31-PAFB": {"norm": {"arch": "student_v3", "width": 24,
                 "pafb_spatial": False,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "pafb_stages": ["dec1", "dec2", "dec3"],
                 "pafb_para1_init": 1.0e-3,
                 "pafb_feat_sizes": {"dec1": 32, "dec2": 64, "dec3": 128},
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s31_pafb.yaml",
              "desc": "S3.1: collaborator PAFB, scalar cutoff, as designed"},
    # S11-W24-KD with ONE line changed: the teacher. Tests the Codex plan's Phase 1
    # premise -- that a teacher whose frequency path actually runs is a better
    # distillation target. Every prior KD arm here distilled from a teacher whose
    # AFLB masks were provably empty. Control is S11-W24-KD, already trained.
    # ---- S39-S46: see /home/minura/.claude/plans/ ('after S34/S36'). Each arm is
    # ONE change from a named control, verified by parsing its YAML against the
    # control's (tests/test_queue_arms.py keeps it that way).
    "S39-FOCALFREQ": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s39_focalfreq.yaml",
              "desc": "S3.9: clean-target focal frequency loss (training-only); control is S11-W24-KD"},
    "S40-KD-TEACHERCTRL": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s40_kd_teacherctrl.yaml",
              "desc": "S4.0: S35 with the mask-EMPTY matched teacher; pairs with S35 to isolate the mask"},
    "S41-KD-DEHAZESPEC": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s41_kd_dehazespec.yaml",
              "desc": "S4.1: dehaze response KD from the dehaze specialist; control is S11-W24-KD"},
    "S42-MDTA-DEC1": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "mdta_stages": ["dec1"]},
              "config": "configs/train/s42_mdta_dec1.yaml",
              "desc": "S4.2: MDTA channel attention at dec1 only; control is S11-W24-KD"},
    "S43-CONT-BASE": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s43_cont_base.yaml",
              "desc": "S4.3: 30k continuation of S11-W24-KD, loss/KD unchanged; control of S44-S46"},
    "S44-CONT-MSE": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s44_cont_mse.yaml",
              "desc": "S4.4: continuation with MSE on the GT term; control is S43"},
    "S45-CONT-KDDECAY": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s45_cont_kddecay.yaml",
              "desc": "S4.5: continuation with KD decayed linearly to 0; control is S43"},
    "S46-CONT-MSE-KDDECAY": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s46_cont_mse_kddecay.yaml",
              "desc": "S4.6: continuation with MSE on GT and KD decayed to 0; control is S43"},
    # S47: the residual diagnostics (reports/residual_localisation/results.md) put 59 %
    # of the derain excess in Haar subbands L1V-L3V, ~80 % on rain pixels. A
    # training-only loss on exactly those; control is S11-W24-KD.
    "S47-WAVSUB": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s47_wavsub.yaml",
              "desc": "S4.7: wavelet-subband loss on L1V-L3V over rain pixels, derain samples (training-only); control is S11-W24-KD"},
    # S48 (E1, reports/encoder_blocks/STATE_2026-09-28.md): S47 + encoder/skip feature KD
    # (student enc0/enc1 outputs -> teacher encoder_level1/2). Training-only; the
    # exported graph is S11's.
    "S48-ENCKD": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s48_enckd.yaml",
              "desc": "S4.8 (E1): S47 + encoder/skip feature KD enc0/enc1 -> teacher encoder_level1/2 (training-only); control is S47-WAVSUB"},
    # S50: S48 + InstructIR-style task condition blocks driven by a predicted task id.
    "S50-TASKCOND": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "task_cond": True},
              "config": "configs/train/s50_taskcond.yaml",
              "desc": "S5.0: S48 + task condition block after every enc/dec stage (InstructIR ICB, predicted task id); control is S48-ENCKD"},
    "S51-GSCA": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "global_dec_sca": True},
              "config": "configs/train/s51_gsca.yaml",
              "desc": "S5.1: S48 + Minura's global bottleneck-to-decoder channel attention (GAP(middle) -> 1x1 conv -> scale each decoder stage); control is S48-ENCKD"},
    # S52 warm-start pair (reports/decoder_block/): both continue S48-ENCKD's final 90k EMA weights for 30k
    # iterations (S43-CONT-BASE recipe). The only difference is the Phase-Locked Decoder path at D2 / D1.
    "S52-PLDB-CONT": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0,
                 "pldb_stages": [2, 3], "pldb_hidden": {2: 160, 3: 64}},
              "config": "configs/train/s52_pldb_cont.yaml",
              "desc": "S5.2: S48 90k + Phase-Locked Decoder path at D2/D1, 30k continuation; control is S52-CTRL-CONT"},
    "S52-CTRL-CONT": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s52_ctrl_cont.yaml",
              "desc": "S5.2 control: S48 90k, 30k continuation with the identical recipe and no new module"},
    # The elgin pair (2x Quadro RTX 5000, Turing: bf16 emulated, so fp32). Compare
    # the two ONLY with each other -- machine and precision differ from devon.
    "S49-SNOW-FT": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s49_snow_ft.yaml",
              "desc": "S4.9: S48 fine-tuned with snow (CSD) as a 4th task, 30k, KD on the original 3 tasks only; control is S48 at init"},
    "S11-W24-KD-ELGIN": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s11_w24_kd_elgin.yaml",
              "desc": "S11-W24-KD re-run on elgin in fp32; control for S47-WAVSUB-ELGIN"},
    "S47-WAVSUB-ELGIN": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s47_wavsub_elgin.yaml",
              "desc": "S47-WAVSUB on elgin in fp32; control is S11-W24-KD-ELGIN"},
    "S35-KD-FREQTEACHER": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s35_kd_freqteacher.yaml",
              "desc": "S3.5: S11-W24-KD distilled from an ACTIVE-frequency teacher; control is S11-W24-KD"},
    # S31 plus signed oriented high-frequency corrections (src/models/pafb_v2.py).
    # ONE flag different from S31-PAFB. The upgrade zeroes the new weight-head rows
    # and restores the RNG state it consumes, so at a fixed seed this arm's output
    # is bit-identical to S31's at initialisation -- the contrast is exact.
    "S34-PAFB-V2": {"norm": {"arch": "student_v3", "width": 24,
                 "pafb_spatial": False,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "pafb_stages": ["dec1", "dec2", "dec3"],
                 "pafb_para1_init": 1.0e-3,
                 "pafb_feat_sizes": {"dec1": 32, "dec2": 64, "dec3": 128},
                 "pafb_v2": True, "pafb_v2_gain_init": 0.1,
                 "pafb_v2_padding": "zeros",
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s34_pafb_v2.yaml",
              "desc": "S3.4: PAFB + signed oriented high-pass corrections; control is S31-PAFB"},
    # Same block, per-pixel cutoff map. OUR DEVIATION -- the source design
    # rules per-pixel cutoffs out on scope grounds. Verified to differ from
    # S31 in exactly one property (bitwise identical with a constant map).
    "S32-PAFB-SP": {"norm": {"arch": "student_v3", "width": 24,
                 "pafb_spatial": True,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "pafb_stages": ["dec1", "dec2", "dec3"],
                 "pafb_para1_init": 1.0e-3,
                 "pafb_feat_sizes": {"dec1": 32, "dec2": 64, "dec3": 128},
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s32_pafb_sp.yaml",
              "desc": "S3.2: PAFB with a per-pixel cutoff map; control S31-PAFB"},
    # The single-task derain control at our REAL width. Every single-task
    # derain arm in this project is w16 (7,447,331 params), so the 1.967 dB
    # interference figure motivating S21-DLW is a w16 number applied to a w24
    # model. This measures it directly. Not a treatment -- no PSNR bar; the
    # READ is pre-registered in the config header instead.
    "S22-DR1T-W24": {"norm": {"arch": "student_v3", "width": 24,
                 "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 12,
                 "dec_blk_nums": [2, 2, 2, 2],
                 "use_dcp_prior": True, "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0, "enc_clamp_stages": [3],
                 "deep_clamp_bound": 32.0},
              "config": "configs/train/s22_dr1t_w24.yaml",
              "desc": "S2.2: single-task DERAIN control at w24; splits interference from the specialist gap"},
    "B0V3M": {"norm": {"arch": "student_v3",
                       "use_dcp_prior": True,
                       "use_strip_pool": True,
                       "use_oriented_streak": True,
                       "mid_strip_every": 4,
                       "norm_type": "layernorm2d",
                       "full_res_norm_type": "affine_clamp",
                       "clamp_bound": 8.0,
                       "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
               "config": "configs/train/b0v3m.yaml",
               "desc": "Student v3 + MULTI-LEVEL global context (strip pooling "
                       "every 4th middle block), GT-only"},
    # Single-task derain, StudentV3 w16, GT-only -- isolates three-task dilution (control: B0V3)
    # Single-task derain WITH KD. One variable from B0V3-KD-FEAT: task set.
    "DERAIN-ONLY-KD": {"norm": {"arch": "student_v3",
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
          "config": "configs/train/derain_only_kd.yaml",
          "desc": "Single-task derain + KD (all_in_one) -- separates regime from architecture in the KD derain sign reversal"},
    "DERAIN-ONLY-W16": {"norm": {"arch": "student_v3",
                 "use_dcp_prior": True,
                 "use_strip_pool": True,
                 "use_oriented_streak": True,
                 "norm_type": "layernorm2d",
                 "full_res_norm_type": "affine_clamp",
                 "clamp_bound": 8.0,
                 "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
          "config": "configs/train/derain_only_w16.yaml",
          "desc": "Single-task derain, StudentV3 w16, GT-only -- isolates three-task dilution (control: B0V3)"},
    "B0V3": {"norm": {"arch": "student_v3",
                      "use_dcp_prior": True,
                      "use_strip_pool": True,
                      "use_oriented_streak": True,
                      "norm_type": "layernorm2d",
                      "full_res_norm_type": "affine_clamp",
                      "clamp_bound": 8.0,
                      "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
              "config": "configs/train/b0v3.yaml",
              "desc": "Student v3: DCP prior + strip pooling (dehaze) + "
                      "oriented streak filters (derain), GT-only"},
    "B0V2-KD-FEAT": {"norm": {"norm_type": "layernorm2d",
                              "full_res_norm_type": "affine_clamp",
                              "clamp_bound": 8.0,
                              "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
                     "config": "configs/train/b0v2_kd_feat.yaml",
                     "desc": "B0V2 CONTROL: + response+feature KD from all_in_one "
                             "teacher, no degradation-conditioning"},
    # Task-selective KD. DO NOT LAUNCH AS-IS -- see the block in
    # configs/train/b0v2_kd_denoise_only.yaml. The rationale below is WITHDRAWN
    # (2026-09-01): the gaps were leaked pre-correction values, the r's are
    # gone (n=3, min two-tailed p = 0.333), and the "two independent
    # experiments" was TEST07-B, which is NAFNet on synthetic DIV2K and not on
    # this axis at all. Decisively, this arm withholds KD from dehaze on a
    # recorded -1.027 whose corrected value is +0.577 -- the sign is reversed,
    # so it excludes the task KD helps MOST. Corrected effects: dehaze +0.577,
    # denoise +0.144, derain -0.388, i.e. the arm meant kd_tasks:
    # [denoise, dehaze]. Left unchanged: that is a design call, not cleanup.
    #
    # ORIGINAL, RETAINED AS THE RECORD OF WHY IT WAS WRONG:
    # reports/kd_lit_review/review.md finds KD's effect is
    # ordered by the per-task teacher-student gap: it HELPS denoise (gap
    # 0.567dB) and HURTS derain (2.897dB) and dehaze (2.283dB), r = -0.987 /
    # -0.9999 with identical ordering in two independent experiments. This arm
    # gives the teacher a say ONLY on denoise. Identical to B0V2-KD-FEAT in
    # every other respect, so the comparison isolates that one choice.
    "B0V2-KD-DENOISE-ONLY": {"norm": {"norm_type": "layernorm2d",
                                      "full_res_norm_type": "affine_clamp",
                                      "clamp_bound": 8.0,
                                      "enc_clamp_stages": [3],
                                      "deep_clamp_bound": 32.0},
                             "config": "configs/train/b0v2_kd_denoise_only.yaml",
                             "desc": "B0V2 + response+feature KD applied ONLY to "
                                     "denoise samples (capacity-gap prediction)"},
    "B0V2-KD-FEAT-COND": {"norm": {"norm_type": "layernorm2d",
                                   "full_res_norm_type": "affine_clamp",
                                   "clamp_bound": 8.0,
                                   "enc_clamp_stages": [3], "deep_clamp_bound": 32.0,
                                   # THE ONLY ARCHITECTURAL DIFFERENCE FROM
                                   # B0V2-KD-FEAT. Must match the YAML's own
                                   # arch.use_degradation_head key-for-key or
                                   # _apply_yaml_overrides's drift guard raises.
                                   "use_degradation_head": True},
                          "config": "configs/train/b0v2_kd_feat_cond.yaml",
                          "desc": "B0V2 TREATMENT (RETIRED, see "
                                  "reports/kd_feature_multitask/cond_regression.md): "
                                  "FiLM on middle_blks regressed every task -- "
                                  "replaced by B0V2-KD-FEAT-COND-DECFILM"},
    # v2 (reports/kd_feature_multitask/plan_v2_decoder_film.md): replaces
    # B0V2-KD-FEAT-COND above, which regressed by modulating middle_blks --
    # the same tensor feature-KD reads. Identical in every other respect;
    # conditioning moves to the 4 decoder stages instead (PromptIR-style
    # multi-level, decoder-only injection).
    "B0V2-KD-FEAT-COND-DECFILM": {
        "norm": {"norm_type": "layernorm2d",
                "full_res_norm_type": "affine_clamp",
                "clamp_bound": 8.0,
                "enc_clamp_stages": [3], "deep_clamp_bound": 32.0,
                # THE ONLY ARCHITECTURAL DIFFERENCE FROM B0V2-KD-FEAT. Must
                # match the YAML's own arch.use_decoder_degradation_head
                # key-for-key or _apply_yaml_overrides's drift guard raises.
                "use_decoder_degradation_head": True},
        "config": "configs/train/b0v2_kd_feat_cond_decfilm.yaml",
        "desc": "B0V2 TREATMENT v2: B0V2-KD-FEAT + per-decoder-stage FiLM "
                "conditioning (aux_weight=0.1, classifier reads middle_blks "
                "read-only)"},
    # cached_teacher (reports/kd_feature_multitask/plan_cached_teacher.md):
    # same architecture/loss as B0V2-KD-FEAT, but response/latent_pre come
    # from the precomputed 180k-sample pool instead of a live teacher
    # forward every step (~78% of a step's wall-clock time,
    # profile_step_cost.py). No arch-level difference from B0V2-KD-FEAT --
    # use_cached_teacher/cache_dir are distill: config, not arch: -- so the
    # "norm" dict here is identical to B0V2-KD-FEAT's own.
    "B0V2-KD-FEAT-CACHED": {
        "norm": {"norm_type": "layernorm2d",
                "full_res_norm_type": "affine_clamp",
                "clamp_bound": 8.0,
                "enc_clamp_stages": [3], "deep_clamp_bound": 32.0},
        "config": "configs/train/b0v2_kd_feat_cached.yaml",
        "desc": "B0V2-KD-FEAT, speed variant: response/latent_pre from a "
                "precomputed cache instead of a live teacher forward"},
}

#: w16_b8 — the config on which every norm variant is already profiled (arm S).
W16_B8 = dict(width=16, enc_blk_nums=[1, 1, 1, 8], middle_blk_num=2,
              dec_blk_nums=[1, 1, 1, 1])

#: w16_sidd — the M arm after family re-selection on N-F latency. It carries
#: the most full-resolution normalization of any config, which is precisely why
#: it gained most from N-F — and precisely why a quality cost from N-F would
#: show up here first. Hence the M spot-check.
W16_SIDD = dict(width=16, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12,
                dec_blk_nums=[2, 2, 2, 2])

#: Arms that override the default geometry.
ARM_GEOMETRY = {"M-A": W16_SIDD, "M-F": W16_SIDD, "B0": W16_SIDD,
                "B0-QA": W16_SIDD, "B0-FIXC": W16_SIDD, "B0V2": W16_SIDD,
                "M-DEHAZE": W16_SIDD, "M-DEHAZE-KD": W16_SIDD,
                "M-DERAIN": W16_SIDD, "M-DERAIN-KD": W16_SIDD,
                "M-DEHAZE-KD-FREQ": W16_SIDD, "M-DEHAZE-KD-FEAT": W16_SIDD,
                "M-DEHAZE-KD-W05": W16_SIDD, "M-DEHAZE-KD-W20": W16_SIDD,
                "M-DEHAZE-ECA": W16_SIDD, "M-DEHAZE-GROUPNORM": W16_SIDD,
                "B0V3-KD-FEAT": W16_SIDD,
                "S33-K11-CACHED": W16_SIDD,
                "S33-CTRL-CACHED": W16_SIDD,
                "B0V3-KD-K11": W16_SIDD,
                "B0V3-KD-ORI": W16_SIDD,
                "B0V3-KD-ORI-MID": W16_SIDD,
                "S11-W16-DEEP": W16_SIDD,
                "S11-W24": W16_SIDD,
                "S11-W32": W16_SIDD,
                "B0V3M": W16_SIDD,
                "DERAIN-ONLY-KD": W16_SIDD,
                "DERAIN-ONLY-W16": W16_SIDD,
                "B0V3": W16_SIDD,
                "B0V2-KD-DENOISE-ONLY": W16_SIDD,
                "B0V2-KD-FEAT": W16_SIDD, "B0V2-KD-FEAT-COND": W16_SIDD,
                "B0V2-KD-FEAT-COND-DECFILM": W16_SIDD,
                "B0V2-KD-FEAT-CACHED": W16_SIDD}


def _apply_yaml_overrides(cfg: dict, spec: dict, arm: str) -> dict:
    """Fold an arm's reviewed YAML into the resolved config.

    The ablation arms are defined entirely by the ARMS table, but B0 is a
    reviewed, multi-day run whose settings live in a YAML that a supervisor
    reads. Duplicating those constants here is how the two silently drift: the
    run directory would record what ARMS says while the reviewed file says
    something else. So the YAML is the authority for B0's schedule/optim/train
    settings, and any architectural disagreement is an error, not a merge.
    """
    yml = load_yaml(spec["config"])

    arch = yml.get("arch", {})
    for key, want in arch.items():
        got = cfg["model"].get(key)
        if got != want:
            raise ValueError(
                f"arm {arm}: architecture drift between {spec['config']} and "
                f"src/train/train.py — '{key}' is {want!r} in the YAML but "
                f"{got!r} in the resolved config. Fix one; do not merge.")

    # Every section the YAML may carry. `eval` and `distill` were missing here
    # while both were read downstream, so the values existed in the reviewed
    # file, were referenced in the code, and still never met: the dehaze run
    # validated on BSD68 denoising, and the KD run would have loaded no teacher
    # at all and silently trained a duplicate baseline. A section absent from
    # the base config is created rather than skipped -- `eval` and `distill`
    # have no defaults, which is exactly why they were dropped.
    for section in ("data", "optim", "schedule", "train", "loss", "eval", "distill"):
        if section in yml:
            cfg.setdefault(section, {}).update(yml[section])

    # CLI --iters / --batch-size are ablation conveniences. For a reviewed run
    # the YAML wins, so an accidental flag cannot quietly shorten B0.
    cfg["config_source"] = spec["config"]
    return cfg


def build_config(arm: str, iters: int, batch_size: int, lr: float,
                 patch_size: int = 128) -> dict:
    spec = ARMS[arm]
    geometry = ARM_GEOMETRY.get(arm, W16_B8)
    cfg = {
        "arm": arm,
        "description": spec["desc"],
        "model": {**geometry, **spec["norm"]},
        # cache_budget_gb is PER WORKER; unbounded caching converges on
        # num_workers x the decoded training set and exhausts RAM (see
        # src/data/build.py). Arms with a YAML override it from there.
        "data": {"patch_size": patch_size, "batch_size": batch_size,
                 "sigmas": [15, 25, 50], "cache_budget_gb": 0.75},
        "optim": {"name": "adamw", "lr": lr * spec.get("lr_scale", 1.0),
                  "weight_decay": 1e-4, "betas": [0.9, 0.9],
                  "grad_clip": spec.get("grad_clip")},
        "schedule": {"total_iters": iters,
                     "warmup_iters": int(2000 * spec.get("warmup_scale", 1.0)),
                     "min_lr": 1e-6},
        "train": {"ema_decay": 0.999, "amp": True,
                  "accum_steps": spec.get("accum_steps", 1),
                  "val_every": 2000, "ckpt_every": 2000},
        "loss": {"name": "charbonnier", "eps": 1e-3},
        "residual_init": spec.get("residual_init", 0.0),
    }
    if "config" in spec:
        cfg = _apply_yaml_overrides(cfg, spec, arm)
    return cfg


def _assert_eval_sets_resolve(val_root, val_tasks) -> None:
    """Fail fast if any evaluation path resolves to zero readable images.

    Checks through the SAME lister the dataloader uses, so a directory full of
    dangling symlinks fails here rather than at the first validation. Existence
    checks do not catch that: `ls` lists broken links by name.
    """
    import logging

    from src.data.build import _list_images

    log = logging.getLogger(__name__)

    targets = {}
    if val_tasks:
        for task, root in val_tasks.items():
            targets[task] = Path(root)
    elif val_root:
        targets["val"] = Path(val_root)
    if not targets:
        return

    problems = []
    for task, root in targets.items():
        # paired sets keep images under input/; single-dir sets are flat
        probe = (root / "input") if (root / "input").is_dir() else root
        try:
            n = len(_list_images(probe))
        except Exception as e:  # noqa: BLE001 - report, never mask
            problems.append(f"{task}: {probe} -> {type(e).__name__}: {e}")
            continue
        log.info(f"eval set {task}: {n} readable images at {probe}")
        if n == 0:
            listed = sum(1 for _ in probe.iterdir()) if probe.is_dir() else 0
            problems.append(
                f"{task}: {probe} has {listed} directory entries but 0 READABLE "
                f"images (dangling symlinks, or an unreadable format)")
    if problems:
        raise SystemExit(
            "PREFLIGHT FAILED -- evaluation sets do not resolve on this host:\n  "
            + "\n  ".join(problems)
            + "\n\nThis aborts before training rather than at the first "
              "validation, which is where it would otherwise surface after "
              "~40 min of GPU. Copy the missing data to this host and relaunch."
        )


def build_model(cfg: dict):
    """Build the arm's model. Dispatches on the arch key so StudentV3
    (src/models/student_v3.py -- degradation-matched operators, see
    reports/student_v3/design.md) can be selected from a config without
    disturbing the NAFNet path every existing arm relies on. Absent the
    key, behaviour is exactly as before."""
    model_cfg = {k: v for k, v in cfg["model"].items()}
    arch = model_cfg.pop("arch", "nafnet")
    if arch == "student_v3":
        from src.models.student_v3 import StudentV3
        model = StudentV3(**model_cfg)
    elif arch == "student_v3_fl":
        # arm B of the FL ablation: S11 StudentV3 body + FL-V1 field/layer head
        from src.models.fieldlayer import StudentV3FL
        model = StudentV3FL(**model_cfg)
    elif arch == "fieldlayer":
        # reports/field_layer/: invert I = t*J + b + L via a 1/16 affine field + a residual layer
        from src.models.fieldlayer import FieldLayerNet
        model = FieldLayerNet(**model_cfg)
    elif arch == "fold":
        # FOLD-Net (reports/field_layer/v3/ARCH_DESIGN.md): field-over-layer decomposition, pluggable block
        from src.models.fold import FOLDNet
        model = FOLDNet(**model_cfg)
    elif arch == "nafnet":
        model = NAFNet(**model_cfg)
    else:
        raise ValueError(f"Unknown arch {arch!r}. Supported: 'nafnet', 'student_v3', 'student_v3_fl', "
                         "'fieldlayer', 'fold'")
    init = cfg.get("residual_init", 0.0)
    if init:
        # Escalation rung Q-E''': non-zero residual scaling. The reference
        # initialises beta/gamma to zero (identity block); a small positive
        # value gives the residual branches signal from the first step.
        with torch.no_grad():
            for m in model.modules():
                if hasattr(m, "beta") and hasattr(m, "gamma"):
                    m.beta.fill_(init)
                    m.gamma.fill_(init)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 1.5b norm ablation training.")
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--iters", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patch-size", type=int, default=128,
                    help="AdaIR trains at 128 (options.py:15); 256 exceeds 6GB at batch 32")
    ap.add_argument("--lr", type=float, default=1e-3)
    # DELIBERATE exception to YAML authority. num_workers is a machine-specific
    # throughput knob, not a scientific parameter: the dataset seeds its RNG
    # from (base_seed, index) rather than worker id, so the sample stream is
    # worker-count-independent. Verified, not assumed — determinism_check gives
    # a bit-identical fingerprint at 6 and 12 workers. Everything that changes
    # RESULTS still comes from the reviewed YAML and cannot be overridden.
    ap.add_argument("--num-workers", type=int, default=None,
                    help="override dataloader workers (throughput only; proven "
                         "not to change results)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-root", default="runs/1p5b")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", type=int, default=0, metavar="N",
                    help="pre-launch check: run N iterations on the REAL "
                         "resolved config, validating and checkpointing, then "
                         "stop. Everything except the run length is untouched.")
    ap.add_argument("--resume-reason", default="",
                    help="why this run was resumed; recorded in resumes.jsonl")
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg = build_config(args.arm, args.iters, args.batch_size, args.lr,
                       args.patch_size)
    if args.num_workers is not None:
        # Must happen BEFORE create_run_dir: the run directory has to record the
        # value actually used, not the one the YAML suggested.
        cfg["data"]["num_workers"] = args.num_workers
    if args.smoke:
        # Shrink ONLY the length. A smoke test that quietly altered batch size,
        # normalization or the optimiser would validate a config nobody is about
        # to run. Validation and checkpointing stay on, because "does it train"
        # is a weaker question than "does the whole loop work end to end".
        cfg["schedule"]["total_iters"] = args.smoke
        cfg["schedule"]["warmup_iters"] = max(1, args.smoke // 8)
        cfg["train"]["val_every"] = args.smoke
        cfg["train"]["ckpt_every"] = args.smoke
        cfg["smoke_test"] = args.smoke

    paths = load_paths()
    data_root = Path(paths["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root

    run_root = REPO_ROOT / args.out_root / args.arm
    if args.resume:
        run_dir = Path(args.resume).parent
    else:
        run_root.mkdir(parents=True, exist_ok=True)
        run_dir = create_run_dir(run_root, args.arm, config=cfg, seed=args.seed)

    # Clamp telemetry, from config rather than a source edit. This was a local
    # uncommitted change to norms.py on the training host for all of B0-denoise,
    # which means a fresh checkout would have recorded nothing — and the
    # engagement drift it captures is the whole of finding F12. A run's own
    # config.yaml now states whether its clamp diagnostics are real or absent.
    #
    # Costs one .abs().max() and one comparison per clamped norm per forward, so
    # it is off by default and on for the runs that are being watched.
    norms.TRACK_CLAMP_ENGAGEMENT = bool(
        cfg["train"].get("track_clamp_engagement", False))

    # Read from the RESOLVED config, not from args — for a YAML-backed arm the
    # file is authoritative and the CLI defaults no longer describe the run.
    micro_bs = cfg["data"]["batch_size"]
    accum = cfg["train"]["accum_steps"]
    # The loader is consumed one MICRO-batch at a time, and an optimizer step
    # eats `accum` of them, so the sample budget scales with both.
    length = cfg["schedule"]["total_iters"] * accum * micro_bs
    workers = (args.num_workers if args.num_workers is not None
               else cfg["data"]["num_workers"])
    common = dict(batch_size=micro_bs, patch_size=cfg["data"]["patch_size"],
                  sigmas=tuple(cfg["data"]["sigmas"]), num_workers=workers,
                  seed=args.seed, length=length,
                  cache_budget_gb=cfg["data"]["cache_budget_gb"])

    # `mixed_task` decides the training SCOPE, and until F11 no code read it:
    # the loader was hardcoded to denoise while the key sat in the config saying
    # otherwise. It is now load-bearing, and `tasks` is mandatory when it is on —
    # falling back to denoise is exactly the failure that produced B0-denoise.
    if (cfg.get("distill") or {}).get("use_cached_teacher"):
        # cached_teacher (see reports/kd_feature_multitask/plan_cached_teacher.md):
        # reads a precomputed (degraded, clean, response, latent_pre) pool
        # instead of live-sampling + running the teacher every step -- the
        # ~78% of a step's wall-clock time profile_step_cost.py measured for
        # that live forward pass. Cache dir is a portable relative path
        # (repo-root-relative), matching the "no absolute paths in tracked
        # config" rule the rest of this file follows.
        from src.data.cached_teacher_dataset import build_cached_teacher_loader
        cache_dir = cfg["distill"].get("cache_dir")
        if not cache_dir:
            raise ValueError(
                "distill.use_cached_teacher is set but distill.cache_dir is "
                "missing -- nothing to read the cache from.")
        num_batches = cfg["schedule"]["total_iters"] * accum
        loader = build_cached_teacher_loader(
            REPO_ROOT / cache_dir, batch_size=micro_bs,
            num_batches=num_batches, num_workers=workers, seed=args.seed)
    elif cfg["data"]["mixed_task"]:
        tasks = cfg["data"].get("tasks")
        if not tasks:
            raise ValueError(
                "data.mixed_task is true but data.tasks is missing or empty. "
                "List the task roots explicitly (relative to data_root); there "
                "is no default -- see findings F11.")
        # Continuous noise sampling is the F10 fix and applies only to the
        # multi-task path — B0-denoise's discrete {15,25,50} stays exactly as
        # trained so the two remain comparable on the protocol's own sigmas.
        sigma_range = cfg["data"].get("sigma_range")
        loader = build_multitask_loader(
            resolve_task_sources(tasks, data_root),
            sigma_range=tuple(sigma_range) if sigma_range else None,
            clean_prob=cfg["data"].get("clean_prob", 0.0),
            task_weights=cfg["data"].get("task_weights"), **common)
    else:
        loader = build_train_loader([data_root / "Train" / "Denoise"], **common)

    # Validation set(s) from config. A mixed_task run with eval.val_tasks set
    # gets ONE held-out set PER task (kd_feature_multitask B0V2 eval-gap fix
    # — see reports/kd_feature_multitask/plan.md, section 4); everything else
    # keeps the original single val_root/val_task path, defaulting to BSD68
    # so every existing single-task arm is unchanged.
    eval_cfg = cfg.get("eval") or {}
    val_root, val_tasks = None, None
    if cfg["data"].get("mixed_task") and eval_cfg.get("val_tasks"):
        val_tasks = {}
        for task, rel in eval_cfg["val_tasks"].items():
            root = data_root / rel
            if not root.exists():
                raise FileNotFoundError(
                    f"validation set not found for task {task!r}: {root}. "
                    "Fix eval.val_tasks, or create it — a mixed_task run "
                    "missing even one task's held-out set silently produces "
                    "no convergence evidence for that task (the exact gap "
                    "this dict exists to close).")
            val_tasks[task] = root
    else:
        val_rel = eval_cfg.get("val_root")
        val_root = (data_root / val_rel) if val_rel else (
            data_root / "test" / "denoise" / "bsd68")
        if not val_root.exists():
            raise FileNotFoundError(
                f"validation set not found: {val_root}. Set eval.val_root in "
                "the config, or create it — a run with no validation "
                "produces no convergence evidence.")

    model = build_model(cfg)
    # fail fast on unresolvable eval sets -- see _assert_eval_sets_resolve
    _assert_eval_sets_resolve(val_root, val_tasks)

    trainer = Trainer(model, loader, cfg, run_dir, device=args.device,
                      val_root=val_root, val_tasks=val_tasks)
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))
        # A resume reuses the run directory, so config.yaml and git_commit.txt
        # still describe the ORIGINAL launch. Record what is in force from here.
        record_resume(run_dir, cfg, iteration=trainer.state.iteration,
                      reason=args.resume_reason, data_offset=trainer.data_offset)

    trainer.log.info(f"arm {args.arm}: {cfg['description']}")
    trainer.log.info(f"params: {sum(p.numel() for p in model.parameters()):,}")
    state = trainer.train()

    final = state.history[-1] if state.history else {}
    write_metrics(run_dir, {
        "arm": args.arm,
        "description": cfg["description"],
        "iterations": state.iteration,
        "best_psnr": state.best_psnr,
        "final": final,
        "peak_vram_gb": final.get("peak_vram_gb", 0.0),
        "diverged": bool(final.get("diverged")),
    })
    print(json.dumps({"arm": args.arm, "best_psnr": state.best_psnr,
                      "iterations": state.iteration,
                      "peak_vram_gb": final.get("peak_vram_gb", 0.0)}, indent=2))

    # After write_metrics, not inside Trainer.train(): metrics.json does not
    # exist until here, and finish() attaches it as an artifact. Runs both the
    # normal-completion and diverged path, since both return through here.
    trainer.tracker.finish({"diverged": bool(final.get("diverged"))})


if __name__ == "__main__":
    main()
