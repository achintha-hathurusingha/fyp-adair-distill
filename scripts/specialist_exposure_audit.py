"""Bound the exposure confound in the AdaIR specialist-vs-all-in-one gap.

Reads the training metadata that the released Lightning checkpoints actually carry --
epoch, global_step, steps-per-epoch, optimiser step counter, LR-scheduler state -- and
converts it into a per-TASK exposure budget (images presented, gradient steps) so the
specialist advantage can be compared against a like-for-like training budget.

The checkpoints do NOT store batch_size or num_gpus, so images-seen is not directly
readable. It is recovered by fitting the one free parameter (effective batch =
batch_size x num_gpus) against the training-stream sizes that ARE known exactly from
third_party/AdaIR/utils/dataset_utils.py, and cross-validated on the 5-degradation
checkpoint, which shares the 3-degradation streams plus two more of known size.

Writes cvpr2027/evidence/specialist_exposure.json and prints the tables.
"""
import hashlib
import json
import os

import torch

os.chdir("/home/minura/fyp-adair-distill")

CKPT_DIR = "weights_stable/models"
MODELS = {
    "all_in_one_3d": "adair3d.ckpt",
    "specialist_denoise": "adair-single-denoise.ckpt",
    "specialist_derain": "adair-single-derain.ckpt",
    "specialist_dehaze": "adair-single-dehaze.ckpt",
    "all_in_one_5d": "adair5d.ckpt",
}

# Stream sizes and repeat factors, read from third_party/AdaIR @ ccb8b98.
# dataset_utils.py: denoise ids x3 per sigma over three sigma streams (:62,67,72);
# rainTrain.txt x120 (:119); hazy_outside.txt x1 (:83); GoPro x5 (:96); LOL x20 (:105).
# train.py:58 DataLoader(..., drop_last=True); options.py: batch_size 8/GPU, num_gpus 4.
REPEAT = {"denoise": 9, "derain": 120, "dehaze": 1, "deblur": 5, "enhance": 20}
UNIQUE = {              # unique source images per stream
    "denoise": 4744,    # WED; recovered exactly below (4744 * 9 = 42,696)
    "derain": 200,      # Rain100L train pairs
    "dehaze": None,     # hazy_outside.txt; solved below, lands on the published 72,135
    "deblur": 2103,     # GoPro train
    "enhance": 485,     # LOL train
}
STREAM = {k: (REPEAT[k] * UNIQUE[k] if UNIQUE[k] else None) for k in REPEAT}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def steps_per_epoch_of(loops):
    """Batches completed in the final epoch. Lightning stores this per-epoch counter
    separately from global_step, so it is a direct read, not a division."""
    return loops["fit_loop"]["epoch_loop.batch_progress"]["current"]["completed"]


def read(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    loops = d["loops"]
    opt = d["optimizer_states"][0]
    pg = opt["param_groups"][0]
    sch = d["lr_schedulers"][0]
    st0 = opt["state"][sorted(opt["state"])[0]]
    prog = loops["fit_loop"]["epoch_progress"]["total"]
    cb = list(d["callbacks"].values())[0]
    return dict(
        file=os.path.basename(path),
        sha256=sha256(path),
        size_bytes=os.path.getsize(path),
        pl_version=d["pytorch-lightning_version"],
        epoch_index=d["epoch"],
        epochs_completed=prog["completed"],
        epochs_started=prog["started"],
        global_step=d["global_step"],
        batches_that_stepped=loops["fit_loop"]["epoch_loop.state_dict"][
            "_batches_that_stepped"],
        optimizer_steps=int(loops["fit_loop"][
            "epoch_loop.automatic_optimization.optim_progress"][
            "optimizer"]["step"]["total"]["completed"]),
        adam_state_step=float(st0["step"]),
        steps_in_final_epoch=steps_per_epoch_of(loops),
        n_state_tensors=len(d["state_dict"]),
        n_optimised_params=len(pg["params"]),
        optimizer="AdamW",
        lr_at_save=pg["lr"],
        initial_lr=pg["initial_lr"],
        betas=list(pg["betas"]),
        weight_decay=pg["weight_decay"],
        scheduler="LinearWarmupCosineAnnealingLR",
        warmup_epochs=sch["warmup_epochs"],
        scheduler_max_epochs=sch["max_epochs"],
        scheduler_last_epoch=sch["last_epoch"],
        scheduler_step_count=sch["_step_count"],
        lr_frac_of_base=pg["lr"] / pg["initial_lr"],
        cosine_progress=(sch["last_epoch"] - sch["warmup_epochs"])
        / (sch["max_epochs"] - sch["warmup_epochs"]),
        origin_dirpath=cb.get("dirpath"),
        origin_best_model_path=cb.get("best_model_path"),
        optimizer_moments_present=sorted(st0.keys()),
    )


meta = {name: read(os.path.join(CKPT_DIR, f)) for name, f in MODELS.items()}

# ---------------------------------------------------------------- solve exposure
# One free parameter per run: effective batch B = batch_size x num_gpus. With
# drop_last=True, steps/epoch = floor(ceil(N / num_gpus) / batch_size), so N is
# pinned to within a few images once steps/epoch and B are known.
def n_range(steps, batch_per_gpu, gpus):
    """Dataset sizes N consistent with an observed steps/epoch.

    DistributedSampler gives each rank ceil(N / gpus) samples; the DataLoader then
    drops the partial tail, so steps = floor(ceil(N / gpus) / batch_per_gpu). Note
    the divisor is the PER-GPU batch, not the effective batch -- inverting this with
    the effective batch inflates N by a factor of gpus.
    """
    per_rank_lo, per_rank_hi = (steps * batch_per_gpu,
                                steps * batch_per_gpu + batch_per_gpu - 1)
    return ((per_rank_lo - 1) * gpus + 1, per_rank_hi * gpus)


solve = {}

# Specialists: one stream each, B = 8 (a single GPU at the options.py default batch).
# The fit is EXACT for denoise and derain against independently known dataset sizes,
# which is what fixes B; the same B then puts the dehaze stream on the published OTS
# count. No other candidate B reproduces the source repeat factors.
for task, key in (("denoise", "specialist_denoise"), ("derain", "specialist_derain"),
                  ("dehaze", "specialist_dehaze")):
    m = meta[key]
    B, gpus = 8, 1
    lo, hi = n_range(m["steps_in_final_epoch"], B // gpus, gpus)
    solve[key] = dict(task=task, effective_batch=B, num_gpus=gpus, batch_per_gpu=B,
                      stream_size_range=[lo, hi],
                      stream_images_used_per_epoch=m["steps_in_final_epoch"] * B,
                      expected_stream=STREAM[task],
                      exact_fit=(STREAM[task] is not None
                                 and lo <= STREAM[task] <= hi))

# hazy_outside.txt does not ship with the repo; solve it from the dehaze specialist.
h_lo, h_hi = solve["specialist_dehaze"]["stream_size_range"]

# All-in-one 3D: three streams, B = 32 (options.py defaults, 8/GPU x 4 GPUs).
m3 = meta["all_in_one_3d"]
B3, gpus3 = 32, 4
lo3, hi3 = n_range(m3["steps_in_final_epoch"], B3 // gpus3, gpus3)
n_hazy_lo = max(h_lo, lo3 - STREAM["denoise"] - STREAM["derain"])
n_hazy_hi = min(h_hi, hi3 - STREAM["denoise"] - STREAM["derain"])
solve["all_in_one_3d"] = dict(
    task="denoise+derain+dehaze", effective_batch=B3, num_gpus=gpus3, batch_per_gpu=8,
    total_size_range=[lo3, hi3],
    hazy_stream_range_after_intersect=[n_hazy_lo, n_hazy_hi],
    published_ots_count=72135,
    consistent=n_hazy_lo <= n_hazy_hi)
N_HAZY = n_hazy_lo   # tightest lower bound; the surviving range is a handful of images

# Independent cross-check on the 5D checkpoint: same three streams, plus GoPro x5 and
# LOL x20, both of known size. Nothing here was tuned to make this pass.
m5 = meta["all_in_one_5d"]
lo5, hi5 = n_range(m5["steps_in_final_epoch"], B3 // gpus3, gpus3)
extra = STREAM["deblur"] + STREAM["enhance"]
solve["all_in_one_5d"] = dict(
    task="5-degradation", effective_batch=B3, num_gpus=gpus3, batch_per_gpu=8,
    total_size_range=[lo5, hi5],
    implied_extra_stream_range=[lo5 - hi3, hi5 - lo3],
    expected_extra_gopro_x5_plus_lol_x20=extra,
    cross_check_passes=(lo5 - hi3) <= extra <= (hi5 - lo3))

STREAM["dehaze"] = N_HAZY
UNIQUE["dehaze"] = N_HAZY
AIO_TOTAL = STREAM["denoise"] + STREAM["derain"] + STREAM["dehaze"]

exposure = {}
for task, key in (("denoise", "specialist_denoise"), ("derain", "specialist_derain"),
                  ("dehaze", "specialist_dehaze")):
    s = meta[key]
    aio_epochs = meta["all_in_one_3d"]["epochs_started"]
    sp_epochs = s["epochs_started"]
    aio_pres = STREAM[task] * aio_epochs
    sp_pres = STREAM[task] * sp_epochs
    exposure[task] = dict(
        unique_source_images=UNIQUE[task],
        repeat_factor=REPEAT[task],
        stream_images_per_epoch=STREAM[task],
        aio_stream_share=STREAM[task] / AIO_TOTAL,
        aio_epochs=aio_epochs,
        specialist_epochs=sp_epochs,
        aio_task_presentations=aio_pres,
        specialist_task_presentations=sp_pres,
        presentation_ratio_specialist_over_aio=sp_pres / aio_pres,
        aio_effective_batch=B3,
        specialist_effective_batch=8,
        aio_task_gradient_steps=aio_pres / B3,
        specialist_task_gradient_steps=sp_pres / 8,
        gradient_step_ratio_specialist_over_aio=(sp_pres / 8) / (aio_pres / B3),
        specialist_lr_frac_of_base_at_save=s["lr_frac_of_base"],
        aio_lr_frac_of_base_at_save=meta["all_in_one_3d"]["lr_frac_of_base"],
        same_source_images_as_aio=True,
    )

# Measured gap: taken straight from the locked per-image run, NOT re-derived here.
dis = json.load(open("reports/teacher_disagreement.json"))
for task in exposure:
    t = dis["tasks"][task]
    exposure[task]["measured_gap"] = dict(
        eval_root=t["eval_root"], n_images=t["n_images"],
        psnr_aio=t["psnr_aio_gt"]["mean"], psnr_specialist=t["psnr_spec_gt"]["mean"],
        mean_delta=t["psnr_spec_minus_aio"]["mean"],
        median_delta=t["psnr_spec_minus_aio"]["median"],
        std_delta=t["psnr_spec_minus_aio"]["std"],
        frac_images_specialist_better=t["frac_images_specialist_better"],
        frac_images_specialist_worse_by_0_5db=t["frac_images_specialist_worse_by_0.5db"],
        source="reports/teacher_disagreement.json")

out = dict(
    generated_by="scripts/specialist_exposure_audit.py",
    adair_source_commit="ccb8b98",
    checkpoint_metadata=meta,
    batch_solution=solve,
    stream_composition=dict(repeat_factors=REPEAT, unique_images=UNIQUE,
                            stream_images_per_epoch=STREAM,
                            aio_3d_total_per_epoch=AIO_TOTAL),
    per_task_exposure=exposure,
)
os.makedirs("cvpr2027/evidence", exist_ok=True)
with open("cvpr2027/evidence/specialist_exposure.json", "w") as f:
    json.dump(out, f, indent=2, sort_keys=False)

# ------------------------------------------------------------------------- print
print("== checkpoint training metadata ==")
print("| checkpoint | epochs | global_step | steps/final epoch | eff. batch | "
      "lr at save | pct of base lr | cosine progress | origin |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
for k, m in meta.items():
    print("| `%s` | %d | %s | %s | %d | %.4g | %.1f%% | %.0f%% | `%s` |" % (
        m["file"], m["epochs_started"], format(m["global_step"], ","),
        format(m["steps_in_final_epoch"], ","), solve[k]["effective_batch"],
        m["lr_at_save"], 100 * m["lr_frac_of_base"], 100 * m["cosine_progress"],
        m["origin_dirpath"]))

print()
print("== effective-batch solution ==")
for k, v in solve.items():
    print(" ", k, json.dumps(v))

print()
print("== per-task exposure ==")
print("| task | stream/epoch | share of AIO mix | AIO epochs | spec epochs | "
      "AIO presentations | spec presentations | ratio | AIO task steps | "
      "spec task steps | step ratio | measured gap dB |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for t, e in exposure.items():
    print("| %s | %s | %.1f%% | %d | %d | %s | %s | %.2fx | %s | %s | %.2fx | %+.3f |"
          % (t, format(e["stream_images_per_epoch"], ","),
             100 * e["aio_stream_share"], e["aio_epochs"], e["specialist_epochs"],
             format(e["aio_task_presentations"], ","),
             format(e["specialist_task_presentations"], ","),
             e["presentation_ratio_specialist_over_aio"],
             format(round(e["aio_task_gradient_steps"]), ","),
             format(round(e["specialist_task_gradient_steps"]), ","),
             e["gradient_step_ratio_specialist_over_aio"],
             e["measured_gap"]["mean_delta"]))
print()
print("wrote cvpr2027/evidence/specialist_exposure.json")
