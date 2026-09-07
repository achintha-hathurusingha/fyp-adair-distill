"""Measure how much the all-in-one AdaIR teacher and the single-task AdaIR
specialists actually DISAGREE, per degradation, on our leak-free test sets.

WHY THIS MEASUREMENT EXISTS
---------------------------
We distil from ONE all-in-one teacher (``adair3d.ckpt``). Three released
single-task specialists also exist. The recurring proposal is multi-teacher KD:
route each degradation to its own specialist and give the student a
task-matched target.

The ceiling on any such gain is not the specialists' own PSNR. It is the
DISAGREEMENT between the two teachers' *outputs on the same input*. Response KD
regresses the student onto a teacher's output tensor; if ``T_aio(x)`` and
``T_spec(x)`` are near-identical images, swapping one for the other changes the
regression target by nothing, and multi-teacher KD cannot help *regardless of
how much better the specialist scores against ground truth*. A specialist can
beat the all-in-one by +0.5 dB vs GT while producing an output that sits 45 dB
away from the all-in-one's — those two facts are compatible and only the second
one bounds what KD can transfer.

So the headline number here is ``PSNR(T_aio(x), T_spec(x))`` — one teacher's
output scored against the other's as if it were ground truth. High = they agree
= no headroom. This is measured alongside, not instead of, each teacher's own
score against GT, so the two questions stay separable.

WHAT IS COMPUTED, PER TASK
--------------------------
1. ``PSNR(T_aio, GT)``   — must reproduce 31.2534 / 38.6412 / 30.0719.
2. ``PSNR(T_spec, GT)``  — the specialist's own quality.
3. ``PSNR(T_aio, T_spec)`` + mean-absolute-difference — THE KEY NUMBER, with
   its full per-image distribution (min/quartiles/max), because a mean over a
   set where two images carry all the disagreement is a lie.
4. Spatial concentration of the disagreement inside each image: what share of
   the total |difference| mass lives in the top 1% / top 10% of pixels.
5. ``PSNR(student, GT)`` and ``PSNR(student, T_aio)`` per image, so we can ask
   whether the teachers disagree precisely where the student is weakest
   (Spearman rank correlation) — and how the teacher-teacher distance compares
   to the distance the student still has to travel to reach teacher #1 at all.

RIGOUR NOTES
------------
* Leak-free eval sets ONLY: ``test/denoise/bsd68`` (3 sigmas, as the harness
  does), ``test/derain/rain100L``, ``test/dehaze/sots_clean``. The ``demo``
  sets are carved from training data (+1.08 dB derain, +4.57 dB dehaze) and are
  never touched here.
* Every metric goes through ``src/eval/metrics.psnr_ssim`` with
  ``ADAIR_DEFAULT``, the same conventions as every other number in the project.
  Teacher-vs-teacher PSNR therefore clips BOTH images to [0,1] exactly as a
  vs-GT score does, which also makes the choice of "reference" immaterial
  (the metric is symmetric under it).
* ``src/eval/specialist_gap.py`` cannot be reused: it looks for
  ``adair-single-*.pth`` in ``data/ckpt/inference`` (the files are ``.ckpt`` in
  ``weights_stable/models``) and its ``build_tasks`` helper looks for
  ``test/derain/Rain100L`` with a capital L. It has never run successfully.
  Checkpoints here are resolved through ``src/utils/config.teacher_checkpoint``,
  which reads ``configs/paths.local.yaml``.

Usage::

    python scripts/teacher_disagreement.py [--limit N] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/minura/fyp-adair-distill")

from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr_ssim
from src.models.student_v3 import build_student_v3
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.utils.seeding import seed_everything

REPO = Path("/home/minura/fyp-adair-distill")

#: Leak-free eval roots. NEVER test/derain/demo or test/dehaze/demo.
EVAL_ROOTS = {
    "denoise": "test/denoise/bsd68",
    "derain": "test/derain/rain100L",
    "dehaze": "test/dehaze/sots_clean",
}
DENOISE_SIGMAS = (15, 25, 50)

#: Published/verified all-in-one teacher numbers we must reproduce (2026-09-03).
REFERENCE_AIO = {"denoise": 31.2534, "derain": 38.6412, "dehaze": 30.0719}

#: Flagship student, for the "does disagreement track student weakness" probe.
STUDENT_RUN = "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017"


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def spread(values: list[float]) -> dict:
    """Never report a mean without its spread."""
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "p10": _pct(a, 10),
        "p25": _pct(a, 25),
        "median": _pct(a, 50),
        "p75": _pct(a, 75),
        "p90": _pct(a, 90),
        "max": float(a.max()),
    }


def spearman(x: list[float], y: list[float]) -> float:
    """Rank correlation, ties averaged. Implemented here so the script has no
    scipy dependency (the training envs must not be modified)."""
    def rank(v):
        a = np.asarray(v, dtype=np.float64)
        order = a.argsort()
        r = np.empty(a.size, dtype=np.float64)
        r[order] = np.arange(a.size, dtype=np.float64)
        # average ties
        _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
        sums = np.zeros(cnt.size)
        np.add.at(sums, inv, r)
        return (sums / cnt)[inv]
    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def pearson(x: list[float], y: list[float]) -> float:
    a = np.asarray(x, float) - np.mean(x)
    b = np.asarray(y, float) - np.mean(y)
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def hwc(t: torch.Tensor) -> np.ndarray:
    """NCHW (N=1) float tensor -> HWC float64 numpy."""
    return np.transpose(t[0].detach().cpu().numpy().astype(np.float64), (1, 2, 0))


def run_model(model, x: torch.Tensor, tiled_fallback) -> torch.Tensor:
    try:
        return model(x)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if tiled_fallback is None:
            raise
        return tiled_fallback(x)


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Spatial distribution of |a - b|, in 0-255 units, plus concentration."""
    d = np.abs(np.clip(a, 0, 1) - np.clip(b, 0, 1)).mean(axis=2) * 255.0
    flat = np.sort(d.ravel())[::-1]
    total = flat.sum()
    n = flat.size
    top1 = max(1, int(round(n * 0.01)))
    top10 = max(1, int(round(n * 0.10)))
    return {
        "mad255": float(d.mean()),
        "p50_255": float(np.percentile(d, 50)),
        "p90_255": float(np.percentile(d, 90)),
        "p99_255": float(np.percentile(d, 99)),
        "max255": float(d.max()),
        "mass_frac_top1pct_px": float(flat[:top1].sum() / total) if total > 0 else 0.0,
        "mass_frac_top10pct_px": float(flat[:top10].sum() / total) if total > 0 else 0.0,
    }


def load_student(device: str):
    """EMA weights from the flagship arm's final checkpoint — validation in
    src/train/trainer.py scores EMA weights, so anything else would not be the
    model whose PSNR the comparison table reports."""
    run = REPO / STUDENT_RUN
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ck = torch.load(run / "last.pth", map_location="cpu", weights_only=False)
    model = build_student_v3(cfg["model"]).to(device).eval()
    ema = ck["ema"]
    base = model.state_dict()
    merged = {k: (ema[k].to(base[k].dtype) if k in ema else v)
              for k, v in base.items()}
    missing = [k for k in base if k not in ema and base[k].dtype.is_floating_point]
    model.load_state_dict(merged, strict=True)
    model.requires_grad_(False)
    return model, {
        "run": STUDENT_RUN,
        "iteration": int(ck.get("iteration", -1)),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "ema_keys_missing": missing,
    }


def add_derived(out: dict) -> None:
    """Post-hoc analysis over the per-image records. Split out from the
    inference loop so it can be re-run via ``--from-json`` without spending
    another GPU-hour.

    The key addition is a DIFFICULTY CONTROL. A raw correlation between
    ``PSNR(student,GT)`` and ``PSNR(T_aio,T_spec)`` is inflated by a confound
    that has nothing to do with teachers: hard images have low PSNR for
    *everything* measured on them. Correlating the student's RELATIVE weakness
    (``PSNR(student,GT) - PSNR(T_aio,GT)``, i.e. how far behind the teacher it
    is on that image) against the disagreement removes that shared difficulty
    to first order. If the raw rho is large and the controlled one collapses,
    the apparent "disagreement lands where the student is weak" finding was
    just image difficulty.
    """
    for task, d in out["tasks"].items():
        pi = d["per_image"]
        if "psnr_student_gt" not in pi[0]:
            continue
        agree = [r["psnr_aio_vs_spec"] for r in pi]
        rel_weak = [r["psnr_student_gt"] - r["psnr_aio_gt"] for r in pi]
        spec_adv = [r["psnr_spec_minus_aio"] for r in pi]
        aio_gt = [r["psnr_aio_gt"] for r in pi]
        c = d["correlation_student_weakness_vs_teacher_agreement"]
        c["difficulty_control"] = {
            "note": ("rho between the teachers' agreement and the student's "
                     "RELATIVE deficit vs T_aio on the same image. Near zero "
                     "means the raw rho above was image difficulty, not a "
                     "student-specific weakness the specialists could fix."),
            "spearman_rho_agreement_vs_student_deficit": spearman(rel_weak, agree),
            "spearman_rho_agreement_vs_image_difficulty": spearman(aio_gt, agree),
        }
        c["spearman_rho_agreement_vs_specialist_advantage"] = spearman(
            spec_adv, agree)

        # Which images carry the disagreement.
        worst = sorted(pi, key=lambda r: r["psnr_aio_vs_spec"])[:5]
        d["worst_disagreement_images"] = [
            {k: r[k] for k in ("name", "subset", "psnr_aio_vs_spec",
                               "psnr_aio_gt", "psnr_spec_gt",
                               "psnr_spec_minus_aio", "tt_mad255")}
            for r in worst]
        # How many images would a specialist actually IMPROVE on?
        d["frac_images_specialist_better"] = float(
            np.mean([1.0 if r["psnr_spec_minus_aio"] > 0 else 0.0 for r in pi]))
        d["frac_images_specialist_worse_by_0.5db"] = float(
            np.mean([1.0 if r["psnr_spec_minus_aio"] < -0.5 else 0.0 for r in pi]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-json", action="store_true",
                    help="skip inference; recompute derived stats and the "
                         "markdown from an existing results JSON")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None,
                    help="debug only: cap images per (task, sigma)")
    ap.add_argument("--no-student", action="store_true")
    ap.add_argument("--out-json", default="reports/teacher_disagreement.json")
    ap.add_argument("--out-md", default="cvpr2027/evidence/teacher_disagreement.md")
    args = ap.parse_args()

    if args.from_json:
        jp = REPO / args.out_json
        out = json.loads(jp.read_text())
        add_derived(out)
        jp.write_text(json.dumps(out, indent=2))
        write_markdown(out, REPO / args.out_md)
        print(f"[rewrite] {jp}\n[rewrite] {REPO / args.out_md}")
        return

    seed_everything(0)
    dev = args.device
    data_root = Path(yaml.safe_load((REPO / "configs/paths.local.yaml").read_text())["data_root"])

    print(f"[load] all-in-one: {teacher_checkpoint('all_in_one')}", flush=True)
    aio = load_teacher(teacher_checkpoint("all_in_one"), device=dev)
    print(f"       params={aio.n_params:,}", flush=True)

    student = None
    student_meta = None
    if not args.no_student:
        student, student_meta = load_student(dev)
        print(f"[load] student: {student_meta['run']} iter={student_meta['iteration']} "
              f"params={student_meta['n_params']:,}", flush=True)

    out = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": dev,
        "metric_config": {f: getattr(ADAIR_DEFAULT, f)
                          for f in ADAIR_DEFAULT.__dataclass_fields__},
        "checkpoints": {
            "all_in_one": str(teacher_checkpoint("all_in_one")),
            "denoise": str(teacher_checkpoint("denoise")),
            "derain": str(teacher_checkpoint("derain")),
            "dehaze": str(teacher_checkpoint("dehaze")),
        },
        "eval_roots": {k: str(data_root / v) for k, v in EVAL_ROOTS.items()},
        "reference_aio_psnr": REFERENCE_AIO,
        "student": student_meta,
        "tasks": {},
    }

    for task, rel in EVAL_ROOTS.items():
        spec_path = teacher_checkpoint(task)
        print(f"\n[{task}] specialist: {spec_path.name}", flush=True)
        spec = load_teacher(spec_path, device=dev)
        assert spec.n_params == aio.n_params, "specialist/all-in-one arch mismatch"

        if task == "denoise":
            subsets = [(f"sigma{s}", build_dataset("denoise", data_root / rel,
                                                   sigma=s, seed_mode="filename"))
                       for s in DENOISE_SIGMAS]
        else:
            subsets = [("all", build_dataset(task, data_root / rel))]

        per_image = []
        for sub_name, ds in subsets:
            t0 = time.time()
            for i, (name, deg, gt) in enumerate(ds):
                if args.limit and i >= args.limit:
                    break
                x = deg.unsqueeze(0).to(dev)
                g = hwc(gt.unsqueeze(0))

                ya = hwc(run_model(aio, x, aio.forward_tiled))
                ys = hwc(run_model(spec, x, spec.forward_tiled))

                p_aio, s_aio = psnr_ssim(ya, g, ADAIR_DEFAULT)
                p_spec, s_spec = psnr_ssim(ys, g, ADAIR_DEFAULT)
                # THE KEY NUMBER: specialist output in the "reference" slot.
                p_tt, s_tt = psnr_ssim(ya, ys, ADAIR_DEFAULT)

                rec = {
                    "name": name, "subset": sub_name,
                    "h": int(g.shape[0]), "w": int(g.shape[1]),
                    "psnr_aio_gt": p_aio, "ssim_aio_gt": s_aio,
                    "psnr_spec_gt": p_spec, "ssim_spec_gt": s_spec,
                    "psnr_spec_minus_aio": p_spec - p_aio,
                    "psnr_aio_vs_spec": p_tt, "ssim_aio_vs_spec": s_tt,
                }
                rec.update({f"tt_{k}": v for k, v in diff_stats(ya, ys).items()})

                if student is not None:
                    yst = hwc(run_model(student, x, None))
                    p_st_gt, _ = psnr_ssim(yst, g, ADAIR_DEFAULT)
                    p_st_aio, _ = psnr_ssim(yst, ya, ADAIR_DEFAULT)
                    p_st_spec, _ = psnr_ssim(yst, ys, ADAIR_DEFAULT)
                    rec.update({"psnr_student_gt": p_st_gt,
                                "psnr_student_vs_aio": p_st_aio,
                                "psnr_student_vs_spec": p_st_spec})
                per_image.append(rec)
                if (i + 1) % 25 == 0:
                    print(f"  {task}/{sub_name} {i+1} imgs "
                          f"({time.time()-t0:.0f}s)", flush=True)
            print(f"  {task}/{sub_name} done: {sum(1 for r in per_image if r['subset']==sub_name)}"
                  f" images in {time.time()-t0:.0f}s", flush=True)

        del spec
        torch.cuda.empty_cache()

        # ---- aggregate ----
        def col(k):
            return [r[k] for r in per_image if k in r]

        agg = {
            "n_images": len(per_image),
            "n_unique_files": len({r["name"] for r in per_image}),
            "eval_root": str(data_root / rel),
            "specialist_ckpt": spec_path.name,
            "psnr_aio_gt": spread(col("psnr_aio_gt")),
            "psnr_spec_gt": spread(col("psnr_spec_gt")),
            "psnr_spec_minus_aio": spread(col("psnr_spec_minus_aio")),
            "psnr_aio_vs_spec": spread(col("psnr_aio_vs_spec")),
            "ssim_aio_vs_spec": spread(col("ssim_aio_vs_spec")),
            "mad255_aio_vs_spec": spread(col("tt_mad255")),
            "p99_255_aio_vs_spec": spread(col("tt_p99_255")),
            "max255_aio_vs_spec": spread(col("tt_max255")),
            "mass_frac_top1pct_px": spread(col("tt_mass_frac_top1pct_px")),
            "mass_frac_top10pct_px": spread(col("tt_mass_frac_top10pct_px")),
        }
        # set-level PSNR (aggregate MSE) as a cross-check on the per-image mean
        mse = np.array([10 ** (-p / 10.0) for p in col("psnr_aio_vs_spec")])
        agg["psnr_aio_vs_spec_pooled"] = float(-10 * np.log10(mse.mean()))
        # how concentrated across IMAGES: share of total tt error mass in worst 10%
        order = np.argsort(mse)[::-1]
        k = max(1, int(round(len(mse) * 0.10)))
        agg["tt_error_share_worst_10pct_images"] = float(mse[order[:k]].sum() / mse.sum())
        k25 = max(1, int(round(len(mse) * 0.25)))
        agg["tt_error_share_worst_25pct_images"] = float(mse[order[:k25]].sum() / mse.sum())

        if task == "denoise":
            agg["by_sigma"] = {}
            for s in DENOISE_SIGMAS:
                sub = [r for r in per_image if r["subset"] == f"sigma{s}"]
                agg["by_sigma"][f"sigma{s}"] = {
                    "n": len(sub),
                    "psnr_aio_gt": float(np.mean([r["psnr_aio_gt"] for r in sub])),
                    "psnr_spec_gt": float(np.mean([r["psnr_spec_gt"] for r in sub])),
                    "psnr_aio_vs_spec": spread([r["psnr_aio_vs_spec"] for r in sub]),
                    "mad255": float(np.mean([r["tt_mad255"] for r in sub])),
                }

        if student is not None:
            agg["psnr_student_gt"] = spread(col("psnr_student_gt"))
            agg["psnr_student_vs_aio"] = spread(col("psnr_student_vs_aio"))
            agg["psnr_student_vs_spec"] = spread(col("psnr_student_vs_spec"))
            agg["correlation_student_weakness_vs_teacher_agreement"] = {
                "note": ("both are per-image PSNR: agreement = PSNR(T_aio,T_spec), "
                         "student = PSNR(student,GT). POSITIVE rho => teachers "
                         "agree MORE where the student is already strong, i.e. "
                         "disagreement is concentrated on the student's hard images."),
                "spearman_rho": spearman(col("psnr_student_gt"), col("psnr_aio_vs_spec")),
                "pearson_r": pearson(col("psnr_student_gt"), col("psnr_aio_vs_spec")),
                "spearman_rho_student_vs_aio_gap": spearman(
                    col("psnr_student_vs_aio"), col("psnr_aio_vs_spec")),
            }
            # headroom framing: teacher-teacher distance vs student-teacher distance
            agg["headroom_db_student_to_aio_minus_tt"] = (
                float(np.mean(col("psnr_aio_vs_spec")) - np.mean(col("psnr_student_vs_aio"))))

        # reference check, loudly
        ref = REFERENCE_AIO[task]
        got = agg["psnr_aio_gt"]["mean"]
        agg["reference_check"] = {
            "expected_psnr_aio_gt": ref, "measured": got, "delta": got - ref,
            "matches_within_0.01dB": bool(abs(got - ref) <= 0.01),
        }
        if abs(got - ref) > 0.01:
            print(f"  *** MISMATCH {task}: all-in-one measured {got:.4f}, "
                  f"expected {ref:.4f} (delta {got-ref:+.4f} dB) ***", flush=True)

        agg["per_image"] = per_image
        out["tasks"][task] = agg
        print(f"  [{task}] n={agg['n_images']}  aio-vs-GT {got:.4f}  "
              f"spec-vs-GT {agg['psnr_spec_gt']['mean']:.4f}  "
              f"AGREEMENT PSNR(aio,spec) {agg['psnr_aio_vs_spec']['mean']:.3f} dB "
              f"[{agg['psnr_aio_vs_spec']['min']:.2f}..{agg['psnr_aio_vs_spec']['max']:.2f}]  "
              f"MAD {agg['mad255_aio_vs_spec']['mean']:.3f}/255", flush=True)

    add_derived(out)
    jp = REPO / args.out_json
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(out, indent=2))
    print(f"\n[write] {jp}", flush=True)

    write_markdown(out, REPO / args.out_md)
    print(f"[write] {REPO / args.out_md}", flush=True)


def write_markdown(out: dict, path: Path) -> None:
    L = []
    A = L.append
    A("# Teacher disagreement: all-in-one AdaIR vs single-task specialists")
    A("")
    A(f"Generated {out['generated']} on devon ({out['device']}) by "
      "`scripts/teacher_disagreement.py`.")
    A("")
    A("**Question.** Would per-degradation specialist teachers give the student a "
      "better distillation target than the single all-in-one teacher we use now?")
    A("")
    A("**Why this is the right measurement.** Response KD regresses the student "
      "onto the teacher's *output tensor*. The ceiling on any multi-teacher gain "
      "is therefore the distance between `T_aio(x)` and `T_spec(x)` on the same "
      "input — not the specialists' own PSNR against ground truth. If the two "
      "teachers emit near-identical images, swapping one for the other changes "
      "nothing the student can learn from.")
    A("")
    A("Leak-free eval sets only (`bsd68`, `rain100L`, `sots_clean`); the `demo` "
      "sets are carved from training data and are not used anywhere here. All "
      "metrics via `src/eval/metrics.psnr_ssim` with `ADAIR_DEFAULT` (RGB, "
      "data_range 1.0, both inputs clipped to [0,1], no border crop), the same "
      "harness every other number in this project uses.")
    A("")
    A("## 1. Reference check — does the all-in-one teacher reproduce?")
    A("")
    A("| task | n images | measured PSNR(T_aio, GT) | expected | delta |")
    A("|---|---:|---:|---:|---:|")
    for t, d in out["tasks"].items():
        rc = d["reference_check"]
        flag = "" if rc["matches_within_0.01dB"] else "  **MISMATCH**"
        A(f"| {t} | {d['n_images']} | {rc['measured']:.4f} | "
          f"{rc['expected_psnr_aio_gt']:.4f} | {rc['delta']:+.4f}{flag} |")
    A("")
    A("`denoise` n counts BSD68 x 3 sigmas (15/25/50), matching the harness that "
      "produced the reference number.")
    A("")
    A("## 2. THE KEY NUMBER — agreement between the two teachers")
    A("")
    A("`PSNR(T_aio(x), T_spec(x))`, one teacher's output scored against the "
      "other's as if it were ground truth. Higher = they agree = less headroom.")
    A("")
    A("| task | n | agreement PSNR mean | std | min | p25 | median | p75 | max | MAD (/255) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t, d in out["tasks"].items():
        s = d["psnr_aio_vs_spec"]
        m = d["mad255_aio_vs_spec"]
        A(f"| {t} | {d['n_images']} | **{s['mean']:.3f}** | {s['std']:.3f} | "
          f"{s['min']:.2f} | {s['p25']:.2f} | {s['median']:.2f} | {s['p75']:.2f} | "
          f"{s['max']:.2f} | {m['mean']:.3f} |")
    A("")
    A("Context for reading these: the two teachers' own scores against ground "
      "truth are 30-39 dB. Any agreement PSNR far ABOVE those values means the "
      "teachers are closer to each other than either is to the truth.")
    A("")
    A("## 3. Each teacher against ground truth")
    A("")
    A("| task | n | PSNR(T_aio,GT) | PSNR(T_spec,GT) | specialist advantage (mean) | std | min | max |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for t, d in out["tasks"].items():
        g = d["psnr_spec_minus_aio"]
        A(f"| {t} | {d['n_images']} | {d['psnr_aio_gt']['mean']:.4f} | "
          f"{d['psnr_spec_gt']['mean']:.4f} | **{g['mean']:+.3f}** | {g['std']:.3f} | "
          f"{g['min']:+.2f} | {g['max']:+.2f} |")
    A("")
    A("> Confound that must travel with the specialist-advantage column: the "
      "released specialists were trained on task-specific protocols (differing "
      "epochs/steps/steps-per-epoch — see `reports/checkpoint_audit.md`), so it "
      "mixes specialisation with a different training run.")
    A("")
    A("## 4. Where the disagreement lives")
    A("")
    A("### Across images")
    A("")
    A("| task | share of total teacher-teacher error in worst 10% of images | worst 25% |")
    A("|---|---:|---:|")
    for t, d in out["tasks"].items():
        A(f"| {t} | {d['tt_error_share_worst_10pct_images']*100:.1f}% | "
          f"{d['tt_error_share_worst_25pct_images']*100:.1f}% |")
    A("")
    A("An evenly-spread set would put ~10% / ~25% in those columns.")
    A("")
    A("### Within images (spatial)")
    A("")
    A("Mean over images of the per-pixel |difference| distribution, 0-255 units, "
      "plus what fraction of the total difference mass sits in the hottest pixels.")
    A("")
    A("| task | MAD | p50 | p90 | p99 | max | mass in top 1% px | mass in top 10% px |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for t, d in out["tasks"].items():
        pi = d["per_image"]
        def mm(k):
            return float(np.mean([r[k] for r in pi]))
        A(f"| {t} | {mm('tt_mad255'):.3f} | {mm('tt_p50_255'):.3f} | "
          f"{mm('tt_p90_255'):.3f} | {mm('tt_p99_255'):.3f} | {mm('tt_max255'):.2f} | "
          f"{d['mass_frac_top1pct_px']['mean']*100:.1f}% | "
          f"{d['mass_frac_top10pct_px']['mean']*100:.1f}% |")
    A("")
    if out["tasks"]["denoise"].get("by_sigma"):
        A("### Denoise, by sigma")
        A("")
        A("| sigma | n | PSNR(T_aio,GT) | PSNR(T_spec,GT) | agreement PSNR | min | max | MAD |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in out["tasks"]["denoise"]["by_sigma"].items():
            s = v["psnr_aio_vs_spec"]
            A(f"| {k.replace('sigma','')} | {v['n']} | {v['psnr_aio_gt']:.4f} | "
              f"{v['psnr_spec_gt']:.4f} | {s['mean']:.3f} | {s['min']:.2f} | "
              f"{s['max']:.2f} | {v['mad255']:.3f} |")
        A("")
    if out.get("student"):
        A("## 5. Does the disagreement land where the student is weakest?")
        A("")
        A(f"Student: `{out['student']['run']}` (EMA weights, iteration "
          f"{out['student']['iteration']}, {out['student']['n_params']:,} params) — "
          "the flagship S11-W24-KD seed 0 arm.")
        A("")
        A("| task | PSNR(student,GT) | PSNR(student,T_aio) | agreement PSNR(T_aio,T_spec) | "
          "teachers are this much closer to each other than the student is to T_aio |")
        A("|---|---:|---:|---:|---:|")
        for t, d in out["tasks"].items():
            A(f"| {t} | {d['psnr_student_gt']['mean']:.3f} | "
              f"{d['psnr_student_vs_aio']['mean']:.3f} | "
              f"{d['psnr_aio_vs_spec']['mean']:.3f} | "
              f"**{d['headroom_db_student_to_aio_minus_tt']:+.2f} dB** |")
        A("")
        A("| task | rho(raw): student PSNR vs agreement | rho: T_aio PSNR vs agreement "
          "(pure image difficulty) | **rho(controlled): student DEFICIT vs T_aio, vs agreement** |")
        A("|---|---:|---:|---:|")
        for t, d in out["tasks"].items():
            c = d["correlation_student_weakness_vs_teacher_agreement"]
            dc = c.get("difficulty_control", {})
            A(f"| {t} | {c['spearman_rho']:+.3f} | "
              f"{dc.get('spearman_rho_agreement_vs_image_difficulty', float('nan')):+.3f} | "
              f"**{dc.get('spearman_rho_agreement_vs_student_deficit', float('nan')):+.3f}** |")
        A("")
        A("**Read the third column, not the first.** The raw correlation is "
          "confounded: hard images have low PSNR for *everything* measured on "
          "them, so student-vs-GT and teacher-vs-teacher are both dragged down "
          "together. Column 2 shows the size of that confound — the all-in-one "
          "teacher's own score correlates with the agreement just as strongly, "
          "and it has no student in it at all. Column 3 removes shared "
          "difficulty to first order by correlating the agreement against the "
          "student's *deficit relative to the teacher on the same image*. That "
          "is the quantity multi-teacher KD would have to attack.")
        A("")
    A("## 6. How often would a specialist actually be the better target?")
    A("")
    A("| task | images where specialist beats all-in-one vs GT | images where specialist "
      "is WORSE by >0.5 dB | rho(specialist advantage, agreement PSNR) |")
    A("|---|---:|---:|---:|")
    for t, d in out["tasks"].items():
        c = d.get("correlation_student_weakness_vs_teacher_agreement", {})
        A(f"| {t} | {d.get('frac_images_specialist_better', float('nan'))*100:.1f}% | "
          f"{d.get('frac_images_specialist_worse_by_0.5db', float('nan'))*100:.1f}% | "
          f"{c.get('spearman_rho_agreement_vs_specialist_advantage', float('nan')):+.3f} |")
    A("")
    A("A strongly negative rho in the last column is the encouraging pattern: it "
      "means the images where the teachers disagree most are also the images "
      "where the specialist is most right.")
    A("")
    A("### The images carrying the disagreement")
    A("")
    for t, d in out["tasks"].items():
        w = d.get("worst_disagreement_images")
        if not w:
            continue
        A(f"**{t}** — five lowest-agreement images:")
        A("")
        A("| image | subset | agreement PSNR | PSNR(T_aio,GT) | PSNR(T_spec,GT) | specialist advantage |")
        A("|---|---|---:|---:|---:|---:|")
        for r in w:
            A(f"| `{r['name']}` | {r['subset']} | {r['psnr_aio_vs_spec']:.2f} | "
              f"{r['psnr_aio_gt']:.2f} | {r['psnr_spec_gt']:.2f} | "
              f"{r['psnr_spec_minus_aio']:+.2f} |")
        A("")
    A("## Raw data")
    A("")
    A("`reports/teacher_disagreement.json` — every aggregate above plus one "
      "record per evaluated image.")
    A("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
