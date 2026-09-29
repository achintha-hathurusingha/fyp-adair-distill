"""Copy finished student checkpoints into Minura's workspace under meaningful names.

The run directories are named by arm and timestamp, which is right for a training
log and wrong for anything downstream: nothing in `S34-PAFB-V2_seed0_20260922_222223`
says what the arm changed or what it scored. This writes a flat, self-describing set
alongside a manifest carrying the measured numbers, the control each arm belongs to,
and the checkpoint hash -- so a checkpoint can be identified without the repo.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import torch

RUNS = Path("/home/minura/fyp-adair-distill/runs/1p5b")
DEST = Path("/home/minura/FYP/Workspace/Minura/Distilled-AdaIR/weights_stable/students_audited")
# Arms trained in another checkout (their run directories live there).
RUN_ROOTS = {"S36-ENERGY-PAFB": Path("/home/minura/FYP/Workspace/Nuwan/s36-energy/runs/1p5b")}

# arm -> (filename, what it is, the arm it must be compared against)
PLAN = {
    "S34-PAFB-V2": ("student_w24_pafb_v2_oriented.pt",
                    "PAFB plus signed oriented high-pass corrections at dec1/2/3; "
                    "one flag different from S31-PAFB, bit-identical at init",
                    "S31-PAFB"),
    "S35-KD-FREQTEACHER": ("student_w24_kd_activefreq_teacher.pt",
                           "S11-W24-KD distilled from a teacher whose frequency mask "
                           "is ACTIVE (adair3d_ftreal_maskfixed_aflb) instead of empty",
                           "S11-W24-KD"),
    "S36-ENERGY-PAFB": ("student_w24_pafb_v2_energy_gated.pt",
                        "S34 plus a controller fed six measured frequency-energy descriptors "
                        "per image (Codex, branch codex/s36-energy; its report is "
                        "reports/s36_energy/ in that checkout); one change from S34",
                        "S34-PAFB-V2"),
    "S39-FOCALFREQ": ("student_w24_kd_focalfreq_loss.pt",
                      "S11-W24-KD + clean-target focal frequency loss (training-only)",
                      "S11-W24-KD"),
    "S40-KD-TEACHERCTRL": ("student_w24_kd_maskempty_teacher.pt",
                           "S35 with the mask-EMPTY matched teacher; isolates the mask in S35",
                           "S35-KD-FREQTEACHER"),
    "S41-KD-DEHAZESPEC": ("student_w24_kd_dehaze_specialist.pt",
                          "S11-W24-KD with dehaze response KD from the dehaze specialist",
                          "S11-W24-KD"),
    "S47-WAVSUB": ("student_w24_kd_wavsub_loss.pt",
                   "S11-W24-KD + wavelet-subband loss on L1V-L3V of the derain error, "
                   "rain-masked (training-only)",
                   "S11-W24-KD"),
    "S48-ENCKD": ("student_w24_kd_wavsub_enckd.pt",
                  "S47 + encoder/skip feature KD, enc0/enc1 -> teacher encoder_level1/2 "
                  "(training-only)",
                  "S47-WAVSUB"),
    "S42-MDTA-DEC1": ("student_w24_kd_mdta_dec1.pt",
                      "S11-W24-KD with MDTA channel attention at dec1 only",
                      "S11-W24-KD"),
    "S43-CONT-BASE": ("student_w24_kd_cont30k_base.pt",
                      "30k continuation of S11-W24-KD, loss and KD unchanged",
                      "S11-W24-KD"),
    "S44-CONT-MSE": ("student_w24_kd_cont30k_mse.pt",
                     "30k continuation, MSE on the ground-truth term", "S43-CONT-BASE"),
    "S45-CONT-KDDECAY": ("student_w24_kd_cont30k_kddecay.pt",
                         "30k continuation, KD decayed linearly to 0", "S43-CONT-BASE"),
    "S46-CONT-MSE-KDDECAY": ("student_w24_kd_cont30k_mse_kddecay.pt",
                             "30k continuation, MSE on GT and KD decayed to 0", "S43-CONT-BASE"),
}
# audit / NPU name used by scripts/adair_audit/student.py for each arm
AUDIT_NAME = {arm: arm.lower().replace("-", "_") for arm in PLAN}
AUDIT_NAME.update({"S34-PAFB-V2": "s34_pafb_v2", "S35-KD-FREQTEACHER": "s35_kd_freqteacher"})


def _arm_total_iters():
    """Iteration budget per arm, read from the tracked config, not from a run."""
    import yaml
    from src.train.train import ARMS
    out = {}
    for arm, spec in ARMS.items():
        path = spec.get("config")
        if not path:
            continue
        # Resolve against the repo root, not the cwd, and tolerate a missing YAML:
        # this runs at IMPORT time, so one absent config used to crash the whole
        # archive step -- including the S34/S35 chain's final call.
        from src.utils.config import REPO_ROOT
        cfg_path = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
        if not cfg_path.exists():
            print(f"  warning: {arm}: config {path} missing, skipped")
            continue
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        total = (cfg.get("schedule") or {}).get("total_iters")
        if total:
            out[arm] = int(total)
    return out


ARM_TOTAL_ITERS = _arm_total_iters()
ARM_TOTAL_ITERS.setdefault("S36-ENERGY-PAFB", 90000)     # not in this checkout's ARMS


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latest_run(arm, min_fraction=0.95):
    """The newest COMPLETED run for an arm.

    A smoke run writes the same `metrics.json` as a real one, so "has metrics" is not
    a completion test -- the first version of this function happily archived a
    3-iteration smoke checkpoint scoring 12.9 dB. A run counts only if it reached at
    least `min_fraction` of the iteration budget recorded in its own config.
    """
    import yaml
    best = None
    for d in sorted((RUN_ROOTS.get(arm, RUNS) / arm).glob("*/"), reverse=True):
        metrics_path, config_path = d / "metrics.json", d / "config.yaml"
        if not metrics_path.exists() or not config_path.exists():
            continue
        done = json.loads(metrics_path.read_text()).get("iterations", 0)
        # NOT the run's own config: `--smoke N` rewrites total_iters to N there, so a
        # 3-iteration smoke run reads as 3/3 complete and passes any relative test.
        # The arm's config in the repo is the honest target.
        target = (ARM_TOTAL_ITERS.get(arm) or (yaml.safe_load(config_path.read_text())
                  or {}).get("schedule", {}).get("total_iters"))
        if not target:
            continue
        if done >= min_fraction * target:
            best = d
            break
        print(f"  {arm}: skipping {d.name} -- {done}/{target} iterations, incomplete")
    return best


def _place(source, filename, run):
    """Copy `source` into DEST without ever replacing different bytes.

    Re-archiving the same run (the queue refreshes a manifest entry when its device
    result lands) finds an identical file and copies nothing. A DIFFERENT run of the
    same arm goes in beside it, suffixed with its run directory, so no archived
    student is ever overwritten. Returns the file name used.
    """
    dest = DEST / filename
    if not dest.exists():
        shutil.copy2(source, dest)
        return filename
    if sha256(dest) == sha256(source):
        return filename
    stem, suffix = filename.rsplit(".", 1)
    alt = f"{stem}__{run.name}.{suffix}"
    if not (DEST / alt).exists():
        shutil.copy2(source, DEST / alt)
    print(f"  {filename} already holds a different run; archived this one as {alt}")
    return alt


def _evidence(arm):
    """Audit-protocol scores and NPU record for an arm, when they exist."""
    from src.utils.config import REPO_ROOT
    out, name = {}, AUDIT_NAME.get(arm)
    base = REPO_ROOT / "runs" / "adair_v79"
    audit = base / f"student_eval_{name}.json"
    if name and audit.exists():
        out["audit_protocol"] = {t: round(v["psnr"], 4)
                                 for t, v in json.loads(audit.read_text())["summary"].items()}
    hub = base / "hub_jobs.json"
    if name and hub.exists():
        row = json.loads(hub.read_text()).get(f"student_{name}", {})
        if row:
            es, pl = row.get("execution_summary", {}), row.get("placement", {})
            out["npu_v79"] = {k: v for k, v in {
                "status": row.get("status"),
                "all_ops_on_npu": pl.get("placement_verified"),
                "ops": sum(pl.get("counts", {}).values()) or None,
                "latency_ms": (es.get("estimated_inference_time") or 0) / 1000 or None,
                "device_rel_l2": row.get("numerics", {}).get("relative_l2"),
            }.items() if v is not None}
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", help="archive only these (default: every arm in PLAN)")
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    manifest_path = DEST / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"students": {}}
    manifest.setdefault("note",
        "Scores below are the run's own in-training validation. The comparable "
        "figures on this project's audit protocol come from "
        "scripts/adair_audit/student.py --evaluate, which uses the same crops and "
        "metric code as the teacher tables; the two are NOT interchangeable.")
    for arm, (filename, what, control) in PLAN.items():
        if args.arms and arm not in args.arms:
            continue
        run = latest_run(arm)
        if run is None:
            print(f"{arm}: no completed run yet, skipping")
            continue
        source = run / "last.pth"
        if not source.exists():
            print(f"{arm}: {source.name} missing, skipping")
            continue
        filename = _place(source, filename, run)
        ck = torch.load(source, map_location="cpu", weights_only=False)
        metrics = json.loads((run / "metrics.json").read_text())
        manifest["students"][filename] = {
            "arm": arm, "what": what, "control_arm": control,
            "source_run": str(run), "sha256": sha256(DEST / filename),
            "iteration": ck.get("iteration"), "parameters": sum(
                v.numel() for v in (ck.get("ema") or ck["model"]).values()),
            "best_psnr_in_training": metrics.get("best_psnr"),
            "weights_available": sorted(k for k in ("model", "ema") if k in ck),
            **_evidence(arm),
        }
        print(f"{filename:42s} <- {arm:20s} best_psnr={metrics.get('best_psnr')}")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
