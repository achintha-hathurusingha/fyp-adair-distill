"""Resumable, NPU-targeted AI Hub jobs. Empty/unknown placement is unverified."""
from __future__ import annotations

import argparse
import json
import fcntl
from collections import Counter

import numpy as np
import qai_hub as hub

from .common import OUT, write_json

DEVICE = "Samsung Galaxy S25"
VERSION = "2.50"
OPTIONS = f"--target_runtime qnn_dlc --compute_unit npu --qairt_version {VERSION}"
RUN_OPTIONS = f"--compute_unit npu --qairt_version {VERSION}"
STATE = OUT / "hub_jobs.json"


def save_row(name, row):
    """Merge one job atomically; concurrent submit and collect keep other jobs."""
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        state[name] = row
        temporary = STATE.with_suffix(".tmp")
        write_json(temporary, state)
        temporary.replace(STATE)


def placement(profile):
    details = profile.get("execution_detail") or []
    counts = dict(Counter(str(x.get("compute_unit", "UNKNOWN")).upper() for x in details))
    verified = bool(counts) and all(k in ("NPU", "HTP") for k in counts)
    return dict(counts=counts, placement_verified=verified,
                reason="all reported operations on NPU/HTP" if verified else "missing or non-NPU placement")


def submit(name, path, shape=None):
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if name in state:
        print(name, "already submitted", flush=True)
        return
    device = hub.get_devices(name=DEVICE)[0]
    assert "hexagon:v79" in device.attributes
    specs = {"image": tuple(shape)} if shape else None
    job = hub.submit_compile_job(model=str(path), name=f"adair-audit-{name}", device=device,
                                  input_specs=specs, options=OPTIONS)
    state[name] = dict(compile=job.job_id, url=job.url, artifact=str(path),
                       device=str(device), compile_options=OPTIONS, status="compile_pending")
    save_row(name, state[name])
    print(name, job.url, flush=True)


def _terminal(row):
    """Nothing left to poll: failed, or profiled with any parity job finished."""
    status = row.get("status", "")
    if status in ("compile_failed", "profile_failed"):
        return True
    if status == "profiled":
        return "inference" not in row or "numerics" in row or "inference_logs" in row
    return False


def collect(names=None):
    """Poll AI Hub jobs. `names` restricts to those; finished jobs are skipped, so a
    call no longer re-downloads every profile, and one failing job is recorded
    (`collect_error`) instead of aborting the rest."""
    state = json.loads(STATE.read_text())
    for name, row in state.items():
        if names and name not in names:
            continue
        if _terminal(row):
            continue
        try:
            _collect_one(name, row)
        except Exception as exc:                      # one bad job must not stop the rest
            row["collect_error"] = f"{type(exc).__name__}: {exc}"
            save_row(name, row)
            print(name, "collect_error", row["collect_error"], flush=True)


def _collect_one(name, row):
    """Advance one job through compile -> profile -> parity; records into hub_jobs.json."""
    directory = OUT / "hub" / name
    directory.mkdir(parents=True, exist_ok=True)
    compile_job = hub.get_job(row["compile"])
    status = compile_job.get_status()
    row["compile_status"] = str(status)
    if not status.finished:
        print(name, str(status), flush=True)
        return
    if not row.get("compile_logs"):
        row["compile_logs"] = compile_job.download_job_logs(str(directory))
    if not status.success:
        row["status"] = "compile_failed"
        save_row(name, row)
        print(name, row["status"], str(status), flush=True)
        return
    if "profile" not in row:
        target = compile_job.get_target_model()
        profile_job = hub.submit_profile_job(model=target, device=hub.Device(DEVICE),
                                              options=RUN_OPTIONS, name=f"adair-audit-{name}")
        row["profile"] = profile_job.job_id
        row["profile_url"] = profile_job.url
        row["status"] = "profile_pending"
        # Every successful probe has saved inputs/reference outputs.
        reference = OUT / "probes" / f"{name}.npz"
        if reference.exists():
            data = np.load(reference)
            inputs = {key[6:]: [data[key]] for key in data.files if key.startswith("input_")}
            infer = hub.submit_inference_job(model=target, device=hub.Device(DEVICE), inputs=inputs,
                                              options=RUN_OPTIONS, name=f"adair-audit-{name}-parity")
            row["inference"] = infer.job_id
            row["inference_url"] = infer.url
        save_row(name, row)
    profile_job = hub.get_job(row["profile"])
    ps = profile_job.get_status()
    row["profile_status"] = str(ps)
    if ps.finished and ps.success:
        profile = profile_job.download_profile()
        write_json(directory / "profile.json", profile)
        row["placement"] = placement(profile)
        row["execution_summary"] = profile.get("execution_summary", {})
        row["status"] = "profiled"
    elif ps.finished:
        row["status"] = "profile_failed"
        row["profile_logs"] = profile_job.download_job_logs(str(directory / "profile_logs"))
    if "inference" in row:
        infer = hub.get_job(row["inference"])
        status = infer.get_status()
        row["inference_status"] = str(status)
        if status.finished and status.success:
            outputs = infer.download_output_data()
            reference = np.load(OUT / "probes" / f"{name}.npz")
            if len(outputs) != 1:
                raise RuntimeError("Expected one probe output")
            actual = np.asarray(next(iter(outputs.values()))[0])
            expected = reference["output"]
            if actual.shape != expected.shape:
                raise RuntimeError(f"Unexpected device shape: {actual.shape} != {expected.shape}")
            np.savez_compressed(directory / "device_output.npz", output=actual)
            delta = actual - expected
            row["numerics"] = dict(max_abs=float(np.max(np.abs(delta))),
                rmse=float(np.sqrt(np.mean(delta ** 2))), finite=bool(np.isfinite(actual).all()),
                relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(expected), 1e-12)))
        elif status.finished:
            row["inference_logs"] = infer.download_job_logs(str(directory / "inference_logs"))
    save_row(name, row)
    print(name, row["status"], row.get("numerics", ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("submit", "collect"))
    ap.add_argument("--name", nargs="+", help="submit: one name; collect: any number")
    ap.add_argument("--path")
    ap.add_argument("--shape", type=int, nargs=4)
    args = ap.parse_args()
    if args.action == "collect":
        collect(args.name)
    else:
        if not args.name or not args.path:
            ap.error("submit requires --name and --path")
        if len(args.name) != 1:
            ap.error("submit takes exactly one --name")
        submit(args.name[0], args.path, args.shape)


if __name__ == "__main__":
    main()
