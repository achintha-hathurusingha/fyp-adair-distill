"""On-device NPU benchmark, any checkpoint (generalised copy of npu_bench_s11.py; EMA weights by default).

    NPU_LABEL=S48-ENCKD NPU_CKPT=<last.pth> [NPU_WEIGHTS=ema] [NPU_RUNTIME=qnn_context_binary] python scripts/npu_bench.py submit|collect
All labels share the SAME scored crops (runs/npu_bench_s11/crops.npz) so the comparison is on identical inputs.

Original S11 docstring: 100 images per degradation, INT8, Galaxy S24.

This is the project's first on-device measurement of a trained student. It answers the
two questions the whole deployability argument rests on and that no arm has ever
answered: what does it COST in accuracy to run in INT8 on a real NPU, and how fast is it.

Protocol
--------
* Fixed 256x256 inputs. A QNN context binary is built for ONE input shape, so the
  benchmark resolution is part of the measurement, not an afterthought.
* 100 crops per degradation, deterministic:
    denoise  BSD68 sigma=25 -- 68 images, the first 32 contribute a second crop from a
             different offset to reach 100 (documented, not silently padded)
    derain   Rain100L -- exactly 100 images, one centre crop each
    dehaze   SOTS-clean -- the first 100 images, one centre crop each
  Degradations come from `build_dataset`, i.e. the same pipeline training and clean
  evaluation use -- not a re-implementation.
* The SAME crops are scored FP32 on the GPU, so the INT8 delta is measured against a
  matched reference rather than against the full-image clean numbers (which are computed
  on whole images and are not comparable to 256x256 crops).
* INT8 calibration data is disjoint from every scored crop -- taken from the training
  split where available, otherwise from eval images outside the scored 100. Calibrating
  on the images you then score would flatter the INT8 number.

    python scripts/npu_bench_s11.py submit
    python scripts/npu_bench_s11.py collect
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr_ssim
from src.train.train import build_model
from src.utils.config import REPO_ROOT, load_paths

import os
LABEL = os.environ["NPU_LABEL"]
CKPT = os.environ["NPU_CKPT"]
WEIGHTS = os.environ.get("NPU_WEIGHTS", "ema")
RUNTIME = os.environ.get("NPU_RUNTIME", "qnn_context_binary")
SHAPE = (1, 3, 256, 256)
CROP = 256
N_PER_TASK = 100
N_CALIB = 64
DEVICE_NAME = os.environ.get("NPU_DEVICE", "Samsung Galaxy S24 (Family)")
PRECISION = os.environ.get("NPU_PRECISION", "int8")   # "fp16": no quantize job, FP32 ONNX compiled for the HTP in FP16 (v79 protocol)

OUT = REPO_ROOT / "runs" / "npu_bench" / (LABEL + os.environ.get("NPU_SUFFIX", ""))
JOBS = OUT / "jobs.json"
CACHE = REPO_ROOT / "runs" / "npu_bench_s11" / "crops.npz"   # shared crops

TASKS = [
    ("denoise", "denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename")),
    ("derain", "derain", "test/derain/rain100L", {}),
    ("dehaze", "dehaze", "test/dehaze/sots_clean", {}),
]
CALIB_SRC = [
    ("denoise", "Train/Denoise", dict(sigma=25, seed_mode="filename")),
    ("derain", "Train/Derain", {}),
    ("dehaze", "Train/Dehaze", {}),
]


def _root(rel: str) -> Path:
    dr = Path(load_paths()["data_root"])
    if not dr.is_absolute():
        dr = REPO_ROOT / dr
    return dr / rel


def _crop(t: torch.Tensor, dy: int = 0, dx: int = 0) -> np.ndarray:
    """Deterministic crop: centred, optionally shifted by (dy, dx). Reflect-pads if small."""
    c, h, w = t.shape
    if h < CROP or w < CROP:
        ph, pw = max(0, CROP - h), max(0, CROP - w)
        t = torch.nn.functional.pad(t[None], (0, pw, 0, ph), mode="reflect")[0]
        c, h, w = t.shape
    y = min(max((h - CROP) // 2 + dy, 0), h - CROP)
    x = min(max((w - CROP) // 2 + dx, 0), w - CROP)
    return t[:, y:y + CROP, x:x + CROP].numpy().astype(np.float32)


def build_crops() -> dict:
    """Return {task: (deg[N,3,256,256], clean[N,3,256,256], names[N])}, deterministic."""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {t: (z[f"{t}_deg"], z[f"{t}_clean"], list(z[f"{t}_names"])) for t, *_ in TASKS}

    out, save = {}, {}
    for label, task, rel, kw in TASKS:
        ds = list(build_dataset(task, str(_root(rel)), **kw))
        degs, cleans, names = [], [], []
        for name, deg, clean in ds[:N_PER_TASK]:
            degs.append(_crop(deg)); cleans.append(_crop(clean)); names.append(str(name))
        # top up to exactly N_PER_TASK using a second, non-central crop (BSD68 has 68)
        i = 0
        while len(degs) < N_PER_TASK:
            name, deg, clean = ds[i % len(ds)]
            degs.append(_crop(deg, dy=-64, dx=-64))
            cleans.append(_crop(clean, dy=-64, dx=-64))
            names.append(f"{name}#2")
            i += 1
        out[label] = (np.stack(degs), np.stack(cleans), names)
        save[f"{label}_deg"], save[f"{label}_clean"] = out[label][0], out[label][1]
        save[f"{label}_names"] = np.array(names, dtype=object)
        print(f"  {label:8s} {len(degs)} crops from {len(ds)} images")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **save)
    return out


def build_calib(scored: dict) -> np.ndarray:
    """Calibration crops, guaranteed disjoint from every scored crop."""
    per, arrs = max(1, N_CALIB // len(CALIB_SRC)), []
    for task, rel, kw in CALIB_SRC:
        root = _root(rel)
        try:
            ds = list(build_dataset(task, str(root), **kw))[:per]
            arrs += [_crop(d) for _, d, _ in ds]
            print(f"  calib {task:8s} {len(ds)} from train split {rel}")
        except Exception as exc:
            # fall back to eval images BEYOND the scored 100 -- still disjoint
            label = task
            full = list(build_dataset(label, str(_root(dict((t[0], t[2]) for t in TASKS)[label])),
                                      **dict((t[0], t[3]) for t in TASKS)[label]))
            extra = full[N_PER_TASK:N_PER_TASK + per]
            arrs += [_crop(d) for _, d, _ in extra]
            print(f"  calib {task:8s} {len(extra)} from eval tail (train unusable: "
                  f"{type(exc).__name__}) -- disjoint from scored crops")
    return np.stack(arrs) if arrs else np.zeros((0, 3, CROP, CROP), np.float32)


def fp32_reference(crops: dict) -> dict:
    """Score the identical crops in FP32 on the GPU -- the matched baseline."""
    import glob
    cks = [CKPT]
    ck = torch.load(cks[-1], map_location="cpu", weights_only=False)
    model = build_model(ck["config"]); model.load_state_dict(ck[WEIGHTS])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(dev)
    ref = {}
    with torch.no_grad():
        for label, (deg, clean, _) in crops.items():
            ps = []
            for i in range(len(deg)):
                y = model(torch.from_numpy(deg[i:i + 1]).to(dev))[0].clamp(0, 1).cpu().numpy()
                p, _s = psnr_ssim(y.transpose(1, 2, 0), clean[i].transpose(1, 2, 0), ADAIR_DEFAULT)
                ps.append(p)
            ref[label] = dict(psnr=float(np.mean(ps)), per_image=[float(v) for v in ps])
            print(f"  FP32 {label:8s} {np.mean(ps):.4f} dB  (n={len(ps)}, 256x256 crops)")
    return ref, ck.get("iteration")


def submit() -> None:
    import onnx
    import qai_hub as hub
    from src.export.to_onnx import export_onnx
    import glob

    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(JOBS.read_text()) if JOBS.exists() else {}

    print("building crops...")
    crops = build_crops()

    if "fp32" not in state:
        print("FP32 reference on the identical crops...")
        ref, it = fp32_reference(crops)
        state["fp32"] = ref
        state["iteration"] = it
        JOBS.write_text(json.dumps(state, indent=2))

    onnx_path = OUT / f"{LABEL}_256.onnx"
    if not onnx_path.exists():
        cks = [CKPT]
        ck = torch.load(cks[-1], map_location="cpu", weights_only=False)
        m = build_model(ck["config"]); m.load_state_dict(ck[WEIGHTS])
        export_onnx(m.eval(), onnx_path, SHAPE)
        print(f"exported {onnx_path.name} at {SHAPE}")
    iname = onnx.load(str(onnx_path)).graph.input[0].name

    if PRECISION == "fp16":
        src_model = str(onnx_path)
    elif "quantize" not in state:
        calib = build_calib(crops)
        j = hub.submit_quantize_job(
            model=str(onnx_path),
            calibration_data={iname: [calib[i:i + 1] for i in range(len(calib))]},
            weights_dtype=hub.QuantizeDtype.INT8,
            activations_dtype=hub.QuantizeDtype.INT8,
            name=f"{LABEL}-quantize")
        state["quantize"] = j.job_id
        JOBS.write_text(json.dumps(state, indent=2))
        print(f"quantize {j.job_id}")
    if PRECISION != "fp16":
        q = hub.get_job(state["quantize"])
        print("waiting on quantize...")
        if not q.wait().success:
            raise SystemExit("quantize FAILED -- see " + q.url)
        src_model = q.get_target_model()

    if "compile" not in state:
        c = hub.submit_compile_job(model=src_model,
                                   device=hub.Device(DEVICE_NAME),
                                   options=f"--target_runtime {RUNTIME}",
                                   name=f"{LABEL}-compile")
        state["compile"] = c.job_id
        JOBS.write_text(json.dumps(state, indent=2))
        print(f"compile {c.job_id}")
    c = hub.get_job(state["compile"])
    print("waiting on compile...")
    if not c.wait().success:
        raise SystemExit("compile FAILED -- see " + c.url)
    target = c.get_target_model()

    if "profile" not in state:
        p = hub.submit_profile_job(model=target, device=hub.Device(DEVICE_NAME),
                                   name=f"{LABEL}-profile")
        state["profile"] = p.job_id
        JOBS.write_text(json.dumps(state, indent=2))
        print(f"profile {p.job_id}")

    # one inference job per degradation -- keeps each upload modest and gives
    # per-task jobs that can be retried independently
    for label, _, _, _ in TASKS:
        key = f"infer_{label}"
        if key in state:
            continue
        deg = crops[label][0]
        i = hub.submit_inference_job(
            model=target, device=hub.Device(DEVICE_NAME),
            inputs={iname: [deg[k:k + 1] for k in range(len(deg))]},
            name=f"{LABEL}-infer-{label}")
        state[key] = i.job_id
        JOBS.write_text(json.dumps(state, indent=2))
        print(f"inference[{label}] {i.job_id}")
    print("\nsubmitted. run with 'collect' once jobs finish.")


def collect() -> None:
    import qai_hub as hub
    from src.export.aihub import _extract_latency_ms

    state = json.loads(JOBS.read_text())
    crops = build_crops()
    rows, lat = {}, None

    if "profile" in state:
        pj = hub.get_job(state["profile"])
        if pj.wait().success:
            lat = _extract_latency_ms(pj.download_profile())

    for label, _, _, _ in TASKS:
        key = f"infer_{label}"
        if key not in state:
            continue
        job = hub.get_job(state[key])
        if not job.wait().success:
            print(f"  {label}: inference FAILED  {job.url}")
            continue
        out = job.download_output_data()
        preds = out[next(iter(out))]
        _deg, clean, names = crops[label]
        ps = []
        for k in range(len(clean)):
            a = np.asarray(preds[k]); a = a[0] if a.ndim == 4 else a
            pred = np.clip(a.transpose(1, 2, 0) if a.shape[0] == 3 else a, 0, 1)
            p, _s = psnr_ssim(pred, clean[k].transpose(1, 2, 0), ADAIR_DEFAULT)
            ps.append(float(p))
        rows[label] = dict(npu_psnr=float(np.mean(ps)), n=len(ps), per_image=ps)

    print(f"\n{LABEL} @ {state.get('iteration')} -- {DEVICE_NAME} NPU, {PRECISION.upper()}, 256x256")
    print(f"{'task':<10}{'n':>5}{'FP32 (GPU)':>13}{(PRECISION.upper() + ' (NPU)'):>13}{'delta':>10}")
    print("-" * 51)
    for label, _, _, _ in TASKS:
        if label not in rows:
            continue
        f = state["fp32"][label]["psnr"]; q = rows[label]["npu_psnr"]
        print(f"{label:<10}{rows[label]['n']:>5}{f:>13.4f}{q:>13.4f}{q - f:>+10.4f}")
    if lat:
        print(f"\non-device latency @256x256 {PRECISION.upper()}: {lat:.3f} ms  ({1000.0 / lat:.1f} FPS)")
    res = dict(label=LABEL, iteration=state.get("iteration"), device=DEVICE_NAME, precision=PRECISION, runtime=RUNTIME,
               shape=list(SHAPE), latency_ms=lat,
               fp32={k: v["psnr"] for k, v in state["fp32"].items()},
               npu={k: v["npu_psnr"] for k, v in rows.items()},
               per_image={k: v["per_image"] for k, v in rows.items()})
    (OUT / "result.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {OUT / 'result.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["submit", "collect"])
    a = ap.parse_args()
    (submit if a.stage == "submit" else collect)()
