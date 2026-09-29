"""Shared provenance, model loading and deterministic evaluation inputs."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.datasets import build_dataset
from src.models.teacher_wrapper import FrozenTeacher
from src.models.adair_freq_fix import apply_freq_fix
from src.utils.config import REPO_ROOT

ROOT = REPO_ROOT
OUT = ROOT / "runs/adair_v79"
REPORT = ROOT / "reports/adair_v79"
ARMS = ("released_original", "released_soft", "finetuned_original", "finetuned_soft")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(arm, device="cuda"):
    if arm not in ARMS:
        raise ValueError(arm)
    filename = "adair3d_freqfix.pt" if arm.startswith("finetuned") else "adair3d.ckpt"
    teacher = FrozenTeacher(ROOT / "weights_stable/models" / filename, device=device)
    if arm.endswith("original"):
        # Restore the actual upstream method, not a reimplementation of it.
        from net.model import FreModule
        for m in teacher.net.modules():
            if isinstance(m, FreModule) and "fft" in m.__dict__:
                del m.fft
                for key in ("_freqfix_mode", "_freqfix_tau", "_freqfix_last"):
                    m.__dict__.pop(key, None)
    else:
        apply_freq_fix(teacher.net, mode="soft", tau=0.05)
    return teacher.net


def datasets():
    base = ROOT / "data"
    return {
        **{f"denoise{s}": build_dataset("denoise", base / "test/denoise/bsd68", sigma=s)
           for s in (15, 25, 50)},
        "derain": build_dataset("derain", base / "test/derain/rain100L"),
        "dehaze": build_dataset("dehaze", base / "test/dehaze/sots_clean"),
    }


def crop(x, size=256):
    """Centre crop; reflect-pad only when an image is smaller than the crop."""
    h, w = x.shape[-2:]
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    h, w = x.shape[-2:]
    y, z = (h - size) // 2, (w - size) // 2
    return x[..., y:y + size, z:z + size].contiguous()


def provenance():
    import importlib.metadata as md
    result = {"seed": 0, "input_shape": [1, 3, 256, 256], "device": "Samsung Galaxy S25",
              "versions": {p: md.version(p) for p in ("torch", "onnx", "qai-hub", "numpy")},
              "checkpoints": {}, "source": {}}
    for name in ("adair3d.ckpt", "adair3d_freqfix.pt"):
        result["checkpoints"][name] = sha256(ROOT / "weights_stable/models" / name)
    for name in ("third_party/AdaIR/net/model.py", "src/models/adair_freq_fix.py"):
        result["source"][name] = sha256(ROOT / name)
    result["project_commit"] = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    result["project_status"] = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--short"], text=True)
    # third_party/AdaIR is a vendored copy, not a submodule, so it has no commit of its
    # own: a git query there just returns this project's HEAD. Compare bytes instead.
    upstream = OUT / "sources/upstream_model.py"
    local = ROOT / "third_party/AdaIR/net/model.py"
    result["upstream"] = dict(
        kind="vendored copy, not a git submodule",
        reference="https://raw.githubusercontent.com/c-yn/AdaIR/main/net/model.py",
        reference_sha256=sha256(upstream) if upstream.exists() else None,
        local_sha256=sha256(local),
        identical=bool(upstream.exists() and sha256(upstream) == sha256(local)))
    write_json(OUT / "provenance.json", result)
    return result
