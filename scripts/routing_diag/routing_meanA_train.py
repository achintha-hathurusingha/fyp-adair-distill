"""routing_meanA_train.py -- build the per-task mean attention matrices from
TRAINING images, so the static_task conditions cannot be accused of having seen
the test images they are then scored on.

24 images per task, deterministic even stride over the sorted listing.
Denoise noise is synthesised with the same filename-seeded generator the test
loader uses (src.data.degradations.add_gaussian_noise), 8 images at each of
sigma 15/25/50.
"""
from __future__ import annotations
import sys
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/third_party/AdaIR")

import numpy as np
import torch
import yaml
import net.model as M

import routing_ablate as RA
from src.data.datasets import load_rgb_uint8, to_tensor, resolve_pair_target
from src.data.degradations import add_gaussian_noise

N_PER_TASK = 24


def pick(files, k):
    files = sorted(files)
    stride = max(1, len(files) // k)
    return [files[i] for i in range(0, len(files), stride)][:k]


if __name__ == "__main__":
    paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
    root = Path(paths["data_root"]) / "Train"
    teacher = RA.make_teacher()
    RA.STATE["mode"] = "full"
    out = {}

    def run(imgs):
        for t in imgs:
            with torch.no_grad():
                teacher(t.unsqueeze(0).to(RA.DEV))

    # denoise: 8 clean BSD400/WED images at each sigma
    RA.STATE["collect"] = {}
    fs = pick([p for p in (root / "Denoise").iterdir() if p.is_file()], 8)
    for s in (15, 25, 50):
        for p in fs:
            c = load_rgb_uint8(p)
            run([to_tensor(add_gaussian_noise(c, s, filename=p.name))])
    out["denoise"] = {k: v[1] / v[0] for k, v in RA.STATE["collect"].items()}
    print("denoise", len(fs) * 3, "images", flush=True)

    RA.STATE["collect"] = {}
    fs = pick([p for p in (root / "Derain" / "input").iterdir() if p.is_file()], N_PER_TASK)
    run([to_tensor(load_rgb_uint8(p)) for p in fs])
    out["derain"] = {k: v[1] / v[0] for k, v in RA.STATE["collect"].items()}
    print("derain", len(fs), "images", flush=True)

    RA.STATE["collect"] = {}
    fs = pick([p for p in (root / "Dehaze" / "synthetic").rglob("*")
               if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")],
              N_PER_TASK)
    run([to_tensor(load_rgb_uint8(p)) for p in fs])
    out["dehaze"] = {k: v[1] / v[0] for k, v in RA.STATE["collect"].items()}
    print("dehaze", len(fs), "images", flush=True)

    RA.STATE["collect"] = None
    ks = list(out["denoise"].keys())
    out["GLOBAL"] = {k: (out["denoise"][k] + out["derain"][k] + out["dehaze"][k]) / 3 for k in ks}

    # how different ARE the three task matrices? (relative Frobenius distance)
    print("\nper-task mean-A pairwise relative Frobenius distance "
          "||Ai-Aj||/||Ai-U||, and ||Ai-U||/||U||:")
    for k in ["encoder_level1.0.attn", "encoder_level3.0.attn", "latent.0.attn",
              "decoder_level2.0.attn", "refinement.3.attn"]:
        A = {t: out[t][k].numpy() for t in ("denoise", "derain", "dehaze")}
        C = A["denoise"].shape[-1]
        U = np.full((C, C), 1.0 / C)
        dU = {t: np.linalg.norm(A[t] - U) for t in A}
        row = []
        for a, b in (("denoise", "derain"), ("denoise", "dehaze"), ("derain", "dehaze")):
            row.append("%s/%s=%.3f" % (a[:3], b[:3], np.linalg.norm(A[a] - A[b])
                                       / max(0.5 * (dU[a] + dU[b]), 1e-12)))
        print("  %-24s " % k, " ".join(row),
              " devU=%.3f" % (np.mean(list(dU.values())) / np.linalg.norm(U)))

    torch.save(out, "/tmp/routing_meanA_train.pt")
    print("\nwrote /tmp/routing_meanA_train.pt")
