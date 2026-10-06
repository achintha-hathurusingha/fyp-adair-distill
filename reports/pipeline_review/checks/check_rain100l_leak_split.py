"""List Rain100L-test ground truths that are pixel-identical to a denoise TRAINING image
(BSD400 part of Train/Denoise), then split existing per-image derain PSNRs (from
reports/layer_gap/gap_budget_*.json, written by an earlier diagnostic on the final
weights) into leaked vs not-leaked subsets.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, data_root  # noqa: E402
from src.data.build import _list_images  # noqa: E402


def key(a: np.ndarray) -> list[str]:
    # hash of the array in all 4 rotations so orientation changes still match
    return [hashlib.sha1(np.ascontiguousarray(np.rot90(a, r)).tobytes()).hexdigest() for r in range(4)]


def main() -> None:
    dr = data_root()
    train = {}
    for p in _list_images(dr / "Train/Denoise"):
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB"))
        train[hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()] = p.name
    leaked = {}
    rot = 0
    for p in _list_images(dr / "test/derain/rain100L/target"):
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB"))
        for r, h in enumerate(key(a)):
            if h in train:
                leaked[p.stem] = train[h]; rot += r != 0
                break
    print(f"Rain100L-test targets pixel-identical to a Train/Denoise image: {len(leaked)}/100 "
          f"(needing a rotation: {rot}); training files: "
          f"{sorted(set(v.rsplit('.',1)[1] for v in leaked.values()))} suffix only")
    (REPO / "reports/pipeline_review/rain100L_test_in_denoise_train.txt").write_text(
        "# Rain100L-test target stem -> identical Train/Denoise file (BSD400), from check_rain100l_leak_split.py\n"
        + "\n".join(f"{k} {v}" for k, v in sorted(leaked.items())) + "\n")

    for m in ("S48", "S47", "S11", "S54", "teacher"):
        f = REPO / f"reports/layer_gap/gap_budget_{m}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())["tasks"]["derain"]["rows"]
        a = np.array([r["psnr"] for r in rows if r["name"] in leaked])
        b = np.array([r["psnr"] for r in rows if r["name"] not in leaked])
        print(f"  {m:8s} derain per-image PSNR: leaked n={len(a)} mean {a.mean():.3f} | "
              f"not-leaked n={len(b)} mean {b.mean():.3f} | all {np.mean([r['psnr'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
