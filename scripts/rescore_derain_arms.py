"""Re-score the EARLIER single-task derain arms on the leak-free set.

M-DERAIN and M-DERAIN-KD both validated on test/derain/demo -- 40 images that are
BYTE-IDENTICAL to training files. A single-task derain model is the worst case for
that leak: it gets maximum exposure to exactly those images, so its reported
36.673 / 36.954 cannot be compared with DERAIN-ONLY-W16's clean 35.855.

Scores each checkpoint on BOTH sets so the per-arm leak offset is measured rather
than assumed -- the 3-task B0V3 offset (+0.582) is not transferable to a
single-task arm and should not be borrowed.

Derain only: these models never saw noise or haze, so their denoise/dehaze
numbers are not meaningful and are not reported.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
import torch  # noqa: E402

from src.train.train import build_model  # noqa: E402
from src.train.trainer import Trainer  # noqa: E402
from src.utils.config import REPO_ROOT, load_paths  # noqa: E402

ARMS = {
    "M-DERAIN (GT-only, 60k)":
        "runs/demo_derain/M-DERAIN/M-DERAIN_seed0_20260806_195021",
    "M-DERAIN-KD (KD, 60k)":
        "runs/demo_derain_kd/M-DERAIN-KD/M-DERAIN-KD_seed0_20260806_195028",
}
CLEAN = {"derain": "test/derain/rain100L"}
LEAKED = {"derain": "test/derain/demo"}


def roots(data_root: Path, spec: dict) -> dict:
    return {k: (data_root / v) for k, v in spec.items()}


def score(ckpt: str, val_tasks: dict, device: str):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    d = Path(tempfile.mkdtemp())
    try:
        t = Trainer(model, loader=None, cfg={}, run_dir=d, device=device,
                    val_tasks=val_tasks)
        return t.validate(), ck.get("iteration")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cr, lr = roots(data_root, CLEAN), roots(data_root, LEAKED)
    print(f"device={device}")
    print(f"  clean  n={len(list((cr['derain'] / 'input').glob('*')))}")
    print(f"  leaked n={len(list((lr['derain'] / 'input').glob('*')))}\n")

    out = {}
    for name, d in ARMS.items():
        for which in ("last.pth", "best.pth"):
            ck = Path(d) / which
            if not ck.exists():
                print(f"!! missing {ck}")
                continue
            mc, it = score(str(ck), cr, device)
            ml, _ = score(str(ck), lr, device)
            c, l = mc["psnr_derain"], ml["psnr_derain"]
            key = f"{name} [{which}]"
            out[key] = {"iteration": it, "clean": c, "leaked": l, "offset": l - c}
            print(f"=== {key}  (iteration {it})")
            print(f"  leaked (test/derain/demo, as originally reported) {l:8.3f}")
            print(f"  CLEAN  (test/derain/rain100L)                     {c:8.3f}")
            print(f"  leak inflation                                    {l - c:+8.3f}\n")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/derain_arms_rescore.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("wrote reports/derain_arms_rescore.json")

    print("\n=== comparison, all on the CLEAN set, all single-task derain ===")
    print(f"  {'arm':<34}{'params':>11}{'iters':>8}{'derain':>9}")
    for k, v in out.items():
        print(f"  {k:<34}{'7,371,923':>11}{v['iteration']:>8}{v['clean']:>9.3f}")
    print(f"  {'DERAIN-ONLY-W16 (GT-only, running)':<34}{'7,447,331':>11}"
          f"{9000:>8}{35.855:>9.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
