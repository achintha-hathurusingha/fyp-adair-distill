"""Does the AdaIR teacher show the same scene-familiarity gap and brightness
non-equivariance as the students? Same SOTS images and the same homogeneous
haze as diag.py (experiments B and C), full-image inference only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag import HAZE_SETTINGS, K_SCALE, REPO, SOTS, VAL, load_rgb_uint8, measures, to_tensor  # noqa: E402
from src.models.teacher_wrapper import load_teacher  # noqa: E402


@torch.no_grad()
def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="adair3d.ckpt", help="file in weights_stable/models")
    p.add_argument("--tag", default="AdaIR")
    p.add_argument("--out", type=Path, default=HERE / "results_teacher.jsonl")
    a = p.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.3, device=device)
    torch.set_num_threads(2)
    teacher = load_teacher(REPO / "weights_stable/models" / a.checkpoint, device=device)
    val = {q.stem for q in VAL.glob("*.jpg")}
    names = sorted(q.stem for q in (SOTS / "input").glob("*.jpg"))
    # Subset to fit the shared GPU: all 76 training copies + 100 random validation
    # images; homogeneous haze on all 75 seen scenes + 100 random unseen scenes,
    # one setting (t=0.6, A=1.0).
    import random
    rng = random.Random(0)
    val_names = sorted(n for n in names if n in val)
    names = sorted([n for n in names if n not in val] + rng.sample(val_names, 100))
    with a.out.open("w") as fh:
        for name in names:
            scene = name.split("_")[0]
            x = to_tensor(load_rgb_uint8(SOTS / "input" / f"{name}.jpg")).unsqueeze(0).to(device)
            g = to_tensor(load_rgb_uint8(SOTS / "target" / f"{scene}.png")).unsqueeze(0).to(device)
            pred = teacher(x)
            pred_k = teacher(x * K_SCALE)
            fh.write(json.dumps({"kind": "sots", "model": a.tag, "name": name, "scene": scene,
                                 "group": "val424" if name in val else "copy76",
                                 "full_frame": measures(pred, g),
                                 "k08_full_frame": measures(pred_k, g * K_SCALE),
                                 "k08_ratio_of_means": float(pred_k.mean() / pred.mean())}) + "\n")
        seen = sorted({n.split("_")[0] for n in names if n not in val})
        unseen = sorted(rng.sample(sorted({n.split("_")[0] for n in val_names}), 100))
        for group, scene in [("seen", s) for s in seen] + [("unseen", s) for s in unseen]:
            j = to_tensor(load_rgb_uint8(SOTS / "target" / f"{scene}.png")).unsqueeze(0).to(device)
            res = {}
            for t, air in HAZE_SETTINGS[2:]:
                hazy = (j * t + air * (1 - t)).mul(255).round().div(255)
                res[f"t{t}_A{air}"] = measures(teacher(hazy), j)
            fh.write(json.dumps({"kind": "homog", "model": a.tag, "name": scene,
                                 "group": group, **res}) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
