"""Deployable fix for the crop/tile effect, tested without retraining.

The NPU graph is fixed at 256x256, so a real photo is either tiled or resized.
diag.py showed a 256 tile loses accuracy because its whole-image channel means
differ from the full image's. Here each 256 tile gets the channel means that
the same network computes on a 256x256 thumbnail of the WHOLE photo (one extra
256x256 pass per photo). Strip-pooling rows/columns stay native (a thumbnail's
rows do not map onto the tile's). Compared on the same central 128x128 region:
full image | 256 tile | 256 tile + full-res channel means | 256 tile + thumbnail
channel means.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag  # noqa: E402
from diag import (CKPTS, SOTS, VAL, StatsTap, aligned_region, load_model,  # noqa: E402
                  load_rgb_uint8, measures, to_tensor)


@torch.no_grad()
def run(model, tap, inp, tgt, device) -> dict:
    x = inp.unsqueeze(0).to(device)
    g = tgt.unsqueeze(0).to(device)
    _, _, H, W = x.shape
    y0, x0 = aligned_region(H, W)
    g128 = g[:, :, y0:y0 + 128, x0:x0 + 128]
    tile = x[:, :, y0 - 64:y0 + 192, x0 - 64:x0 + 192]
    out = {}
    tap.full_hw = (H, W)
    tap.begin("record")
    out["full"] = measures(model(x)[:, :, y0:y0 + 128, x0:x0 + 128], g128)
    tap.end()
    full_pool = tap.pool_store
    out["tile"] = measures(model(tile)[:, :, 64:192, 64:192], g128)
    tap.begin("replay", pool=True, strip=False)
    out["tile_Tpool_full"] = measures(model(tile)[:, :, 64:192, 64:192], g128)
    tap.end()
    thumb = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
    tap.begin("record")
    model(thumb)
    tap.end()
    tap.begin("replay", pool=True, strip=False)
    out["tile_Tpool_thumb"] = measures(model(tile)[:, :, 64:192, 64:192], g128)
    tap.end()
    return out


def main() -> None:
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.2, device=device)
    torch.set_num_threads(2)
    val = {q.stem for q in VAL.glob("*.jpg")}
    names = sorted(q.stem for q in (SOTS / "input").glob("*.jpg"))
    models = {k: load_model(v, device) for k, v in CKPTS.items()}
    taps = {k: StatsTap(m) for k, m in models.items()}
    out_path = HERE / "results_thumb.jsonl"
    with out_path.open("w") as fh:
        for name in names:
            scene = name.split("_")[0]
            inp = to_tensor(load_rgb_uint8(SOTS / "input" / f"{name}.jpg"))
            tgt = to_tensor(load_rgb_uint8(SOTS / "target" / f"{scene}.png"))
            for mk, model in models.items():
                r = run(model, taps[mk], inp, tgt, device)
                fh.write(json.dumps({"model": mk, "name": name, "scene": scene,
                                     "group": "val424" if name in val else "copy76", **r}) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
