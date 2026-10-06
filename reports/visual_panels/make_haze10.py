"""10 random unseen-scene SOTS haze images: Input | AdaIR | S11 | S41 | S48 | S54 | GT.

Random draw (seed 2026) from the 424 leak-free validation images, scored with the
evaluation's own PairedTestDataset. Labels: PSNR (dB) / darkness = mean
(target - output) on the 0-255 scale (+ = output darker than target).
Best PSNR per row in red. Summary table: mean PSNR, mean darkness, wins.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_panel as mp  # noqa: E402

ORDER = mp.ORDER


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.25, device=device)
    models, iters = {"AdaIR": mp.load_teacher(mp.REPO / "weights_stable/models/adair3d.ckpt", device=device)}, {}
    for k, p in mp.STUDENTS.items():
        models[k], iters[k] = mp.load_student(p, device)
    ds = mp.PairedTestDataset(mp.REPO / "data/test/dehaze/sots_clean", task="dehaze")
    items = list(ds)
    pick = random.Random(2026).sample(items, 10)
    rows, rec = [], []
    for name, deg, gt in pick:
        x, g = deg[None].to(device), gt.to(device)
        outs = {k: m(x)[0].clamp(0, 1) for k, m in models.items()}
        ps = {k: mp.psnr(o, g) for k, o in outs.items()}
        dk = {k: float((g - o).mean()) * 255 for k, o in outs.items()}
        ps["Input"], dk["Input"] = mp.psnr(deg.to(device), g), float((g - deg.to(device)).mean()) * 255
        best = max(models, key=lambda k: ps[k])
        imgs = {"Input": deg, "GT": gt, **{k: o.cpu() for k, o in outs.items()}}
        cells = [mp.cell(mp.to_img(imgs[k]),
                         "GT" if k == "GT" else f"{k} {ps[k]:.2f} / {dk[k]:+.1f}", 150, k == best)
                 for k in ORDER]
        rows.append((name, cells))
        rec.append({"image": name, "psnr": {k: round(v, 3) for k, v in ps.items()},
                    "dark": {k: round(v, 2) for k, v in dk.items()}, "best": best})
    keys = ["Input"] + list(models)
    summary = {k: {"mean_psnr": round(float(np.mean([r["psnr"][k] for r in rec])), 3),
                   "mean_dark": round(float(np.mean([r["dark"][k] for r in rec])), 2),
                   "wins": sum(r["best"] == k for r in rec)} for k in keys}
    gap = 4
    width = max(sum(c.width for c in cs) + gap * 6 for _, cs in rows)
    sheet = Image.new("RGB", (width, 26 + sum(cs[0].height + 18 for _, cs in rows)), "white")
    d = ImageDraw.Draw(sheet)
    d.text((4, 4), "SOTS unseen scenes, 10 random | label: PSNR dB / darkness (/255, + = darker than GT) | "
           f"S54 at {iters['S54']} steps | mean PSNR: " +
           "  ".join(f"{k} {summary[k]['mean_psnr']:.2f}" for k in keys[1:]), fill=(0, 0, 160))
    y = 26
    for name, cs in rows:
        d.text((4, y), name, fill=(80, 80, 80))
        x = 0
        for c in cs:
            sheet.paste(c, (x, y + 14)); x += c.width + gap
        y += cs[0].height + 18
    out = mp.OUT / "haze10_adair_s11_s41_s48_s54.jpg"
    sheet.save(out, quality=90)
    (mp.OUT / "haze10_adair_s11_s41_s48_s54.json").write_text(
        json.dumps({"iterations": iters, "summary": summary, "images": rec}, indent=2))
    print("saved", out)
    print(f"{'model':6s} {'mean PSNR':>9s} {'mean dark':>9s} {'wins':>4s}")
    for k in keys:
        print(f"{k:6s} {summary[k]['mean_psnr']:9.3f} {summary[k]['mean_dark']:+9.2f} {summary[k]['wins']:4d}")
    for r in rec:
        print(r["image"], " ".join(f"{k}:{r['psnr'][k]:.2f}" for k in keys[1:]), "| best", r["best"])


if __name__ == "__main__":
    main()
