"""Visual comparison panel: Input | AdaIR | S11 | S41 | S48 | S54 | GT.

Per task (denoise sigma=50 on BSD68, derain on Rain100L, dehaze on SOTS unseen
scenes): 12 random test images (seed 0) are restored by every model with the
evaluation's own datasets; two are shown, chosen without looking at the
pictures: TYPICAL (median S54-S48 PSNR difference) and BIGGEST CHANGE (largest
|S54-S48|). Each example has a full-image row and a x3 zoom row at the 64x64
spot where S54 and S48 differ most. Labels: model, PSNR (dB) on that image.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.data.datasets import DenoiseTestDataset, PairedTestDataset  # noqa: E402
from src.models.teacher_wrapper import load_teacher  # noqa: E402
from src.train.train import build_model  # noqa: E402

OUT = Path(__file__).resolve().parent
STUDENTS = {
    "S11": REPO / "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
    "S41": REPO / "runs/1p5b/S41-KD-DEHAZESPEC/S41-KD-DEHAZESPEC_seed0_20260926_220357/last.pth",
    "S48": REPO / "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/last.pth",
    "S54": Path("/home/minura/FYP/Workspace/Nuwan/fyp-s53/runs/1p5b/S54-SPEC-P256-CONT/"
                "S54-SPEC-P256-CONT_seed0_20261005_120647/last.pth"),
}
ORDER = ["Input", "AdaIR", "S11", "S41", "S48", "S54", "GT"]


def load_student(path: Path, device):
    s = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(s["config"])
    ema = s["ema"]["shadow"] if "shadow" in s["ema"] else s["ema"]
    m.load_state_dict({**s["model"], **ema}, strict=True)
    return m.eval().to(device), int(s["iteration"])


def psnr(p: torch.Tensor, g: torch.Tensor) -> float:
    mse = float(((p.clamp(0, 1) - g.clamp(0, 1)) ** 2).mean())
    return -10 * math.log10(mse) if mse > 0 else 99.0


def to_img(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def zoom_box(a: torch.Tensor, b: torch.Tensor, size: int = 64) -> tuple[int, int]:
    d = (a - b).abs().mean(0, keepdim=True)[None]
    d = F.avg_pool2d(d, size, stride=8)
    idx = int(torch.argmax(d))
    w = d.shape[-1]
    return (idx // w) * 8, (idx % w) * 8


def cell(img: np.ndarray, label: str, h: int, bold: bool = False) -> Image.Image:
    im = Image.fromarray(img)
    im = im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)
    c = Image.new("RGB", (im.width, h + 16), "white")
    c.paste(im, (0, 16))
    ImageDraw.Draw(c).text((2, 2), label, fill=(200, 0, 0) if bold else (0, 0, 0))
    return c


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.25, device=device)
    models, iters = {}, {}
    models["AdaIR"] = load_teacher(REPO / "weights_stable/models/adair3d.ckpt", device=device)
    for k, p in STUDENTS.items():
        models[k], iters[k] = load_student(p, device)
    tasks = {
        "denoise (BSD68, sigma 50)": DenoiseTestDataset(REPO / "data/test/denoise/bsd68", 50),
        "derain (Rain100L)": PairedTestDataset(REPO / "data/test/derain/rain100L", task="derain"),
        "dehaze (SOTS, unseen scenes)": PairedTestDataset(REPO / "data/test/dehaze/sots_clean", task="dehaze"),
    }
    rows, record = [], {"iterations": iters, "examples": []}
    for tname, ds in tasks.items():
        items = list(ds)
        cand = random.Random(0).sample(items, 12)
        scored = []
        for name, deg, gt in cand:
            x = deg[None].to(device)
            outs = {k: m(x)[0].clamp(0, 1) for k, m in models.items()}
            ps = {k: psnr(o, gt.to(device)) for k, o in outs.items()}
            ps["Input"] = psnr(deg.to(device), gt.to(device))
            scored.append((ps["S54"] - ps["S48"], name, deg, gt, {k: o.cpu() for k, o in outs.items()}, ps))
        scored.sort(key=lambda r: r[0])
        typical = scored[len(scored) // 2]
        biggest = max(scored, key=lambda r: abs(r[0]))
        for kind, (dlt, name, deg, gt, outs, ps) in (("typical", typical), ("biggest change", biggest)):
            imgs = {"Input": deg, "GT": gt, **outs}
            title = f"{tname} | {name} | {kind}: S54 - S48 = {dlt:+.2f} dB"
            best = max((k for k in ORDER if k not in ("Input", "GT")), key=lambda k: ps[k])
            full = [cell(to_img(imgs[k]), f"{k} {ps[k]:.2f}" if k != "GT" else "GT", 170, k == best)
                    for k in ORDER]
            y0, x0 = zoom_box(outs["S54"], outs["S48"])
            zoom = [cell(to_img(F.interpolate(imgs[k][None, :, y0:y0 + 64, x0:x0 + 64], scale_factor=3,
                                              mode="nearest")[0]), f"{k} zoom", 192) for k in ORDER]
            rows.append((title, full, zoom))
            record["examples"].append({"task": tname, "image": name, "kind": kind,
                                       "psnr": {k: round(v, 3) for k, v in ps.items()}})
    gap = 4
    width = max(sum(c.width for c in r[1]) + gap * 6 for r in rows)
    width = max(width, max(sum(c.width for c in r[2]) + gap * 6 for r in rows))
    blocks = []
    for title, full, zoom in rows:
        h = 22 + full[0].height + gap + zoom[0].height + 12
        b = Image.new("RGB", (width, h), "white")
        ImageDraw.Draw(b).text((4, 4), title, fill=(0, 0, 160))
        x = 0
        for c in full:
            b.paste(c, (x, 22)); x += c.width + gap
        x = 0
        for c in zoom:
            b.paste(c, (x, 22 + full[0].height + gap)); x += c.width + gap
        blocks.append(b)
    sheet = Image.new("RGB", (width, sum(b.height for b in blocks)), "white")
    y = 0
    for b in blocks:
        sheet.paste(b, (0, y)); y += b.height
    sheet.save(OUT / "panel_adair_s11_s41_s48_s54.jpg", quality=90)
    (OUT / "panel_adair_s11_s41_s48_s54.json").write_text(json.dumps(record, indent=2))
    print("saved", OUT / "panel_adair_s11_s41_s48_s54.jpg", "| S54 iteration", iters["S54"])


if __name__ == "__main__":
    main()
