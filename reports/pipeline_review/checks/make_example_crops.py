"""Render 9 real S48 training samples (3 per task) as degraded | clean | 4x|degraded-clean|,
taken from the first sampler batches of the actual run (seed 0), with provenance.

Alignment reads off the third panel: for derain it should contain only streaks, for
dehaze only a smooth veil, for denoise only noise -- any image EDGES there would mean
the pair is shifted, flipped or rotated relative to each other.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_alignment_aug import rederive  # noqa: E402
from common import REPO, s48_dataset, s48_sampler  # noqa: E402

S = 2           # upscale factor
P = 128


def edge_overlay(d, c):
    """R = gradient magnitude of the degraded crop, G = of the clean crop (each normalised
    to its own 99th percentile). Aligned edges coincide -> yellow; a shifted/flipped pair
    would show separate red and green edges."""
    import torch

    def grad(x):
        g = x.mean(0)
        gx = torch.zeros_like(g); gy = torch.zeros_like(g)
        gx[:, 1:] = g[:, 1:] - g[:, :-1]; gy[1:, :] = g[1:, :] - g[:-1, :]
        m = (gx ** 2 + gy ** 2).sqrt()
        return (m / (torch.quantile(m.flatten(), 0.99) + 1e-6)).clamp(0, 1)
    return torch.stack([grad(d), grad(c), torch.zeros_like(grad(d))])


def to_img(t):
    return Image.fromarray((t.numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8))


def main() -> None:
    ds, cfg = s48_dataset(cache_images=False)
    sampler = s48_sampler(ds, cfg)
    want = {"denoise": [], "derain": [], "dehaze": []}
    sig_seen = set()
    for b, idx in enumerate(sampler):
        for i in idx:
            t = ds.task_of(i)
            if t == "denoise":
                s = ds.sigmas[(i % ds.stream_length) % 3]
                if s in sig_seen:
                    continue
                sig_seen.add(s)
            if len(want[t]) < 3:
                want[t].append((b, i))
        if all(len(v) == 3 for v in want.values()):
            break
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    pw = P * S; gap = 6; sgap = 28; head = 64
    W = 3 * (3 * pw + 2 * gap) + 2 * sgap + 20
    H = 3 * (pw + head + 20) + 40
    canvas = Image.new("RGB", (W, H), "white")
    dd = ImageDraw.Draw(canvas)
    dd.text((10, 8), "S48-ENCKD training crops (seed 0, first sampler batches). Each sample: degraded | clean | 4x|degraded - clean| (dehaze: edge overlay, R=degraded G=clean, yellow=coincident)",
            fill="black", font=font)
    y = 40
    for task in ("denoise", "derain", "dehaze"):
        x = 10
        for b, i in want[task]:
            d, c, prov = ds[i]
            _, _, _, meta = rederive(ds, i)
            if task == "dehaze":
                diff = edge_overlay(d, c)
            else:
                diff = ((d - c).abs() * 4).clamp(0, 1)
            for k, t in enumerate((d, c, diff)):
                canvas.paste(to_img(t).resize((pw, pw), Image.NEAREST), (x + k * (pw + gap), y + head))
            txt1 = (f"{task}  idx {i}  (sampler batch {b})" +
                    (f"  sigma={prov['sigma']:.0f}" if task == "denoise" else ""))
            src = meta["file"] if task == "denoise" else f"{meta['file']} -> {meta['target']}"
            txt2 = f"{src}  ({meta['h']}x{meta['w']})"
            txt3 = f"crop top={meta['top']} left={meta['left']}  hflip={int(meta['flip'])}  rot90 k={meta['k']}"
            for r, tline in enumerate((txt1, txt2, txt3)):
                dd.text((x, y + 2 + 20 * r), tline, fill="black", font=font)
            x += 3 * pw + 2 * gap + sgap
        y += pw + head + 20
    out = REPO / "reports/pipeline_review/example_training_crops.png"
    canvas.save(out)
    print("wrote", out)
    for task, v in want.items():
        print(task, v)


if __name__ == "__main__":
    main()
