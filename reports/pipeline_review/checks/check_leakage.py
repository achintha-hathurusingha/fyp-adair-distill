"""Content-level leakage audit: every evaluation ground truth vs every training clean image,
ACROSS tasks (an all-in-one model sees all three training sets).

Descriptor: grayscale thumbnail, 48x48, zero-mean/unit-var; normalised cross-correlation
(NCC). Each eval image is also compared in its 90/180/270-degree rotations so a
portrait/landscape-flipped copy is caught. Same-image pairs score ~1.0; unrelated natural
images rarely exceed ~0.8. Exact pixel identity is then tested for every pair >= 0.95 of
equal shape. Top matches are rendered for visual inspection.

Also checks filename-level overlaps (BSD68 ids vs BSD400 ids) and the sots_clean exclusion
(SOTS-outdoor 500/492 -> sots_clean 424/417).
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, data_root  # noqa: E402
from src.data.build import _list_images  # noqa: E402

N = 48
OUT = REPO / "reports/pipeline_review"


def thumb(p):
    with Image.open(p) as im:
        g = im.convert("L")
        a = np.asarray(g.resize((N, N), Image.BILINEAR), dtype=np.float64)
        shape = (im.size[1], im.size[0])
    a = (a - a.mean()) / (a.std() + 1e-8)
    return a, shape


def load_set(paths, pool):
    r = pool.map(thumb, paths, chunksize=64)
    return np.stack([x[0] for x in r]), [x[1] for x in r]


def main() -> None:
    dr = data_root()
    train = {
        "denoise(BSD400+WED)": _list_images(dr / "Train/Denoise"),
        "derain target(R100L-train)": _list_images(dr / "Train/Derain/target"),
        "derain input(R100L-train)": _list_images(dr / "Train/Derain/input"),
        "dehaze clear(OTS)": _list_images(dr / "Train/Dehaze/clear"),
    }
    evals = {
        "bsd68": _list_images(dr / "test/denoise/bsd68"),
        "rain100L target": _list_images(dr / "test/derain/rain100L/target"),
        "rain100L input": _list_images(dr / "test/derain/rain100L/input"),
        "sots_clean target": _list_images(dr / "test/dehaze/sots_clean/target"),
        "SOTS-outdoor(full) target": _list_images(dr / "dehaze/RESIDE/SOTS/outdoor/target"),
    }
    with Pool(24) as pool:
        T = {k: load_set(v, pool) for k, v in train.items()}
        E = {k: load_set(v, pool) for k, v in evals.items()}

    flat_T = {k: v[0].reshape(len(v[0]), -1) for k, v in T.items()}
    rows = []
    best_pairs = []
    for ek, (ev, eshape) in E.items():
        variants = [np.stack([np.rot90(t, r) for t in ev]).reshape(len(ev), -1) for r in range(4)]
        for tk, tf in flat_T.items():
            sims = np.max(np.stack([v @ tf.T / tf.shape[1] for v in variants]), axis=0)  # (ne, nt)
            mx = sims.max(1); arg = sims.argmax(1)
            n95 = int((mx >= 0.95).sum()); n90 = int((mx >= 0.90).sum()); n80 = int((mx >= 0.80).sum())
            exact = 0
            for i in np.where(mx >= 0.95)[0]:
                a = evals[ek][i]; b = train[tk][arg[i]]
                with Image.open(a) as ia, Image.open(b) as ib:
                    xa = np.asarray(ia.convert("RGB")); xb = np.asarray(ib.convert("RGB"))
                for r in range(4):
                    xr = np.rot90(xa, r)
                    if xr.shape == xb.shape and np.array_equal(xr, xb):
                        exact += 1
                        break
                best_pairs.append((float(mx[i]), ek, a, tk, b))
            top = np.argsort(-mx)[:3]
            rows.append((ek, tk, len(ev), n95, n90, n80, exact,
                         "; ".join(f"{evals[ek][i].name}->{train[tk][arg[i]].name}:{mx[i]:.3f}" for i in top)))
            if n95 == 0:
                i = int(top[0]); best_pairs.append((float(mx[i]), ek, evals[ek][i], tk, train[tk][arg[i]]))

    print(f"{'eval set':28s} {'train set':28s} {'n':>4s} {'>=.95':>6s} {'>=.90':>6s} {'>=.80':>6s} {'pixel-identical':>15s}  top-3 matches")
    for r in rows:
        print(f"{r[0]:28s} {r[1]:28s} {r[2]:4d} {r[3]:6d} {r[4]:6d} {r[5]:6d} {r[6]:15d}  {r[7]}")

    # filename-level overlaps
    bsd68 = {p.stem for p in evals["bsd68"]}
    bsd400 = {p.stem for p in train["denoise(BSD400+WED)"] if p.suffix == ".jpg"}
    print(f"\nBSD68 ids ∩ BSD400 ids (filename): {len(bsd68 & bsd400)}")
    sots_all = {p.stem for p in evals["SOTS-outdoor(full) target"]}
    sots_cl = {p.stem for p in evals["sots_clean target"]}
    ots = {p.stem for p in train["dehaze clear(OTS)"]}
    print(f"SOTS-outdoor target ids {len(sots_all)}; ∩ OTS clear ids {len(sots_all & ots)}; "
          f"sots_clean ids {len(sots_cl)}; sots_clean ∩ OTS ids {len(sots_cl & ots)}; "
          f"excluded = {sorted(sots_all - sots_cl) == sorted(sots_all & ots)}")
    hz_all = _list_images(dr / "dehaze/RESIDE/SOTS/outdoor/input")
    hz_cl = _list_images(dr / "test/dehaze/sots_clean/input")
    print(f"SOTS hazy {len(hz_all)} -> sots_clean hazy {len(hz_cl)} (removed {len(hz_all) - len(hz_cl)})")

    # render the strongest cross-set matches for eyeballing
    best_pairs.sort(key=lambda x: -x[0])
    seen = set(); pick = []
    for s, ek, a, tk, b in best_pairs:
        key = (ek.split()[0], tk.split()[0])
        if ek.startswith("SOTS-outdoor"):
            continue
        if sum(1 for k in pick if (k[1].split()[0], k[3].split()[0]) == key) >= 2:
            continue
        pick.append((s, ek, a, tk, b))
        if len(pick) >= 10:
            break
    W = 220; H = 160
    canvas = Image.new("RGB", (2 * W + 10, len(pick) * (H + 24)), "white")
    dd = ImageDraw.Draw(canvas)
    for j, (s, ek, a, tk, b) in enumerate(pick):
        for c, p in enumerate((a, b)):
            with Image.open(p) as im:
                im = im.convert("RGB"); im.thumbnail((W, H))
                canvas.paste(im, (c * (W + 10), j * (H + 24) + 22))
        dd.text((2, j * (H + 24) + 4), f"NCC {s:.3f}  {ek}:{a.name}  vs  {tk}:{b.name}", fill="black")
    canvas.save(OUT / "leakage_top_matches.png")
    print(f"\nwrote {OUT / 'leakage_top_matches.png'} ({len(pick)} pairs)")


if __name__ == "__main__":
    main()
