"""Image size / mode survey for every set the S48 run reads, from file headers.

Training sets via the SAME listers + pairing rule the dataset uses
(build._list_images / _listed_images / datasets.resolve_pair_target); evaluation sets via
datasets.build_dataset. Also: degraded/clean shape agreement for every training pair,
images smaller than the 128 patch, pairing statistics for dehaze, and the size the
model sees at validation after the multiple-of-16 centre crop.
"""
from __future__ import annotations

import collections
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_root, s48_cfg  # noqa: E402
from src.data.build import _list_images, _listed_images, _paired_dirs, resolve_task_sources  # noqa: E402
from src.data.datasets import build_dataset, resolve_pair_target  # noqa: E402

PATCH = 128


def hdr(p: Path):
    with Image.open(p) as im:
        return im.size[1], im.size[0], im.mode, im.format   # H, W


def survey(name, paths, pool):
    info = pool.map(hdr, paths, chunksize=256)
    H = np.array([i[0] for i in info]); W = np.array([i[1] for i in info])
    modes = collections.Counter(i[2] for i in info); fmts = collections.Counter(i[3] for i in info)
    small = int(((H < PATCH) | (W < PATCH)).sum())
    sizes = collections.Counter((h, w) for h, w in zip(H, W))
    top = ", ".join(f"{h}x{w}:{c}" for (h, w), c in sizes.most_common(4))
    print(f"{name:28s} n={len(paths):6d}  H[{H.min()}..{np.median(H):.0f}..{H.max()}]  "
          f"W[{W.min()}..{np.median(W):.0f}..{W.max()}]  <128: {small}  modes={dict(modes)}  "
          f"fmt={dict(fmts)}  common: {top}")
    return info


def main() -> None:
    cfg = s48_cfg()
    dr = data_root()
    src = resolve_task_sources(cfg["data"]["tasks"], dr)
    with Pool(24) as pool:
        print("== TRAINING (as listed by MultiTaskTrainDataset) ==")
        dn = _list_images(Path(src["denoise"]))
        dn_info = survey("denoise clean", dn, pool)
        ext = collections.Counter(p.suffix for p in dn)
        print(f"   denoise suffixes {dict(ext)}")
        for task in ("derain", "dehaze"):
            ind, tgd = _paired_dirs(task, src[task])
            inputs = _listed_images(src[task], ind)
            pairs = [(p, resolve_pair_target(p, tgd, task)) for p in inputs]
            ii = survey(f"{task} input", [a for a, _ in pairs], pool)
            tgt_unique = sorted(set(b for _, b in pairs))
            ti = dict(zip(tgt_unique, survey(f"{task} target(unique)", tgt_unique, pool)))
            mism = [(a.name, i[:2], ti[b][:2]) for (a, b), i in zip(pairs, ii) if i[:2] != ti[b][:2]]
            print(f"   {task}: pairs={len(pairs)} unique targets={len(tgt_unique)} "
                  f"targets on disk={len(_list_images(tgd))}  shape mismatches={len(mism)} {mism[:3]}")
            if task == "dehaze":
                per = collections.Counter(b for _, b in pairs)
                print(f"   dehaze hazy-per-clear: min {min(per.values())} max {max(per.values())} "
                      f"distinct counts {sorted(collections.Counter(per.values()).items())}")
                tsuf = collections.Counter(b.suffix for b in tgt_unique)
                print(f"   dehaze target suffixes {dict(tsuf)} (rule looks for <id>.png first, then falls back)")
                # name parse sanity: id_A_beta
                bad = [a.name for a, _ in pairs if len(a.stem.split('_')) != 3]
                print(f"   hazy names not of form id_A_beta: {len(bad)} {bad[:5]}")
                parts = collections.Counter(a.parent.name for a, _ in pairs)
                print(f"   hazy per part dir: {dict(parts)}")

        print("\n== EVALUATION (as built by datasets.build_dataset, base=16 centre crop) ==")
        for task, rel in cfg["eval"]["val_tasks"].items():
            ds = build_dataset(task, dr / rel, **({"sigma": 25} if task == "denoise" else {}))
            paths = ds.files if task == "denoise" else [p for p, _ in ds.pairs]
            info = survey(f"{task} val ({rel})", paths, pool)
            cropped = collections.Counter(((h // 16) * 16, (w // 16) * 16) for h, w, *_ in info)
            lost = [h * w - (h // 16 * 16) * (w // 16 * 16) for h, w, *_ in info]
            print(f"   model input after crop_to_multiple(16): "
                  + ", ".join(f"{h}x{w}:{c}" for (h, w), c in cropped.most_common(5))
                  + f"  | pixels dropped per image: mean {np.mean(lost):.0f} "
                    f"({100*np.mean([l/(h*w) for l,(h,w,*_) in zip(lost, info)]):.2f}%)")
            if task != "denoise":
                tg = sorted(set(t for _, t in ds.pairs))
                print(f"   {task} val: {len(ds.pairs)} inputs -> {len(tg)} unique targets")


if __name__ == "__main__":
    main()
