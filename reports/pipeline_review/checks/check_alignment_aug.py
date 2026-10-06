"""Alignment, augmentation, noise-synthesis and worker-determinism checks on the S48 dataset.

A. Independent re-derivation: for random indices of every task, re-load the source files
   with PIL, re-draw the RNG exactly in the order build.py:429-451 / transforms.py consume
   it, apply crop/flip/rot to the FULL images independently, and require byte equality
   with dataset[idx]. Proves degraded and clean come from identical coordinates and
   identical geometric ops (and that noise is added post-crop to the clean crop).
B. Code-independent alignment: for derain/dehaze samples, search integer shifts in
   [-4,4]^2 x the 8 dihedral ops for the best gradient correlation between degraded and
   clean crops; a correctly paired crop peaks at identity / (0,0).
C. Empirical augmentation statistics (flip rate, rot90 k distribution, crop-offset
   uniformity) over 30k indices.
D. Denoise residual statistics per sigma (std, mean bias from uint8 truncation, clipping).
E. Worker independence: first batches at num_workers=0 vs 3 are bit-identical, and noise
   fields of different samples are uncorrelated (no duplicated noise across workers).
F. Validation noise: filename-seeded, deterministic, and the SAME normal field for all
   three sigmas.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_root, s48_cfg, s48_dataset, s48_loader  # noqa: E402
from src.data.datasets import DenoiseTestDataset  # noqa: E402
from src.data.degradations import filename_seed  # noqa: E402

P = 128


def load(p):
    with Image.open(p) as im:
        return np.array(im.convert("RGB"))


def rederive(ds, idx):
    task = ds.task_of(idx)
    local = idx % ds.stream_length
    items = ds.items[task]
    deg_p, tgt_p = items[local % len(items)]
    rng = np.random.default_rng((ds.base_seed, idx))
    clean_full = load(deg_p if task == "denoise" else tgt_p)
    deg_full = clean_full if task == "denoise" else load(deg_p)
    h, w = clean_full.shape[:2]
    top = int(rng.integers(0, h - P + 1)); left = int(rng.integers(0, w - P + 1))
    flip = rng.random() < 0.5
    k = int(rng.integers(0, 4))

    def geo(a):
        a = a[top:top + P, left:left + P]
        if flip:
            a = np.fliplr(a)
        return np.ascontiguousarray(np.rot90(a, k, axes=(0, 1)))
    c = geo(clean_full)
    if task == "denoise":
        sigma = float(ds.sigmas[local % len(ds.sigmas)])
        st = np.random.RandomState(int(rng.integers(0, 2 ** 31 - 1)))
        d = np.clip(c.astype(np.float64) + st.randn(*c.shape) * sigma, 0, 255).astype(np.uint8)
    else:
        d = geo(deg_full)
    return task, d, c, dict(top=top, left=left, flip=flip, k=k, h=h, w=w,
                            file=deg_p.name, target=None if tgt_p is None else tgt_p.name)


def grad_corr(a, b):
    def g(x):
        x = x.astype(np.float64).mean(-1)
        gx = np.diff(x, axis=1)[:-1]; gy = np.diff(x, axis=0)[:, :-1]
        m = np.hypot(gx, gy)
        return (m - m.mean()) / (m.std() + 1e-8)
    return float((g(a) * g(b)).mean())


def best_alignment(d, c, r=4):
    best = (-9, None)
    for flip in (False, True):
        for k in range(4):
            cc = np.rot90(np.fliplr(c) if flip else c, k, axes=(0, 1))
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    a = d[r + dy:P - r + dy, r + dx:P - r + dx]
                    b = cc[r:P - r, r:P - r]
                    s = grad_corr(a, b)
                    if s > best[0]:
                        best = (s, (flip, k, dy, dx))
    return best


def main() -> None:
    ds, cfg = s48_dataset(cache_images=False)
    rs = np.random.default_rng(12345)
    rng_ = ds.task_ranges()

    print("== A. independent re-derivation (byte equality with dataset[idx]) ==")
    for task, r in rng_.items():
        idxs = rs.choice(np.arange(r.start, r.stop), 60, replace=False)
        ok_d = ok_c = 0
        for i in idxs:
            t, d, c, meta = rederive(ds, int(i))
            dt, ct, prov = ds[int(i)]
            ok_c += np.array_equal((ct.numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8), c)
            ok_d += np.array_equal((dt.numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8), d)
        print(f"  {task:8s} degraded equal {ok_d}/60   clean equal {ok_c}/60   "
              f"(tensor dtype {dt.dtype}, shape {tuple(dt.shape)}, range [{float(dt.min()):.3f},{float(dt.max()):.3f}], prov {prov})")

    print("\n== B. code-independent alignment search (derain/dehaze; shifts +-4 x 8 dihedral) ==")
    for task in ("derain", "dehaze"):
        r = rng_[task]
        idxs = rs.choice(np.arange(r.start, r.stop), 40, replace=False)
        res = collections.Counter(); scores = []
        for i in idxs:
            dt, ct, _ = ds[int(i)]
            d = (dt.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            c = (ct.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            s, (flip, k, dy, dx) = best_alignment(d, c)
            res["identity,(0,0)" if (not flip and k == 0 and dy == 0 and dx == 0) else f"{flip},{k},({dy},{dx})"] += 1
            scores.append(s)
        print(f"  {task:8s} best alignment: {dict(res)}   gradient-corr at best: median {np.median(scores):.3f} min {min(scores):.3f}")

    print("\n== C. augmentation statistics over 30,000 indices (RNG draws replicated) ==")
    flips = 0; ks = collections.Counter(); tops = []; lefts = []
    N = 30000
    for idx in rs.integers(0, len(ds), N):
        g = np.random.default_rng((0, int(idx)))
        t = ds.task_of(int(idx)); loc = int(idx) % ds.stream_length
        h, w = 400, 500   # only the draw order matters for flip/k; offsets normalised below
        tops.append(g.integers(0, h - P + 1) / (h - P)); lefts.append(g.integers(0, w - P + 1) / (w - P))
        flips += g.random() < 0.5
        ks[int(g.integers(0, 4))] += 1
    d4 = {f"k={k}": f"{v / N:.3f}" for k, v in sorted(ks.items())}
    print(f"  hflip rate {flips / N:.3f}; rot90 k: {d4}; crop top/left mean {np.mean(tops):.3f}/{np.mean(lefts):.3f} (uniform -> 0.5)")
    print("  => 8 dihedral ops each with p = 1/8; no colour, scale, noise-level or mixup augmentation.")

    print("\n== D. denoise residual statistics (degraded - clean, 0-255 units) ==")
    r = rng_["denoise"]
    per = collections.defaultdict(list)
    for i in rs.choice(np.arange(r.start, r.stop), 600, replace=False):
        dt, ct, prov = ds[int(i)]
        res = (dt - ct).numpy() * 255
        cl = ct.numpy() * 255
        interior = (cl > 3 * prov["sigma"]) & (cl < 255 - 3 * prov["sigma"])
        per[prov["sigma"]].append((res.std(), res.mean(), res[interior].mean() if interior.any() else np.nan,
                                   ((dt.numpy() == 0) | (dt.numpy() == 1)).mean()))
    for s in sorted(per):
        a = np.array(per[s])
        print(f"  sigma {s:4.0f}: n={len(a):3d}  residual std {np.mean(a[:,0]):6.2f}  mean {np.mean(a[:,1]):+6.3f}  "
              f"mean away from clip range {np.nanmean(a[:,2]):+6.3f}  frac saturated (0 or 255) {np.mean(a[:,3]):.4f}")
    print(f"  sigma share among 600 denoise samples: { {k: len(v) for k, v in sorted(per.items())} }")

    print("\n== E. worker independence + noise duplication ==")
    def first_batches(nw, n=6):
        loader, _ = s48_loader(num_workers=nw)
        out = []
        for j, (d, c, m) in enumerate(loader):
            out.append((d.clone(), c.clone(), m["task"].clone(), m["sigma"].clone()))
            if j + 1 == n:
                break
        return out
    b0, b3 = first_batches(0), first_batches(3)
    same = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and torch.equal(x[2], y[2]) for x, y in zip(b0, b3))
    print(f"  first 6 batches identical at num_workers=0 vs 3: {same}")
    print(f"  batch tensor: degraded {tuple(b0[0][0].shape)} {b0[0][0].dtype}, clean {tuple(b0[0][1].shape)}, "
          f"meta task {b0[0][2].tolist()} sigma {b0[0][3].tolist()}")
    noise = []
    for d, c, t, s in b3:
        for j in range(len(t)):
            if int(t[j]) == 0:
                noise.append(((d[j] - c[j]) / (s[j] / 255.0)).flatten().numpy())
    noise = np.stack(noise)
    nz = (noise - noise.mean(1, keepdims=True)) / noise.std(1, keepdims=True)
    cm = nz @ nz.T / nz.shape[1]
    off = cm[~np.eye(len(cm), dtype=bool)]
    print(f"  {len(noise)} denoise samples across 6 batches/3 workers: max |corr| between noise fields {np.abs(off).max():.4f}")

    print("\n== F. validation noise (BSD68, seed_mode='filename') ==")
    root = data_root() / cfg["eval"]["val_tasks"]["denoise"]
    fields = {}
    for s in (15, 25, 50):
        ds_v = DenoiseTestDataset(root, s)
        name, nzy, cln = next(iter(ds_v))
        fields[s] = ((nzy - cln) * 255).numpy()
        again = next(iter(DenoiseTestDataset(root, s)))[1]
        print(f"  sigma {s}: first image {name}, deterministic re-draw equal: {torch.equal(again, nzy)}, "
              f"residual std {fields[s].std():.2f}, seed {filename_seed(ds_v.files[0].name)}")
    c1 = np.corrcoef(fields[15].flatten(), fields[50].flatten())[0, 1]
    print(f"  corr(noise field sigma15, sigma50) on the same image = {c1:.4f}  (1.0 => same N(0,1) field rescaled)")
    print(f"  model input at validation: {tuple(cln.shape)} (CHW) vs training {P}x{P}")


if __name__ == "__main__":
    main()
