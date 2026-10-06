"""Measured task mixture of the S48 loader, plus file-exposure under the run's real
(resume-replayed) batch schedule versus an uninterrupted run (the S47 control).

1. 200 batches drawn through the REAL DataLoader (build_multitask_loader, 4 workers):
   per-micro-batch and per-optimizer-step (accum 2) task counts, sigma shares.
2. The full 180,000-micro-batch sampler plan (indices only, no decoding): task shares,
   and per-file exposure for each task.
3. S48's actual schedule. train.log/resumes.jsonl: segments [0,39k), [39k,45k), [45k,57k),
   [57k,90k) optimizer steps; each resume restarts the sampler at batch 0 (proved by
   check_spike_replay.py), so segment j consumed sampler batches [0, 2*len_j).
4. AdaIR's own mixture for comparison (repeat multipliers in its dataset_utils.py).
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import s48_dataset, s48_loader, s48_sampler  # noqa: E402

NAMES = {0: "denoise", 1: "derain", 2: "dehaze"}


def main() -> None:
    print("== 1. 200 batches through the real DataLoader (provenance labels) ==")
    loader, cfg = s48_loader(num_workers=4)
    per_batch = []; sig = collections.Counter()
    for j, (d, c, m) in enumerate(loader):
        t = m["task"].tolist()
        per_batch.append(tuple(t.count(k) for k in range(3)))
        for tk, s in zip(t, m["sigma"].tolist()):
            if tk == 0:
                sig[s] += 1
        if j + 1 == 200:
            break
    pb = np.array(per_batch)
    tot = pb.sum(0)
    print(f"  micro-batch size {pb.sum(1)[0]}; compositions (dn,dr,dh): {dict(collections.Counter(per_batch))}")
    print(f"  totals over 200 micro-batches: " + ", ".join(f"{NAMES[k]} {tot[k]} ({100*tot[k]/tot.sum():.2f}%)" for k in range(3)))
    steps = pb[: len(pb) // 2 * 2].reshape(-1, 2, 3).sum(1)
    print(f"  per optimizer step (accum 2 -> 32 samples): {dict(collections.Counter(map(tuple, steps)))}")
    print(f"  denoise sigma counts: {dict(sorted(sig.items()))}")
    del loader

    print("\n== 2. full sampler plan (180,000 micro-batches, indices only) ==")
    ds, cfg = s48_dataset(cache_images=False)
    sampler = s48_sampler(ds, cfg)
    plan = np.array(list(iter(sampler)), dtype=np.int64)        # (180000, 16)
    task = plan // ds.stream_length
    print(f"  plan shape {plan.shape}; task shares " + ", ".join(
        f"{NAMES[k]} {100*(task == k).mean():.3f}%" for k in range(3)))
    nfiles = {t: len(v) for t, v in ds.items.items()}
    print(f"  files per task {nfiles}; stream_length {ds.stream_length}")

    def exposure(batches: np.ndarray, label: str) -> None:
        idx = batches.reshape(-1)
        uniq = np.unique(idx)
        print(f"  [{label}] micro-batches {len(batches)}, samples {idx.size}, distinct samples {uniq.size} "
              f"({100*uniq.size/idx.size:.1f}% fresh, {100*(1-uniq.size/idx.size):.1f}% exact replays)")
        for k, t in NAMES.items():
            sel = idx[(idx // ds.stream_length) == k]
            loc = sel % ds.stream_length
            f = np.bincount(loc % nfiles[t], minlength=nfiles[t])
            fu = np.bincount(np.unique(sel) % ds.stream_length % nfiles[t], minlength=nfiles[t])
            line = (f"     {t:8s} visits/file mean {f.mean():8.1f} [min {f.min()} max {f.max()}]  "
                    f"distinct crops/file mean {fu.mean():8.1f}  files never seen {(f == 0).sum()}")
            if t == "dehaze":
                # visits per CLEAR scene (35 hazy variants each)
                tg = np.array([p[1].name for p in ds.items[t]])
                _, inv = np.unique(tg, return_inverse=True)
                sc = np.bincount(inv, weights=f)
                line += f"  | per clear scene mean {sc.mean():.0f} [min {sc.min():.0f} max {sc.max():.0f}]"
            print(line)

    exposure(plan, "uninterrupted 90k (= S47 control)")
    segs = [(0, 39000), (39000, 45000), (45000, 57000), (57000, 90000)]
    s48 = np.concatenate([plan[: 2 * (b - a)] for a, b in segs])
    exposure(s48, "S48 actual, 3 resumes")
    rep = collections.Counter()
    for a, b in segs:
        rep.update(range(0, 2 * (b - a)))
    hist = collections.Counter(rep.values())
    print(f"  S48: sampler batches consumed k times: {dict(sorted(hist.items()))}; "
          f"never consumed: {len(plan) - len(rep)} (batches {max(rep)+1}..{len(plan)-1})")
    late = plan[: 2 * (90000 - 57000)]
    print(f"  S48 steps 57k-90k (final cosine tail) re-used sampler batches 0..{2*(90000-57000)-1} = "
          f"the data of steps 0..{90000-57000-1}")

    print("\n== 4. AdaIR reference mixture (dataset_utils.py:155-168 multipliers) ==")
    dn = 5144 * 3 * 3; dr = 200 * 120; dh = 72135
    s = dn + dr + dh
    print(f"  AdaIR per-epoch: denoise {dn} ({100*dn/s:.1f}%), derain {dr} ({100*dr/s:.1f}%), dehaze {dh} ({100*dh/s:.1f}%)")
    print(f"  this repo: 33.3% / 33.3% / 33.3% per optimizer step (balanced sampler) -> derain x{(1/3)/(dr/s):.2f}, "
          f"dehaze x{(1/3)/(dh/s):.2f}, denoise x{(1/3)/(dn/s):.2f} relative to AdaIR")


if __name__ == "__main__":
    main()
