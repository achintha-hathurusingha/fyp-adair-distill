"""Reconstruct the two S48 spike-dump batches from the current data code.

The trainer dumps the exact (degraded, clean) micro-batches of an optimizer step whose
grad norm exceeds train.spike_dump_threshold (trainer.py:1498-1531). Matching them
bit-exactly against dataset[sampler batch k] proves (a) the on-disk data code + data
reproduce what training actually saw, and (b) WHICH sampler batch fed that step, i.e.
whether a resumed segment continued the stream or restarted it.

S48 segments (train.log / resumes.jsonl): start 0, resumed at 39000 (devon),
45000 (aberdeen), 57000 (devon).  Step s in a segment starting at s0 consumes sampler
batches 2*(s-s0) and 2*(s-s0)+1 if the stream restarts at each resume, or 2*s, 2*s+1
if it continues.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, s48_dataset, s48_sampler  # noqa: E402

RUN = REPO / "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/spikes"
SPIKES = {"step_31480_gn_3.119e+02.pt": (31480, 0),
          "step_79948_gn_2.000e+02.pt": (79948, 57000)}


def main() -> None:
    ds, cfg = s48_dataset(cache_images=False)
    sampler = s48_sampler(ds, cfg)
    want = set()
    cands = {}
    for name, (step, s0) in SPIKES.items():
        c = {"restart@resume": 2 * (step - s0), "continuous": 2 * step}
        cands[name] = c
        for b in c.values():
            want.update({b - 2, b - 1, b, b + 1, b + 2, b + 3})
    batches = {}
    for b, idx in enumerate(sampler):
        if b in want:
            batches[b] = idx
        if b > max(want):
            break
    print(f"dataset len {len(ds)}  stream_length {ds.stream_length}  sampler batches {len(sampler)}")
    for name, (step, s0) in SPIKES.items():
        d = torch.load(RUN / name, map_location="cpu", weights_only=False)
        mbs = d["micro_batches"]
        print(f"\n{name}: step {step}, segment start {s0}, {len(mbs)} micro-batches")
        for label, b0 in cands[name].items():
            for off in (-2, 0, 2):
                ok = []
                for j in range(2):
                    idx = batches[b0 + off + j]
                    deg = torch.stack([ds[i][0] for i in idx])
                    cln = torch.stack([ds[i][1] for i in idx])
                    ok.append((torch.equal(deg, mbs[j][0]), torch.equal(cln, mbs[j][1]),
                               float((deg - mbs[j][0]).abs().max()), float((cln - mbs[j][1]).abs().max())))
                hit = all(a and b for a, b, _, _ in ok)
                print(f"  {label:15s} sampler batches {b0+off},{b0+off+1}: "
                      f"{'BIT-EXACT MATCH' if hit else 'no match'}  "
                      + "  ".join(f"[deg eq={a} maxdiff={c:.4f} | clean eq={b} maxdiff={e:.4f}]" for a, b, c, e in ok))
                if hit:
                    tasks = [ds.task_of(i) for i in batches[b0 + off]] + [ds.task_of(i) for i in batches[b0 + off + 1]]
                    print("     tasks in the spike step:", {t: tasks.count(t) for t in set(tasks)})


if __name__ == "__main__":
    main()
