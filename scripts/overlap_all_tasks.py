"""Is the train/test overlap dehaze-only, or does it affect denoise and derain too?

The SOTS contamination was found by CONTENT -- 64x64 grayscale normalised cross-correlation
at 1.0000 -- not by filename. Dataset conventions say BSD68 is disjoint from BSD400/WED and
that Rain100L's test split is disjoint from its train split, but "the convention says so" is
exactly the assumption that failed for RESIDE. So test all three the same way.

A negative result here is as valuable as a positive one: "we checked all three tasks and
only dehazing is contaminated" is a far stronger claim than "we checked dehazing".

Method, identical to scripts/make_sots_clean.py: every test CLEAN image against every
training CLEAN image, 64x64 grayscale, mean-subtracted normalised cross-correlation.
Same-image pairs score 1.0000; unrelated photographs score well below 0.5, so a 0.95
threshold sits near nothing.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

SAME = 0.95
SIZE = 64


def sig(path):
    """64x64 grayscale, mean-subtracted, unit-norm -- so a dot product IS the NCC."""
    try:
        a = np.asarray(Image.open(path).convert("L").resize((SIZE, SIZE)), dtype=np.float32)
    except Exception:
        return None
    a -= a.mean()
    n = np.linalg.norm(a)
    return None if n < 1e-6 else (a / n).ravel()


def bank(paths, label):
    out, names = [], []
    for p in paths:
        s = sig(p)
        if s is not None:
            out.append(s); names.append(os.path.basename(p))
    print("    %-28s %d images" % (label, len(out)))
    return (np.stack(out) if out else np.zeros((0, SIZE * SIZE), np.float32)), names


def check(task, test_paths, train_paths):
    print("  == %s ==" % task)
    T, tn = bank(test_paths, "test (clean targets)")
    R, rn = bank(train_paths, "train (clean sources)")
    if len(T) == 0 or len(R) == 0:
        print("    SKIPPED -- one side empty")
        return None
    hits = []
    # chunked so a big training bank does not blow memory
    for i in range(0, len(T), 64):
        block = T[i:i + 64] @ R.T                       # (b, n_train) NCC
        best = block.max(axis=1)
        arg = block.argmax(axis=1)
        for j, (b, a) in enumerate(zip(best, arg)):
            if b >= SAME:
                hits.append((tn[i + j], rn[a], float(b)))
    print("    OVERLAP: %d of %d test images match a training image at NCC >= %.2f"
          % (len(hits), len(T), SAME))
    if hits:
        for h in hits[:6]:
            print("      %-24s <- %-24s  %.4f" % h)
        if len(hits) > 6:
            print("      ... and %d more" % (len(hits) - 6))
    else:
        # report how close the nearest miss was, so "no overlap" is informative
        near = []
        for i in range(0, len(T), 64):
            near.append((T[i:i + 64] @ R.T).max(axis=1))
        m = np.concatenate(near)
        print("    highest similarity found: %.4f (clean -- nothing near the threshold)"
              % m.max())
    return dict(task=task, n_test=len(T), n_train=len(R), n_overlap=len(hits),
                pct=100.0 * len(hits) / len(T),
                examples=[{"test": a, "train": b, "ncc": c} for a, b, c in hits[:25]])


def main():
    res = {}
    # ---- denoise: BSD68 test vs the denoise training pool -------------------------
    res["denoise"] = check(
        "DENOISE  BSD68 vs Train/Denoise",
        sorted(glob.glob("data/test/denoise/bsd68/*")),
        sorted(glob.glob("data/Train/Denoise/*")))

    # ---- derain: Rain100L test targets vs derain training targets -----------------
    res["derain"] = check(
        "DERAIN  Rain100L vs Train/Derain",
        sorted(glob.glob("data/test/derain/rain100L/target/*")),
        sorted(glob.glob("data/Train/Derain/target/*")))

    # ---- dehaze: re-confirm the known result on the same code path ----------------
    res["dehaze"] = check(
        "DEHAZE  SOTS-outdoor vs Train/Dehaze/clear",
        sorted(glob.glob("data/dehaze/RESIDE/SOTS/outdoor/target/*")),
        sorted(glob.glob("data/Train/Dehaze/clear/*")))

    print("\n  SUMMARY")
    print("  %-10s %8s %9s %10s" % ("task", "n_test", "overlap", "percent"))
    for k, v in res.items():
        if v:
            print("  %-10s %8d %9d %9.1f%%" % (k, v["n_test"], v["n_overlap"], v["pct"]))
    json.dump(res, open("reports/overlap_all_tasks.json", "w"), indent=2)
    print("\n  wrote reports/overlap_all_tasks.json")


if __name__ == "__main__":
    main()
