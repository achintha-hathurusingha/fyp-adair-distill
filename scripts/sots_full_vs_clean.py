"""Settle the dehaze dataset question by measurement rather than arithmetic.

The claim under test: AdaIR's published SOTS figure of 31.06 dB is roughly 1 dB above
our measurement of the same checkpoint (30.0719) because the published number is computed
on the full 500-image SOTS-outdoor split, 75 scenes of which also appear in the OTS
training set the model was trained on.

Three scores, one harness, one checkpoint:
  FULL      all 500 hazy images  -- should reproduce the paper's 31.06 if the claim holds
  CLEAN     the 417-scene subset with zero training overlap -- should reproduce 30.0719
  OVERLAP   only the images whose scene is in OTS training -- the memorised ones

If FULL lands at ~31.06 and OVERLAP is far above CLEAN, the explanation is confirmed and
stops being an inference.
"""
import json
import os
import sys

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch

from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.data.datasets import build_dataset
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, load_paths

FULL = "data/dehaze/RESIDE/SOTS/outdoor"
CLEAN = "data/test/dehaze/sots_clean"
TRAIN_CLEAR = "data/Train/Dehaze/clear"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def stem(name):
    return os.path.splitext(os.path.basename(str(name)))[0].split("_")[0]


def main():
    paths = load_paths()
    ck = REPO_ROOT / "ckpt" / "adair3d.ckpt"
    if not ck.exists():
        cands = list((REPO_ROOT / "ckpt").glob("*adair*3d*")) or \
                list(REPO_ROOT.glob("**/adair3d.ckpt"))
        if not cands:
            raise SystemExit("adair3d checkpoint not found")
        ck = cands[0]
    print("  teacher: %s" % ck)
    teacher = load_teacher(ck, device=DEV)

    train_scenes = {os.path.splitext(f)[0] for f in os.listdir(TRAIN_CLEAR)}
    print("  OTS training clear scenes: %d" % len(train_scenes))

    rows = {}
    for label, root in (("FULL (all SOTS-outdoor)", FULL), ("CLEAN (no overlap)", CLEAN)):
        ds = list(build_dataset("dehaze", root))
        res = evaluate(teacher, iter(ds), name=label, config=ADAIR_DEFAULT,
                       device=DEV, keep_per_image=True)
        rows[label] = dict(psnr=float(res.psnr), n=len(res.per_image),
                           per_image=[(r.get("name"), float(r["psnr"]))
                                      for r in res.per_image])
        print("  %-26s n=%-4d PSNR %.4f" % (label, len(res.per_image), res.psnr))

    # split FULL into overlapping vs non-overlapping by scene id
    full = rows["FULL (all SOTS-outdoor)"]["per_image"]
    ov = [p for n, p in full if stem(n) in train_scenes]
    no = [p for n, p in full if stem(n) not in train_scenes]
    print()
    print("  --- decomposing the FULL split by training overlap ---")
    if ov:
        print("  OVERLAP  (scene IS in OTS training) n=%-4d PSNR %.4f" % (len(ov), sum(ov)/len(ov)))
    if no:
        print("  DISJOINT (scene NOT in training)    n=%-4d PSNR %.4f" % (len(no), sum(no)/len(no)))
    if ov and no:
        print("  memorisation advantage: %+.4f dB" % (sum(ov)/len(ov) - sum(no)/len(no)))

    out = {k: {"psnr": v["psnr"], "n": v["n"]} for k, v in rows.items()}
    out["overlap"] = {"psnr": sum(ov)/len(ov) if ov else None, "n": len(ov)}
    out["disjoint"] = {"psnr": sum(no)/len(no) if no else None, "n": len(no)}
    out["paper_reported"] = 31.06
    open("reports/sots_full_vs_clean.json", "w").write(json.dumps(out, indent=2))
    print("\n  wrote reports/sots_full_vs_clean.json")


if __name__ == "__main__":
    main()
