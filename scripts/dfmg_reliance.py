"""Does the trained student actually RELY on its frequency-mining block?

This is the student-side analogue of the teacher's mask on/off ablation: take ONE
trained network and switch the frequency path off at INFERENCE, so the weights are
identical and only the mechanism changes. It answers a different question from the
train-time A/B (architecture with vs without DFMG):

  train-time A/B  -> "does having the block help you learn a better network?"
  inference A/B   -> "does the network you learned actually route work through it?"

Those can disagree. If the block is load-bearing, bypassing it must cost PSNR on
exactly the task the train-time A/B said it helps (dehaze). If bypassing costs ~0,
the +0.404 dB dehaze gain came from something other than the frequency mechanism
(extra parameters, regularisation, optimisation path) and the mechanistic story
does not hold.

Paired per-image, so we get a win rate and a signed test, not just a mean.
"""
import glob
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch

from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.models.decoder_freq_mining import DecoderFreqMiningGate
from src.train.train import build_model
from src.utils.config import load_paths

REPO = Path("/home/minura/fyp-adair-distill")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# (label, task, relative eval root, extra build_dataset kwargs)
SETS = [
    ("denoise_s15", "denoise", "test/denoise/bsd68", dict(sigma=15, seed_mode="filename")),
    ("denoise_s25", "denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename")),
    ("denoise_s50", "denoise", "test/denoise/bsd68", dict(sigma=50, seed_mode="filename")),
    ("derain",      "derain",  "test/derain/rain100L", {}),
    ("dehaze",      "dehaze",  "test/dehaze/sots_clean", {}),
]


def load(run_glob):
    cks = sorted(glob.glob(os.path.join(run_glob, "last.pth")), key=os.path.getmtime)
    if not cks:
        raise SystemExit("no last.pth under " + run_glob)
    ck = torch.load(cks[-1], map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])          # raw weights, not EMA -- matches rescore
    model.eval().to(DEV)
    return model, ck.get("iteration"), cks[-1]


def per_image_psnr(model, task, root, kw, label):
    ds = build_dataset(task, root, **kw)
    res = evaluate(model, iter(ds), name=label, config=ADAIR_DEFAULT,
                   device=DEV, keep_per_image=True)
    rows = {}
    for r in res.per_image:
        key = r.get("name") or r.get("file") or r.get("image") or len(rows)
        rows[key] = float(r["psnr"])
    return rows, float(res.psnr)


def sign_test_p(deltas):
    """Two-sided exact binomial sign test on non-zero paired deltas."""
    from math import comb
    nz = [d for d in deltas if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0, 0
    k = sum(1 for d in nz if d > 0)
    tail = min(k, n - k)
    p = sum(comb(n, i) for i in range(0, tail + 1)) / (2.0 ** n) * 2.0
    return min(1.0, p), n


def main():
    run_glob = sys.argv[1] if len(sys.argv) > 1 else "runs/b0v3_dfmg/*/*"
    model, it, path = load(run_glob)

    gates = [m for m in model.modules() if isinstance(m, DecoderFreqMiningGate)]
    print("checkpoint : %s" % path)
    print("iteration  : %s" % it)
    print("DFMG gates : %d" % len(gates))
    if not gates:
        raise SystemExit("this checkpoint has no frequency-mining block -- nothing to ablate")

    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO / data_root

    # --- the switch: the block is residual (returns x + y), so bypassing it is
    # --- exactly "return x" -- no weights change, only the mechanism is removed.
    orig_forward = DecoderFreqMiningGate.forward

    out = {}
    print("\n%-12s %9s %9s %9s %8s %9s %7s" %
          ("set", "DFMG on", "bypassed", "cost", "win%", "p(sign)", "n"))
    print("-" * 74)
    for label, task, rel, kw in SETS:
        root = data_root / rel
        if not root.exists():
            print("  %-12s MISSING %s" % (label, root))
            continue

        DecoderFreqMiningGate.forward = orig_forward
        on, on_agg = per_image_psnr(model, task, str(root), kw, label)

        DecoderFreqMiningGate.forward = lambda self, x: x      # bypass
        off, off_agg = per_image_psnr(model, task, str(root), kw, label)
        DecoderFreqMiningGate.forward = orig_forward

        common = [k for k in on if k in off]
        deltas = [on[k] - off[k] for k in common]              # >0 => block helps
        p, n = sign_test_p(deltas)
        wins = 100.0 * sum(1 for d in deltas if d > 0) / max(1, len(deltas))
        out[label] = dict(on=on_agg, off=off_agg, cost=on_agg - off_agg,
                          mean_delta=statistics.fmean(deltas) if deltas else 0.0,
                          win_pct=wins, p_sign=p, n=len(deltas))
        print("%-12s %9.4f %9.4f %+9.4f %7.1f%% %9.2e %7d"
              % (label, on_agg, off_agg, on_agg - off_agg, wins, p, len(deltas)))

    dn = [out[k]["cost"] for k in ("denoise_s15", "denoise_s25", "denoise_s50") if k in out]
    if dn:
        print("\ndenoise (mean of 3 sigmas): %+.4f" % statistics.fmean(dn))
    dst = REPO / "reports" / "dfmg_reliance.json"
    dst.write_text(json.dumps(
        dict(checkpoint=str(path), iteration=it, n_gates=len(gates), sets=out), indent=2))
    print("wrote %s" % dst)


if __name__ == "__main__":
    main()
