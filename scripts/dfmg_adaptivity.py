"""Is the frequency mining's ADAPTIVITY load-bearing, or would a fixed gate do?

Deleting the block outright is a degenerate ablation: it costs 4-6.7 dB on every
task at a 100% win rate, which is what removing ANY trained residual block from
mid-network does. It says nothing about the frequency mechanism.

The sharp test keeps the block and freezes only the thing that makes it "mining":
the per-band gains `a`, normally read off the input's own band-power spectrum, are
replaced by a CONSTANT. Capacity, the filter bank, the merge and the residual are
all untouched -- the only thing removed is the input-dependence of the gate.

Two constants, two different questions:

  GLOBAL  one gate vector averaged over every image of every task
          -> is the block adaptive to the INPUT at all?
  PER-TASK one gate vector per evaluation set
          -> is it adaptive WITHIN a degradation, beyond just knowing which
             degradation it is looking at?

If GLOBAL costs a lot but PER-TASK costs ~0, the block is a degradation ROUTER: it
identifies the degradation and applies a per-degradation static filter -- which is
a real and defensible mechanism, and a much more modest claim than "per-image
adaptive frequency mining".
"""
import glob
import json
import os
import statistics
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch
import torch.nn.functional as F

from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.models.decoder_freq_mining import DecoderFreqMiningGate
from src.train.train import build_model
from src.utils.config import load_paths

REPO = Path("/home/minura/fyp-adair-distill")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

SETS = [
    ("denoise_s15", "denoise", "test/denoise/bsd68", dict(sigma=15, seed_mode="filename")),
    ("denoise_s25", "denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename")),
    ("denoise_s50", "denoise", "test/denoise/bsd68", dict(sigma=50, seed_mode="filename")),
    ("derain",      "derain",  "test/derain/rain100L", {}),
    ("dehaze",      "dehaze",  "test/dehaze/sots_clean", {}),
]

MODE = {"collect": False, "force": False}
ACC: dict[int, list] = {}      # id(module) -> [running sum, count]
FORCED: dict[int, torch.Tensor] = {}


def patched_forward(self, x):
    bands = self.bank(x)
    power = F.adaptive_avg_pool2d(bands * bands, 1)
    a = self.gate(self.excite(self.act(self.squeeze(power))))
    if MODE["collect"]:
        s = ACC.setdefault(id(self), [torch.zeros_like(a[:1]), 0])
        s[0] += a.detach().mean(dim=0, keepdim=True)
        s[1] += 1
    if MODE["force"]:
        a = FORCED[id(self)]
    y = self.out(self.merge(bands * a))
    self._last_dfc = None
    return x + y


def sign_test_p(deltas):
    nz = [d for d in deltas if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = sum(1 for d in nz if d > 0)
    tail = min(k, n - k)
    return min(1.0, sum(comb(n, i) for i in range(tail + 1)) / (2.0 ** n) * 2.0)


def run(model, task, root, kw, label):
    ds = build_dataset(task, root, **kw)
    res = evaluate(model, iter(ds), name=label, config=ADAIR_DEFAULT,
                   device=DEV, keep_per_image=True)
    rows = {}
    for i, r in enumerate(res.per_image):
        rows[r.get("name") or r.get("file") or i] = float(r["psnr"])
    return rows, float(res.psnr)


def snapshot():
    return {k: (v[0] / max(1, v[1])).clone() for k, v in ACC.items()}


def main():
    run_glob = sys.argv[1] if len(sys.argv) > 1 else "runs/b0v3_dfmg/*/*"
    cks = sorted(glob.glob(os.path.join(run_glob, "last.pth")), key=os.path.getmtime)
    ck = torch.load(cks[-1], map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    model.eval().to(DEV)
    gates = [m for m in model.modules() if isinstance(m, DecoderFreqMiningGate)]
    print("checkpoint : %s\niteration  : %s\nDFMG gates : %d"
          % (cks[-1], ck.get("iteration"), len(gates)))

    data_root = Path(load_paths()["data_root"])
    if not data_root.is_absolute():
        data_root = REPO / data_root
    avail = [(l, t, str(data_root / r), k) for l, t, r, k in SETS
             if (data_root / r).exists()]

    DecoderFreqMiningGate.forward = patched_forward

    # ---- pass 1: baseline scores, and collect the mined gates -----------------
    base, per_task_gate = {}, {}
    MODE.update(collect=True, force=False)
    for label, task, root, kw in avail:
        ACC.clear()
        rows, agg = run(model, task, root, kw, label)
        base[label] = (rows, agg)
        per_task_gate[label] = snapshot()          # this set's mean gate

    # global mean gate = mean over sets (each set contributes its own mean)
    glob_gate = {}
    for gid in per_task_gate[avail[0][0]]:
        glob_gate[gid] = sum(per_task_gate[l][gid] for l, *_ in avail) / len(avail)

    # ---- pass 2 & 3: force constant gates ------------------------------------
    out = {}
    print("\n%-12s %9s | %9s %8s %9s | %9s %8s %9s"
          % ("set", "adaptive", "GLOBALstat", "cost", "p", "TASKstat", "cost", "p"))
    print("-" * 92)
    for label, task, root, kw in avail:
        rowsA, aggA = base[label]
        res = {"adaptive": aggA}
        for name, gsrc in (("global", glob_gate), ("per_task", per_task_gate[label])):
            FORCED.clear()
            FORCED.update({k: v.to(DEV) for k, v in gsrc.items()})
            MODE.update(collect=False, force=True)
            rowsB, aggB = run(model, task, root, kw, label)
            common = [k for k in rowsA if k in rowsB]
            d = [rowsA[k] - rowsB[k] for k in common]
            res[name] = dict(psnr=aggB, cost=aggA - aggB,
                             win_pct=100.0 * sum(1 for x in d if x > 0) / max(1, len(d)),
                             p_sign=sign_test_p(d), n=len(d))
        MODE.update(collect=False, force=False)
        out[label] = res
        g, t = res["global"], res["per_task"]
        print("%-12s %9.4f | %9.4f %+8.4f %9.2e | %9.4f %+8.4f %9.2e"
              % (label, aggA, g["psnr"], g["cost"], g["p_sign"],
                 t["psnr"], t["cost"], t["p_sign"]))

    dn = [out[k]["global"]["cost"] for k in
          ("denoise_s15", "denoise_s25", "denoise_s50") if k in out]
    if dn:
        print("\ndenoise global-static cost (mean of 3 sigmas): %+.4f" % statistics.fmean(dn))
    dst = REPO / "reports" / "dfmg_adaptivity.json"
    dst.write_text(json.dumps(dict(checkpoint=cks[-1], iteration=ck.get("iteration"),
                                   sets=out), indent=2))
    print("wrote %s" % dst)


if __name__ == "__main__":
    main()
