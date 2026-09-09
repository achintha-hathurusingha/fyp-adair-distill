"""spec_identity.py -- the DO-NOTHING floor: PSNR of the degraded input against
the clean target, through the same locked harness. Gives the reference against
which a misrouted specialist can be judged 'worse than not restoring at all'."""
from __future__ import annotations
import sys, os, json
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import torch
from pathlib import Path
from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT

DATA = Path("/home/minura/fyp-adair-distill/data")
DSETS = [
    ("denoise_s15", "denoise", "test/denoise/bsd68", {"sigma": 15, "seed_mode": "filename"}),
    ("denoise_s25", "denoise", "test/denoise/bsd68", {"sigma": 25, "seed_mode": "filename"}),
    ("denoise_s50", "denoise", "test/denoise/bsd68", {"sigma": 50, "seed_mode": "filename"}),
    ("rain100L", "derain", "test/derain/rain100L", {}),
    ("sots_clean", "dehaze", "test/dehaze/sots_clean", {}),
    ("a0000", "derain", "test/derain/rain100L_a0000", {}),
    ("a0225", "derain", "test/derain/rain100L_a0225", {}),
    ("a0450", "derain", "test/derain/rain100L_a0450", {}),
    ("a0675", "derain", "test/derain/rain100L_a0675", {}),
    ("a0900", "derain", "test/derain/rain100L_a0900", {}),
]
out = {}
for dname, task, rel, kw in DSETS:
    ds = build_dataset(task, DATA / rel, **kw)
    r = evaluate(lambda x: x, iter(ds), name=dname, config=ADAIR_DEFAULT,
                 device="cpu", keep_per_image=False)
    out[dname] = {"psnr": r.psnr, "ssim": r.ssim, "n": r.n_images}
    print("  identity  {:<12} psnr={:8.4f} ssim={:.4f} n={}".format(
        dname, r.psnr, r.ssim, r.n_images), flush=True)
d = [out["denoise_s{}".format(s)]["psnr"] for s in (15, 25, 50)]
out["denoise"] = sum(d) / 3
print("  identity  denoise(mean) = {:.4f}".format(out["denoise"]))
json.dump(out, open("/tmp/spec_identity.json", "w"), indent=2)
print("wrote /tmp/spec_identity.json")
