"""Confirm the StarIR / BioIR 3-degradation checkpoints are what their filenames say.

Both authors ship *-3D and *-5D files of identical byte length and identical
Lightning epoch/step, so the filename is the only thing distinguishing them.
Scoring them on the two CLEAN tasks (BSD68, Rain100L) against the papers' own
3-degradation table is what settles it -- a 5-task model scored here would not
land on the 3-task row.
"""
import os, sys, importlib, torch
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.data.datasets import build_dataset
audit = importlib.import_module("scripts.sots_overlap_audit")
DEV = "cuda"

for tag in sys.argv[1:]:
    print("="*30, tag)
    model = audit.BUILDERS[tag]()
    for label, task, root, kw in [
            ("bsd68 s15", "denoise", "data/test/denoise/bsd68", {"sigma": 15}),
            ("bsd68 s25", "denoise", "data/test/denoise/bsd68", {"sigma": 25}),
            ("bsd68 s50", "denoise", "data/test/denoise/bsd68", {"sigma": 50}),
            ("rain100L",  "derain",  "data/test/derain/rain100L", {})]:
        ds = list(build_dataset(task, root, **kw))
        r = evaluate(model, iter(ds), name=label, config=ADAIR_DEFAULT,
                     device=DEV, keep_per_image=False)
        print("  %-11s n=%-4d %.4f / %.4f" % (label, r.n_images, r.psnr, r.ssim))
