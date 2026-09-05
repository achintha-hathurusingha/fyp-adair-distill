"""Verify the torchvision DCNv2 shim used to run AirNet (sots_overlap_audit.py).

mmcv has no wheel that imports against this box torch build, so AirNet runs with
torchvision.ops.deform_conv2d standing in for mmcv.ops.modulated_deform_conv2d.
The two are the same DCNv2 operator, but "should be the same" is not evidence.

This scores the released All.pth on the two tasks whose published numbers do NOT
involve the SOTS overlap question -- BSD68 denoising and Rain100L deraining --
through our harness. If the shim mis-reads the learned offset/mask layout the
restoration degrades; matching AirNet published numbers on both tasks is what
licenses using it for the dehaze measurement.

AirNet (CVPR 2022) Table 2, 3-degradation all-in-one:
    BSD68 sigma=15 33.92 | sigma=25 31.26 | sigma=50 28.00 | Rain100L 34.90
"""
import os
import sys

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch

from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.data.datasets import build_dataset

import importlib
audit = importlib.import_module("scripts.sots_overlap_audit")

PUBLISHED = {"bsd68 s15": 33.92, "bsd68 s25": 31.26, "bsd68 s50": 28.00,
             "rain100L": 34.90}
DEV = "cuda" if torch.cuda.is_available() else "cpu"

model = audit.build_airnet()

jobs = [("bsd68 s15", "denoise", "data/test/denoise/bsd68", {"sigma": 15}),
        ("bsd68 s25", "denoise", "data/test/denoise/bsd68", {"sigma": 25}),
        ("bsd68 s50", "denoise", "data/test/denoise/bsd68", {"sigma": 50}),
        ("rain100L", "derain", "data/test/derain/rain100L", {})]

for label, task, root, kw in jobs:
    ds = list(build_dataset(task, root, **kw))
    res = evaluate(model, iter(ds), name=label, config=ADAIR_DEFAULT,
                   device=DEV, keep_per_image=False)
    pub = PUBLISHED[label]
    print("  %-11s n=%-4d ours %.4f   published %.2f   delta %+.4f"
          % (label, res.n_images, res.psnr, pub, res.psnr - pub))
