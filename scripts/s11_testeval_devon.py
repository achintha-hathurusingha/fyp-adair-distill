"""S1.1 on the EVAL TEST SETS, through the project's own scoring path.

The S1.1 evaluation so far used in-training validation from history.json. This
scores the checkpoints directly on the published splits using the SAME score()
and roots() as scripts/rescore_clean.py, so the numbers are comparable to every
other figure this project reports.

last.pth, not best.pth, and for the reason rescore_clean states: these arms
validate on the test sets, so best.pth is model selection ON TEST. With a fixed
budget the final checkpoint carries no such selection.

NOTE (established 2026-09-02): score() loads ck["model"] -- RAW weights -- while
in-training validation swaps in EMA. Keeping raw for comparability with the
project's other reported numbers; the two differ by ~0.002 dB on derain.
"""
import sys, glob, os, json
sys.path.insert(0, ".")
import torch
from pathlib import Path
from scripts.rescore_clean import CLEAN, LEAKED, roots, score
from src.utils.config import load_paths

REPO = Path(".")
data_root = Path(load_paths()["data_root"])
if not data_root.is_absolute():
    data_root = REPO / data_root
device = "cuda" if torch.cuda.is_available() else "cpu"
clean_r = roots(data_root, CLEAN)
print(f"device={device}\n")

ARMS = {}
EXPLICIT = {"w16-deep 14.47M": "/tmp/s11_w16_deep.pth",
           "w24 16.63M": "/tmp/s11_w24.pth",
           "w32 29.46M": "/tmp/s11_w32.pth"}
for run, label in (("b0v3", "b0v3 7.45M"),):
    c = sorted(glob.glob(f"runs/{run}/*/*/last.pth"), key=os.path.getmtime)
    if c:
        ARMS[label] = c[-1]
    else:
        print(f"  !! no last.pth for {run}")
for label, path in EXPLICIT.items():
    if os.path.exists(path):
        ARMS[label] = path
    else:
        print(f"  !! missing {path}")

out = {}
print(f"  {'arm':<18}{'iter':>7}{'denoise':>9}{'derain':>9}{'dehaze':>9}{'mean3':>9}")
print("  " + "-" * 61)
for label, ck in ARMS.items():
    m, it = score(ck, clean_r, device)
    d, r, h = m["psnr_denoise"], m["psnr_derain"], m["psnr_dehaze"]
    out[label] = {"iteration": it, "denoise": d, "derain": r, "dehaze": h}
    print(f"  {label:<18}{it:>7}{d:>9.3f}{r:>9.3f}{h:>9.3f}{(d+r+h)/3:>9.3f}")

print()
if "w24 16.63M" in out and "w32 29.46M" in out:
    a, b = out["w24 16.63M"], out["w32 29.46M"]
    print("  w24 -> w32 on the TEST SETS, matched iteration:")
    for k in ("denoise", "derain", "dehaze"):
        print(f"    {k:<9}{a[k]:>9.3f}{b[k]:>9.3f}{b[k]-a[k]:>+9.3f}")
json.dump(out, open("reports/s11_test_eval.json", "w"), indent=2, default=float)
print("\nwrote reports/s11_test_eval.json")
