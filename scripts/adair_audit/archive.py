"""Inspect a saved layer and optionally export its exact tensor as NumPy.

python -m scripts.adair_audit.archive TRACE_DIRECTORY --layer fre3.fft_low --output /tmp/low.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .trace import load_tensor


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--layer")
    ap.add_argument("--invocation", type=int, default=0)
    ap.add_argument("--tensor", default="output")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rows = json.loads((args.directory / "index.json").read_text())
    if args.layer is None:
        for row in rows:
            print(row["index"], row["name"], {k: v["shape"] for k, v in row["outputs"].items()})
        return
    matches = [r for r in rows if r["name"] == args.layer]
    if not matches or args.invocation >= len(matches):
        ap.error("layer/invocation not found; omit --layer to list available outputs")
    row = matches[args.invocation]
    print(json.dumps(row["outputs"][args.tensor], indent=2))
    path = args.directory / row["files"][args.tensor]
    if not path.exists():
        pruned = args.directory / "pruned.json"
        ap.error(f"tensor archive not on disk: {path.name}\n"
                 + ("This trace was pruned; statistics above are retained. Rebuild the tensors with:\n"
                    "  python -m scripts.adair_audit.evaluate --trace\n"
                    "(delete the trace directory first to force a recapture)"
                    if pruned.exists() else "The trace looks incomplete; recapture it."))
    value = load_tensor(path)
    if args.output:
        np.save(args.output, value, allow_pickle=False)


if __name__ == "__main__":
    main()
