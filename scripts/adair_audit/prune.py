"""Drop the raw tensor archives, keep every derived reading.

The per-layer statistics (`index.json`), figure maps (`maps.npz`), input/output images and
frequency diagnostics are what the report and the per-layer CSVs are built from; none of them
reads a tensor file. Pruning therefore costs only the ability to export an exact tensor with
`archive.py`, and `evaluate --trace` regenerates a pruned trace from scratch.

Each pruned directory records what was removed in `pruned.json` so the report never claims
evidence that is no longer on disk.
"""
from __future__ import annotations

import argparse
import json

from .common import OUT, write_json

REQUIRED = ("index.json", "maps.npz", "images.npz", "frequency.json", "verified.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", nargs="*", default=[], help="conditions to leave untouched")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = (OUT / "traces").resolve()
    assert root.name == "traces" and root.parent.name == "adair_v79", root
    removed_bytes = removed_files = pruned_dirs = 0
    for directory in sorted(root.glob("*/*")):
        if directory.parent.name in args.keep:
            continue
        if not (directory / "verified.json").exists():
            print("skip (incomplete):", directory)
            continue
        missing = [f for f in REQUIRED if not (directory / f).exists()]
        if missing:
            print("skip (missing derived readings):", directory, missing)
            continue
        tensors = sorted(directory.glob("tensor_*.zst"))
        if not tensors:
            continue
        size = sum(p.stat().st_size for p in tensors)
        if not args.dry_run:
            for p in tensors:
                p.unlink()
            rows = json.loads((directory / "index.json").read_text())
            write_json(directory / "pruned.json", dict(
                removed_files=len(tensors), removed_bytes=size,
                references={r["name"]: sorted(r.get("files", {})) for r in rows if r.get("files")}
                and "see index.json 'files' keys; those archives are no longer on disk",
                note="Per-layer statistics, maps, images and frequency records are retained. "
                     "Rebuild with: python -m scripts.adair_audit.evaluate --trace"))
        removed_bytes += size
        removed_files += len(tensors)
        pruned_dirs += 1
    print(f"{'would prune' if args.dry_run else 'pruned'} {pruned_dirs} traces, "
          f"{removed_files:,} files, {removed_bytes/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
