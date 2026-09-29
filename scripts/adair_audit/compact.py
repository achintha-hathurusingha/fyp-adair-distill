"""Deduplicate completed trace archives with hard links; tensor bytes stay lossless."""
import json
import os
from collections import defaultdict

from .common import OUT


def main():
    groups = defaultdict(list)
    removed = 0
    for directory in (OUT / "traces").glob("*/*"):
        if not (directory / "verified.json").exists():
            continue  # Never touch a trace being written.
        rows = json.loads((directory / "index.json").read_text())
        referenced = {name for row in rows for name in row.get("files", {}).values()}
        for path in directory.glob("tensor_*.zst"):
            if path.name not in referenced:
                removed += path.stat().st_size
                path.unlink()
            else:
                groups[path.name.split(".")[0]].append(path)
    for paths in groups.values():
        source = min(paths, key=lambda p: p.stat().st_size)
        for path in paths:
            if path.stat().st_ino == source.stat().st_ino:
                continue
            temporary = path.with_name(path.name + ".linktmp")
            os.link(source, temporary)
            removed += path.stat().st_size
            temporary.replace(path)
    print(f"Deduplicated/unreferenced logical bytes removed: {removed:,}")


if __name__ == "__main__":
    main()
