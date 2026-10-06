"""Unpack official real-haze ZIP pairs into AdaIR's final-test layout.

Run from the repository root after downloading official ZIPs into
data/raw/dehaze_real. This script writes only new files inside the allowed
real-haze data directories and SOURCES.md.
"""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path

from PIL import Image

from src.data.datasets import build_dataset
from src.utils.config import REPO_ROOT


RAW = REPO_ROOT / "data/raw/dehaze_real"
TEST = REPO_ROOT / "data/test/dehaze"
SETS = {
    "O-HAZE": ("O-HAZE.zip", "ohaze", "o", 45,
               "https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/O-HAZE.zip"),  # page links the dead www. host (404); same file, official data host
    "NH-HAZE": ("NH-HAZE.zip", "nhhaze", "n", 55,
                "https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/files/NH-HAZE.zip"),
}
NH_TERMS = (
    "How to cite NH-HAZE dataset:\n\n"
    "We grant permission to use and publish all images\u00a0 on this website. However, if you use our NH-HAZE dataset, please cite the papers:"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def classify(name: str):
    path = Path(name)
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
        return None
    match = re.search(r"(?<!\d)(\d{1,2})(?!\d)", path.stem)
    if not match:
        return None
    number = int(match.group(1))
    lower = path.stem.lower() + " " + (path.parent.name.lower() if path.parent.name.lower() in
                                      ("hazy", "input", "gt", "clear", "clean", "target") else "")
    if any(word in lower for word in ("hazy", "input")):
        kind = "input"
    elif any(word in lower for word in ("gt", "clear", "clean", "target", "haze-free", "haze_free")):
        kind = "target"
    else:
        return None
    return number, kind


def resized_pair(hazy: Image.Image, gt: Image.Image):
    hazy, gt = hazy.convert("RGB"), gt.convert("RGB")
    native_hazy, native_gt = hazy.size, gt.size
    if native_hazy != native_gt:
        raise ValueError(f"native pair size mismatch: {native_hazy} vs {native_gt}")
    longest = max(hazy.size)
    if longest > 1024:
        factor = 1024 / longest
        size = tuple(max(1, round(d * factor)) for d in hazy.size)
        hazy = hazy.resize(size, Image.Resampling.LANCZOS)
        gt = gt.resize(size, Image.Resampling.LANCZOS)
    return hazy, gt, native_hazy, native_gt


def main():
    if (RAW / "SOURCES.md").exists():
        raise FileExistsError(RAW / "SOURCES.md")
    lines = ["# Official real-haze sources and preparation", "",
             "Preparation: each hazy/GT pair is decoded as RGB. When the native longer side exceeds 1024 px, both are resized by the same factor 1024 / native longer side with Pillow LANCZOS; dimensions are rounded to nearest integer. The saved files are PNG. AdaIR's test loader subsequently centre-crops each stored image to a multiple of 16. Sizes below are width × height before that loader crop.", ""]
    for set_name, (zip_name, folder, prefix, expected, url) in SETS.items():
        path = RAW / zip_name
        lines += [f"## {set_name}", "", f"Official page: {'https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/' if prefix == 'o' else 'https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/'}  ",
                  f"ZIP URL: {url}  "]
        if not path.exists():
            lines += ["Status: skipped. The ZIP link on the official page returned HTTP 404 on 2026-10-04. No third-party mirror used.  ",
                      "ZIP size: unavailable.  ", "SHA-256: unavailable.  ", "Licence/terms text on official page: none stated.", ""]
            continue
        bytes_on_disk = path.stat().st_size
        digest = sha256(path)
        lines += [f"ZIP size: {bytes_on_disk:,} bytes.  ", f"SHA-256: `{digest}`.  "]
        if prefix == "n":
            lines += ["Licence/terms text on official page (verbatim):", "", "> " + NH_TERMS.replace("\n\n", "\n>\n> "), ""]
        else:
            lines += ["Licence/terms text on official page: none stated.", ""]
        root = TEST / folder
        if root.exists():
            raise FileExistsError(root)
        with zipfile.ZipFile(path) as z:
            images = {}
            for name in z.namelist():
                key = classify(name)
                if key is None:
                    continue
                if key in images:
                    raise ValueError(f"duplicate image for {key}: {images[key]}, {name}")
                images[key] = name
            ids = sorted(i for i, kind in images if kind == "input" and (i, "target") in images)
            if len(ids) != expected:
                raise ValueError(f"{set_name}: {len(ids)} pairs, expected {expected}; archive samples: {z.namelist()[:15]}")
            (root / "input").mkdir(parents=True)
            (root / "target").mkdir()
            lines += [f"Prepared pairs: {len(ids)}.", "", "| ID | Source hazy | Source GT | Native hazy | Native GT | Stored both |",
                      "|---|---|---|---:|---:|---:|"]
            for i in ids:
                hazy_name, gt_name = images[(i, "input")], images[(i, "target")]
                with Image.open(io.BytesIO(z.read(hazy_name))) as h, Image.open(io.BytesIO(z.read(gt_name))) as g:
                    hazy, gt, nh, ng = resized_pair(h, g)
                    id_ = f"{prefix}{i:02d}"
                    hazy.save(root / "input" / f"{id_}_hazy.png")
                    gt.save(root / "target" / f"{id_}.png")
                    size = hazy.size
                fmt = lambda v: f"{v[0]}×{v[1]}"
                lines.append(f"| {id_} | `{hazy_name}` | `{gt_name}` | {fmt(nh)} | {fmt(ng)} | {fmt(size)} |")
                print(f"{set_name}: prepared {id_}", flush=True)
        ds = build_dataset("dehaze", root)
        if len(ds) != expected:
            raise ValueError(f"{set_name}: loader count {len(ds)} != {expected}")
        for name, hazy, gt in ds:
            if hazy.shape != gt.shape:
                raise ValueError(f"{set_name}/{name}: {hazy.shape} != {gt.shape}")
        lines += ["", f"Loader verification: {len(ds)} pairs; every pair decoded with matching tensor shapes.", ""]
        print(f"{set_name}: loader verified {len(ds)} pairs", flush=True)
    (RAW / "SOURCES.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
