"""Tables for diag_thumb.py and diag_teacher.py (prints Markdown)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name: str) -> list[dict]:
    path = HERE / name
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def main() -> None:
    thumb = load("results_thumb.jsonl")
    if thumb:
        print("## Deployable tile fix: 256 tile + channel means from a 256x256 thumbnail of the whole photo\n")
        print("| model | group | n | full image | 256 tile | tile + full-res means | tile + thumbnail means | share of tile loss recovered by thumbnail |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for model in ("S11", "S48"):
            for group in ("val424", "copy76"):
                rs = [r for r in thumb if r["model"] == model and r["group"] == group]
                if not rs:
                    continue
                m = {k: np.mean([r[k]["psnr"] for r in rs]) for k in
                     ("full", "tile", "tile_Tpool_full", "tile_Tpool_thumb")}
                d = {k: np.mean([r[k]["dark"] for r in rs]) for k in m}
                share = (m["tile_Tpool_thumb"] - m["tile"]) / (m["full"] - m["tile"])
                print(f"| {model} | {group} | {len(rs)} | " + " | ".join(
                    f"{m[k]:.3f} ({d[k]:+.1f})" for k in m) + f" | {100 * share:.0f}% |")

    for fname in ("results_teacher.jsonl", "results_teacher_dehaze.jsonl"):
        report_teacher(load(fname))


def report_teacher(teacher: list[dict]) -> None:
    if teacher:
        print(f"\n## {teacher[0]['model']} teacher (full image)\n")
        for group in ("val424", "copy76"):
            rs = [r for r in teacher if r["kind"] == "sots" and r["group"] == group]
            ps = np.mean([r["full_frame"]["psnr"] for r in rs])
            dk = np.mean([r["full_frame"]["dark"] for r in rs])
            kp = np.mean([r["k08_full_frame"]["psnr"] for r in rs])
            kd = np.mean([r["k08_full_frame"]["dark"] for r in rs])
            kr = np.median([r["k08_ratio_of_means"] for r in rs])
            print(f"- SOTS {group} (n={len(rs)}): {ps:.3f} dB, dark {dk:+.2f}/255; input x0.8: "
                  f"{kp:.3f} dB vs 0.8*target, dark {kd:+.2f} (equivariant would be {0.8 * dk:+.2f}), "
                  f"output-mean ratio {kr:.3f}")
        homog = [r for r in teacher if r["kind"] == "homog"]
        settings = [k for k in homog[0] if k.startswith("t")]
        print(f"\n| {teacher[0]['model']} | n | " + " | ".join(f"{s} PSNR (dark)" for s in settings) + " |")
        print("|---|---:|" + "---:|" * len(settings))
        for group in ("seen", "unseen"):
            rs = [r for r in homog if r["group"] == group]
            print(f"| {group} | {len(rs)} | " + " | ".join(
                f"{np.mean([r[s]['psnr'] for r in rs]):.2f} ({np.mean([r[s]['dark'] for r in rs]):+.1f})"
                for s in settings) + " |")


if __name__ == "__main__":
    main()
