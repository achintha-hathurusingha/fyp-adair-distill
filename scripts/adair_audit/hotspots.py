"""Per-operation cost breakdown from an AI Hub profile.

Hub reports `execution_time` as 0 for every operation in these profiles but does populate
`execution_cycles`, so cost is apportioned by cycles against the measured whole-graph time.
Cycle shares are exact; the millisecond column is that share of a measured total, not an
independently timed per-operation figure.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

from .common import OUT, write_json


def stage_of(name):
    m = re.match(r"^/([A-Za-z0-9_]+)", name or "")
    return m.group(1) if m else (name or "unknown")


def kind_of(name):
    last = (name or "").rstrip("/").split("/")[-1]
    return re.sub(r"_\d+$", "", re.sub(r"\d+$", "", last)) or "unknown"


def analyse(job="altered_static_split"):
    profile = json.loads((OUT / "hub" / job / "profile.json").read_text())
    detail = profile["execution_detail"]
    summary = profile["execution_summary"]
    total_us = summary["estimated_inference_time"]
    cycles = sum(x["execution_cycles"] for x in detail)
    def ms(c):
        return total_us / 1000 * c / cycles if cycles else 0.0
    stages, stage_ops = defaultdict(int), defaultdict(int)
    kinds, kind_ops = defaultdict(int), defaultdict(int)
    for x in detail:
        stages[stage_of(x["name"])] += x["execution_cycles"]
        stage_ops[stage_of(x["name"])] += 1
        kinds[kind_of(x["name"])] += x["execution_cycles"]
        kind_ops[kind_of(x["name"])] += 1
    result = dict(
        job=job, device=profile.get("device", {}), total_cycles=cycles,
        total_inference_us=total_us, operations=len(detail),
        compute_units={u: sum(1 for x in detail if x["compute_unit"] == u)
                       for u in sorted({x["compute_unit"] for x in detail})},
        note="execution_time is 0 for every operation in this profile; cost is apportioned "
             "by execution_cycles against the measured whole-graph inference time",
        stages=[dict(name=k, ops=stage_ops[k], cycles=v, share=v / cycles, ms=ms(v))
                for k, v in sorted(stages.items(), key=lambda kv: -kv[1])],
        kinds=[dict(name=k, ops=kind_ops[k], cycles=v, share=v / cycles, ms=ms(v))
               for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])],
        top_operations=[dict(name=x["name"], compute_unit=x["compute_unit"],
                             cycles=x["execution_cycles"],
                             share=x["execution_cycles"] / cycles, ms=ms(x["execution_cycles"]))
                        for x in sorted(detail, key=lambda z: -z["execution_cycles"])[:20]])
    write_json(OUT / "hotspots.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="altered_static_split")
    args = ap.parse_args()
    r = analyse(args.job)
    print(f"{r['operations']} ops, {r['total_inference_us']/1e6:.1f} s, units={r['compute_units']}")
    for row in r["stages"][:6]:
        print(f"  {row['ms']:10.1f} ms {row['share']*100:6.2f}%  n={row['ops']:4d}  {row['name']}")
    for row in r["top_operations"][:5]:
        print(f"  {row['ms']:10.1f} ms  {row['name']}")


if __name__ == "__main__":
    main()
