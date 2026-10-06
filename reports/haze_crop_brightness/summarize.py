"""Tables for diag.py's results.jsonl (prints Markdown; writes summary.json)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VARIANTS = ("full", "c256", "c256_T", "c128", "c128_T", "c128_Tpool", "c128_Tstrip",
            "c128_reflect", "full_Tc128pool")


def boot_ci(values: np.ndarray, groups: list[str], n: int = 2000, seed: int = 0):
    by = defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    keys = list(by)
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--out-json", default="summary.json")
    args = ap.parse_args()
    rows = [json.loads(line) for line in (HERE / args.results).read_text().splitlines()]
    model_names = sorted({r["model"] for r in rows})
    sots = [r for r in rows if r["kind"] == "sots"]
    homog = [r for r in rows if r["kind"] == "homog"]
    summary: dict = {"sots": {}, "homog": {}}

    print("## A. Same 16-aligned central 128x128 region, PSNR (dark = mean darker-than-target, /255)\n")
    print("| model | group | n | " + " | ".join(VARIANTS) + " |")
    print("|---|---|---:|" + "---:|" * len(VARIANTS))
    for model in model_names:
        for group in ("val424", "copy76"):
            rs = [r for r in sots if r["model"] == model and r["group"] == group]
            if not rs:
                continue
            scenes = [r["scene"] for r in rs]
            entry = {"n": len(rs)}
            cells = []
            for v in VARIANTS:
                ps = np.array([r[v]["psnr"] for r in rs])
                dk = np.array([r[v]["dark"] for r in rs])
                db = np.array([r[v]["psnr_debiased"] for r in rs])
                entry[v] = {"psnr": ps.mean(), "dark": dk.mean(), "psnr_debiased": db.mean()}
                cells.append(f"{ps.mean():.3f} ({dk.mean():+.1f})")
            full = np.array([r["full"]["psnr"] for r in rs])
            deltas = {}
            for v in VARIANTS[1:]:
                d = np.array([r[v]["psnr"] for r in rs]) - full
                deltas[v] = {"mean": float(d.mean()), "ci95": boot_ci(d, scenes)}
            entry["delta_vs_full"] = deltas
            c128 = np.array([r["c128"]["psnr"] for r in rs])
            gap = full - c128
            for v in ("c128_T", "c128_Tpool", "c128_Tstrip", "c128_reflect"):
                rec = np.array([r[v]["psnr"] for r in rs]) - c128
                entry.setdefault("recovered_fraction_of_c128_gap", {})[v] = float(rec.mean() / gap.mean())
            c256 = np.array([r["c256"]["psnr"] for r in rs])
            gap256 = full - c256
            rec256 = np.array([r["c256_T"]["psnr"] for r in rs]) - c256
            entry["recovered_fraction_of_c256_gap"] = float(rec256.mean() / gap256.mean())
            # does the crop's output brightness follow the crop's input brightness?
            d_in = np.array([r["input_mean_128"] - r["input_mean_full"] for r in rs])
            d_dark = np.array([r["c128"]["dark"] - r["full"]["dark"] for r in rs])
            entry["corr_dInputMean_dDark_c128"] = float(np.corrcoef(d_in, d_dark)[0, 1])
            a_p = np.array([r["affine"]["a_pred"] for r in rs])
            a_t = np.array([r["affine"]["a_tgt"] for r in rs])
            b_p = np.array([r["affine"]["b_pred"] for r in rs])
            b_t = np.array([r["affine"]["b_tgt"] for r in rs])
            entry["affine"] = {"a_pred": float(np.median(a_p)), "a_tgt": float(np.median(a_t)),
                               "b_pred": float(np.median(b_p)), "b_tgt": float(np.median(b_t)),
                               "frac_a_pred_gt_a_tgt": float((a_p > a_t).mean())}
            kp = np.array([r["k08_full_frame"]["psnr"] for r in rs])
            kd = np.array([r["k08_full_frame"]["dark"] for r in rs])
            kr = np.array([r["k08_ratio_of_means"] for r in rs])
            ff = np.array([r["full_frame"]["psnr"] for r in rs])
            fd = np.array([r["full_frame"]["dark"] for r in rs])
            entry["equivariance_k08"] = {
                "full_frame_psnr": float(ff.mean()), "full_frame_dark": float(fd.mean()),
                "k08_psnr_vs_0.8target": float(kp.mean()), "k08_dark_vs_0.8target": float(kd.mean()),
                "expected_dark_if_equivariant": float(0.8 * fd.mean()),
                "ratio_of_output_means_median": float(np.median(kr))}
            summary["sots"][f"{model}/{group}"] = entry
            print(f"| {model} | {group} | {len(rs)} | " + " | ".join(cells) + " |")

    print("\n## A. Deltas vs full image (dB, scene-bootstrap 95% CI)\n")
    for key, e in summary["sots"].items():
        print(f"- **{key}**: " + "; ".join(
            f"{v} {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]"
            for v, d in e["delta_vs_full"].items()))
        print(f"  - share of the 128 loss recovered: " + ", ".join(
            f"{k} {100 * f:.0f}%" for k, f in e["recovered_fraction_of_c128_gap"].items())
              + f"; share of the 256 loss recovered by c256_T: {100 * e['recovered_fraction_of_c256_gap']:.0f}%")
        print(f"  - corr(crop-minus-full input brightness, crop-minus-full darkness) = "
              f"{e['corr_dInputMean_dDark_c128']:+.3f}")
        af = e["affine"]
        print(f"  - global affine fit vs input (median): pred a={af['a_pred']:.3f} b={af['b_pred']:+.3f}; "
              f"target a={af['a_tgt']:.3f} b={af['b_tgt']:+.3f}; a_pred>a_tgt on {100 * af['frac_a_pred_gt_a_tgt']:.0f}%")
        eq = e["equivariance_k08"]
        print(f"  - input x0.8: PSNR vs 0.8*target {eq['k08_psnr_vs_0.8target']:.3f} (normal {eq['full_frame_psnr']:.3f}); "
              f"dark {eq['k08_dark_vs_0.8target']:+.2f} vs {eq['expected_dark_if_equivariant']:+.2f} if equivariant; "
              f"output-mean ratio {eq['ratio_of_output_means_median']:.3f} (ideal 0.800)")

    print("\n## B. Identical homogeneous haze on clean targets: seen (in OTS training) vs unseen scenes\n")
    settings = [k for k in homog[0] if k.startswith("t")] if homog else []
    print("| model | group | n | " + " | ".join(f"{s} PSNR (dark)" for s in settings) + " |")
    print("|---|---|---:|" + "---:|" * len(settings))
    for model in model_names:
        for group in ("seen", "unseen"):
            rs = [r for r in homog if r["model"] == model and r["group"] == group]
            if not rs:
                continue
            cells, entry = [], {"n": len(rs)}
            for s in settings:
                ps = np.array([r[s]["psnr"] for r in rs])
                dk = np.array([r[s]["dark"] for r in rs])
                entry[s] = {"psnr": float(ps.mean()), "dark": float(dk.mean())}
                cells.append(f"{ps.mean():.2f} ({dk.mean():+.1f})")
            summary["homog"][f"{model}/{group}"] = entry
            print(f"| {model} | {group} | {len(rs)} | " + " | ".join(cells) + " |")

    (HERE / args.out_json).write_text(json.dumps(summary, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
