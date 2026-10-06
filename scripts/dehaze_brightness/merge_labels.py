#!/usr/bin/env python3
"""Merge independent clean-image haze labels using an opaque-code key."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

LABELS = ("clear", "hazy", "unsure")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KEY = ROOT / "reports/dehaze_brightness/labelling/key.csv"
DEFAULT_OUT = ROOT / "reports/dehaze_brightness/labelling/lists"


def read_key(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"code", "source", "id", "haze_score", "ots_decile"} <= set(reader.fieldnames or []):
            raise ValueError("key.csv is missing required columns")
        rows = list(reader)
    key = {}
    for row in rows:
        code = row["code"]
        if code in key or not code:
            raise ValueError(f"duplicate or blank key code: {code!r}")
        if row["source"] not in ("sots", "ots"):
            raise ValueError(f"invalid source for {code}")
        row["haze_score"] = float(row["haze_score"])
        if row["source"] == "ots":
            row["ots_decile"] = int(row["ots_decile"])
            if row["ots_decile"] not in range(10):
                raise ValueError(f"invalid OTS decile for {code}")
        key[code] = row
    return key


def read_labels(path, key):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"code", "label", "rater", "note", "timestamp"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns")
        rows = list(reader)
    labels = {}
    names = set()
    for row in rows:
        code, label = row["code"], row["label"].strip().lower()
        names.add(row["rater"].strip())
        if code not in key or code in labels:
            raise ValueError(f"{path}: unknown or repeated code {code!r}")
        if label not in (*LABELS, ""):
            raise ValueError(f"{path}: invalid label {label!r} for {code}")
        labels[code] = label
    if set(labels) != set(key):
        raise ValueError(f"{path}: code set differs from key ({len(set(key) - set(labels))} missing)")
    if len(names) != 1 or not next(iter(names)):
        raise ValueError(f"{path}: expected one nonblank rater name")
    return next(iter(names)), labels


def metric(value):
    return "n/a" if value is None else f"{value:.3f}"


def kappa_and_matrix(a, b, codes, classes):
    pairs = [(a[c], b[c]) for c in codes if a[c] in classes and b[c] in classes]
    if not pairs:
        return None, 0, np.zeros((len(classes), len(classes)), dtype=int)
    x, y = zip(*pairs)
    kappa = float(cohen_kappa_score(x, y, labels=list(classes)))
    if np.isnan(kappa):
        kappa = None
    return kappa, len(pairs), confusion_matrix(x, y, labels=list(classes))


def auc_for(rows, consensus):
    chosen = [(r["haze_score"], consensus[c]) for c, r in rows if consensus[c] in ("clear", "hazy")]
    if len({label for _, label in chosen}) < 2:
        return None, len(chosen)
    return float(roc_auc_score([label == "hazy" for _, label in chosen], [score for score, _ in chosen])), len(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, nargs="+", help="two or more labels_*.csv files")
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if len(args.labels) < 2:
        parser.error("provide at least two label CSV files")
    key = read_key(args.key)
    raters = {}
    for path in args.labels:
        name, labels = read_labels(path, key)
        if name in raters:
            raise ValueError(f"rater {name!r} appears in more than one file")
        raters[name] = labels
    names = list(raters)
    consensus = {}
    for code in key:
        values = [raters[name][code] for name in names]
        consensus[code] = values[0] if values[0] in ("clear", "hazy") and all(v == values[0] for v in values) else "disputed"

    args.out.mkdir(parents=True, exist_ok=True)
    for category, target in (("clear", "sots_cleangt_list.txt"), ("hazy", "sots_hazygt_list.txt"), ("disputed", "sots_disputed_list.txt")):
        scenes = sorted(row["id"] for code, row in key.items() if row["source"] == "sots" and consensus[code] == category)
        (args.out / target).write_text("".join(scene + "\n" for scene in scenes), encoding="utf-8")

    ots = [(code, row) for code, row in key.items() if row["source"] == "ots"]
    edges_path = args.key.with_name("ots_decile_edges.json")
    if edges_path.is_file():
        edges = {int(k): float(v) for k, v in json.loads(edges_path.read_text())["lower_edges"].items()}
        edge_basis = "full 2,061-image OTS score distribution"
    else:
        edges = {d: min(row["haze_score"] for _, row in ots if row["ots_decile"] == d) for d in range(10)}
        edge_basis = "sampled OTS images (full-population edge metadata unavailable)"
    deciles = []
    threshold = None
    for d in range(10):
        group = [(code, row) for code, row in ots if row["ots_decile"] == d]
        counts = Counter(consensus[code] for code, _ in group)
        resolved = counts["hazy"] + counts["clear"]
        rate = counts["hazy"] / resolved if resolved else None
        deciles.append({"decile": d, "lower_edge": edges[d], "total": len(group), "consensus_hazy": counts["hazy"], "consensus_clear": counts["clear"], "disputed": counts["disputed"], "hazy_rate_resolved": rate})
        if threshold is None and rate is not None and rate >= 0.5:
            threshold = edges[d]
    resolved_ots = [(row["haze_score"], consensus[code] == "hazy") for code, row in ots if consensus[code] in ("clear", "hazy")]
    logistic = None
    if len({label for _, label in resolved_ots}) == 2:
        x = np.array([score for score, _ in resolved_ots]).reshape(-1, 1)
        y = np.array([label for _, label in resolved_ots])
        model = LogisticRegression(solver="lbfgs", C=1e6, max_iter=10000).fit(x, y)
        slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
        logistic = {"formula": "P(hazy) = sigmoid(intercept + slope * haze_score)", "intercept": intercept, "slope": slope, "p50_score": -intercept / slope if slope else None, "n": len(resolved_ots)}
    summary = {"rate_denominator": "consensus clear plus consensus hazy; disputed excluded", "decile_edge_basis": edge_basis, "deciles": deciles, "suggested_threshold": threshold, "threshold_rule": "lower edge of first decile whose resolved consensus hazy rate is at least 0.5", "logistic_fit": logistic}
    (args.out / "ots_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = ["# Label merge report", "", f"Raters: {', '.join(names)}. Missing labels count as disputed. Consensus requires every rater to choose the same clear or hazy label.", ""]
    for source in ("sots", "ots"):
        codes = [code for code, row in key.items() if row["source"] == source]
        rows = [(code, key[code]) for code in codes]
        counts = Counter(consensus[c] for c in codes)
        auc, auc_n = auc_for(rows, consensus)
        lines += [f"## {source.upper()} ({len(codes)})", "", f"Consensus: clear {counts['clear']}, hazy {counts['hazy']}, disputed {counts['disputed']}. Haze-score AUC for consensus hazy: {metric(auc)} (n={auc_n}).", "", "| Rater | Clear | Hazy | Unsure | Unlabelled |", "|---|---:|---:|---:|---:|"]
        for name in names:
            n = Counter(raters[name][c] for c in codes)
            lines.append(f"| {name} | {n['clear']} | {n['hazy']} | {n['unsure']} | {n['']} |")
        lines.append("")
        for a, b in combinations(names, 2):
            ka, na, matrix = kappa_and_matrix(raters[a], raters[b], codes, LABELS)
            kb, nb, binary_matrix = kappa_and_matrix(raters[a], raters[b], codes, LABELS[:2])
            lines += [f"### {a} vs {b}", "", f"3-class Cohen's kappa: {metric(ka)} (n={na}); 2-class, unsure dropped: {metric(kb)} (n={nb}). Unlabelled responses are excluded from both.", "", f"3-class confusion matrix: rows {a}, columns {b}.", "", "| | Clear | Hazy | Unsure |", "|---|---:|---:|---:|"]
            for label, row in zip(LABELS, matrix):
                lines.append(f"| {label.title()} | " + " | ".join(map(str, row)) + " |")
            lines += ["", f"2-class confusion matrix: rows {a}, columns {b}; unsure and unlabelled dropped.", "", "| | Clear | Hazy |", "|---|---:|---:|"]
            for label, row in zip(LABELS[:2], binary_matrix):
                lines.append(f"| {label.title()} | " + " | ".join(map(str, row)) + " |")
            lines.append("")
    lines += ["## OTS score audit", "", f"Suggested threshold: {metric(threshold)}; decile edges use the {edge_basis}. Rates exclude disputed items.", "", "| Decile | Lower edge | Hazy | Clear | Disputed | Hazy rate |", "|---:|---:|---:|---:|---:|---:|"]
    for d in deciles:
        lines.append(f"| {d['decile']} | {d['lower_edge']:.6f} | {d['consensus_hazy']} | {d['consensus_clear']} | {d['disputed']} | {metric(d['hazy_rate_resolved'])} |")
    lines += ["", "Logistic fit: " + (f"P(hazy) = sigmoid({logistic['intercept']:.6f} + {logistic['slope']:.6f} × haze_score); 50% score {metric(logistic['p50_score'])}; n={logistic['n']}." if logistic else "unavailable because resolved OTS labels contain fewer than two classes."), ""]
    (args.out / "merge_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Merged {len(key)} items from {len(names)} raters into {args.out}")


if __name__ == "__main__":
    main()
