import argparse
import csv
import json
import math
from collections import defaultdict


def mean(values):
    return sum(values) / len(values) if values else None


def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def ci95(values):
    if not values:
        return None, None
    m = mean(values)
    s = std(values)
    if len(values) == 1:
        return m, m
    half = 1.96 * s / math.sqrt(len(values))
    return m - half, m + half


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate sweep summaries and compute mean/std/CI."
    )
    parser.add_argument(
        "--input", type=str, default=str("exp/sweep_summary.jsonl")
    )
    parser.add_argument(
        "--output-json", type=str, default=str("exp/sweep_agg.jsonl")
    )
    parser.add_argument(
        "--output-csv", type=str, default=str("exp/sweep_agg.csv")
    )
    args = parser.parse_args()

    records = load_records(args.input)
    grouped = defaultdict(list)
    for rec in records:
        cfg = rec["config"]
        rule_types = cfg.get("rule_types", ["stumps"])
        rule_types_key = ",".join(sorted(rule_types))
        max_candidates = cfg.get("max_candidates", 0)
        key = (
            cfg["n_features"],
            cfg["n_samples"],
            cfg["k_true"],
            rule_types_key,
            max_candidates,
        )
        grouped[key].append(rec)

    fieldnames = [
        "n_features",
        "n_samples",
        "k_true",
        "n_runs",
        "rule_types",
        "max_candidates",
        "ready_rate",
        "avg_stability_mean",
        "avg_stability_std",
        "avg_stability_ci_low",
        "avg_stability_ci_high",
        "multi_solution_mean",
        "multi_solution_std",
        "multi_solution_ci_low",
        "multi_solution_ci_high",
        "avg_test_acc_mean",
        "avg_test_acc_std",
        "avg_test_acc_ci_low",
        "avg_test_acc_ci_high",
        "avg_robust_acc_mean",
        "avg_robust_acc_std",
        "avg_robust_acc_ci_low",
        "avg_robust_acc_ci_high",
        "avg_k_min_mean",
        "avg_k_min_std",
        "avg_k_min_ci_low",
        "avg_k_min_ci_high",
    ]

    rows = []
    for key in sorted(grouped.keys()):
        group = grouped[key]
        stabilities = [
            r["summary"]["avg_stability"]
            for r in group
            if r["summary"]["avg_stability"] is not None
        ]
        multi = [r["summary"]["multi_solution_fraction"] for r in group]
        test_acc = [
            r["summary"]["avg_test_acc_min"]
            for r in group
            if r["summary"]["avg_test_acc_min"] is not None
        ]
        robust_acc = [
            r["summary"]["avg_robust_acc_min"]
            for r in group
            if r["summary"]["avg_robust_acc_min"] is not None
        ]
        avg_k_min = [
            r["summary"]["avg_k_min"]
            for r in group
            if r["summary"]["avg_k_min"] is not None
        ]
        ready_rate = sum(1 for r in group if r["ready"]) / len(group)

        stab_low, stab_high = ci95(stabilities)
        multi_low, multi_high = ci95(multi)
        test_low, test_high = ci95(test_acc)
        robust_low, robust_high = ci95(robust_acc)
        k_low, k_high = ci95(avg_k_min)

        row = {
            "n_features": key[0],
            "n_samples": key[1],
            "k_true": key[2],
            "rule_types": key[3],
            "max_candidates": key[4],
            "n_runs": len(group),
            "ready_rate": ready_rate,
            "avg_stability_mean": mean(stabilities),
            "avg_stability_std": std(stabilities),
            "avg_stability_ci_low": stab_low,
            "avg_stability_ci_high": stab_high,
            "multi_solution_mean": mean(multi),
            "multi_solution_std": std(multi),
            "multi_solution_ci_low": multi_low,
            "multi_solution_ci_high": multi_high,
            "avg_test_acc_mean": mean(test_acc),
            "avg_test_acc_std": std(test_acc),
            "avg_test_acc_ci_low": test_low,
            "avg_test_acc_ci_high": test_high,
            "avg_robust_acc_mean": mean(robust_acc),
            "avg_robust_acc_std": std(robust_acc),
            "avg_robust_acc_ci_low": robust_low,
            "avg_robust_acc_ci_high": robust_high,
            "avg_k_min_mean": mean(avg_k_min),
            "avg_k_min_std": std(avg_k_min),
            "avg_k_min_ci_low": k_low,
            "avg_k_min_ci_high": k_high,
        }
        rows.append(row)

    with open(args.output_json, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
