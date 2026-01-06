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


def load_results(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def summarize_run(results, consistency_level):
    k_min = [r["k_min"] for r in results if r.get("k_min") is not None]
    test_acc_true = [r.get("test_acc_true") for r in results if r.get("test_acc_true") is not None]
    consistency_key = f"consistency_min_{consistency_level}"
    consistency = [r.get(consistency_key) for r in results if r.get(consistency_key) is not None]

    return {
        "avg_k_min": mean(k_min),
        "avg_test_acc_true": mean(test_acc_true),
        "avg_consistency_min": mean(consistency),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate additional metrics from sweep run outputs."
    )
    parser.add_argument(
        "--input", type=str, default=str("exp/sweep_summary_v2.jsonl")
    )
    parser.add_argument(
        "--output-json", type=str, default=str("exp/sweep_agg_v2_extra.jsonl")
    )
    parser.add_argument(
        "--output-csv", type=str, default=str("exp/sweep_agg_v2_extra.csv")
    )
    parser.add_argument("--consistency-level", type=float, default=0.2)
    args = parser.parse_args()

    records = load_records(args.input)
    grouped = defaultdict(list)
    for rec in records:
        cfg = rec["config"]
        key = (cfg["n_features"], cfg["n_samples"], cfg["k_true"])
        results = load_results(rec["results_path"])
        run_summary = summarize_run(results, args.consistency_level)
        grouped[key].append(run_summary)

    fieldnames = [
        "n_features",
        "n_samples",
        "k_true",
        "n_runs",
        "avg_k_min_mean",
        "avg_k_min_std",
        "avg_k_min_ci_low",
        "avg_k_min_ci_high",
        "avg_test_acc_true_mean",
        "avg_test_acc_true_std",
        "avg_test_acc_true_ci_low",
        "avg_test_acc_true_ci_high",
        "avg_consistency_min_mean",
        "avg_consistency_min_std",
        "avg_consistency_min_ci_low",
        "avg_consistency_min_ci_high",
    ]

    rows = []
    for key in sorted(grouped.keys()):
        runs = grouped[key]
        k_vals = [r["avg_k_min"] for r in runs if r["avg_k_min"] is not None]
        test_true_vals = [
            r["avg_test_acc_true"] for r in runs if r["avg_test_acc_true"] is not None
        ]
        consistency_vals = [
            r["avg_consistency_min"] for r in runs if r["avg_consistency_min"] is not None
        ]

        k_low, k_high = ci95(k_vals)
        tt_low, tt_high = ci95(test_true_vals)
        c_low, c_high = ci95(consistency_vals)

        row = {
            "n_features": key[0],
            "n_samples": key[1],
            "k_true": key[2],
            "n_runs": len(runs),
            "avg_k_min_mean": mean(k_vals),
            "avg_k_min_std": std(k_vals),
            "avg_k_min_ci_low": k_low,
            "avg_k_min_ci_high": k_high,
            "avg_test_acc_true_mean": mean(test_true_vals),
            "avg_test_acc_true_std": std(test_true_vals),
            "avg_test_acc_true_ci_low": tt_low,
            "avg_test_acc_true_ci_high": tt_high,
            "avg_consistency_min_mean": mean(consistency_vals),
            "avg_consistency_min_std": std(consistency_vals),
            "avg_consistency_min_ci_low": c_low,
            "avg_consistency_min_ci_high": c_high,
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
