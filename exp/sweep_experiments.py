import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_int_list(text):
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return values


def parse_float_list(text):
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    return values


def parse_rule_types(text):
    parts = []
    for part in text.split(","):
        part = part.strip().lower()
        if part:
            parts.append(part)
    return parts


def load_results(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def mean(values):
    return sum(values) / len(values) if values else None


def summarize(records, robust_level):
    found = [r for r in records if r.get("k_min") is not None]
    num_records = len(records)
    found_rate = len(found) / num_records if num_records else 0.0
    avg_k_min = mean([r["k_min"] for r in found]) if found else None
    avg_stability = mean(
        [r["stability_jaccard"] for r in records if r.get("stability_jaccard") is not None]
    )
    avg_test_acc = mean([r.get("test_acc_min", 0.0) for r in records]) if records else None
    multi_solution_fraction = (
        sum(1 for r in records if r.get("num_min_solutions", 0) > 1) / num_records
        if num_records
        else 0.0
    )

    robust_key = f"robust_acc_min_{robust_level}"
    robust_values = [r.get(robust_key) for r in records if robust_key in r]
    avg_robust_acc = mean([v for v in robust_values if v is not None])

    return {
        "num_records": num_records,
        "found_rate": found_rate,
        "avg_k_min": avg_k_min,
        "avg_stability": avg_stability,
        "avg_test_acc_min": avg_test_acc,
        "multi_solution_fraction": multi_solution_fraction,
        "avg_robust_acc_min": avg_robust_acc,
    }


def is_ready(summary, thresholds):
    if summary["num_records"] == 0:
        return False
    if summary["avg_stability"] is None:
        return False
    if summary["multi_solution_fraction"] < thresholds["min_multi_frac"]:
        return False
    if summary["avg_stability"] < thresholds["stability_low"]:
        return False
    if summary["avg_stability"] > thresholds["stability_high"]:
        return False
    if summary["avg_test_acc_min"] is None:
        return False
    if summary["avg_test_acc_min"] < thresholds["min_test_acc"]:
        return False
    return True


def run_one(config, run_dir, run_id, robust_level):
    out_path = run_dir / f"results_{run_id}.jsonl"
    summary_path = run_dir / f"summary_{run_id}.json"

    cmd = [
        sys.executable,
        "exp/run_experiments.py",
        "--seed",
        str(config["seed"]),
        "--datasets",
        str(config["datasets"]),
        "--n-features",
        str(config["n_features"]),
        "--n-samples",
        str(config["n_samples"]),
        "--n-test",
        str(config["n_test"]),
        "--k-true",
        str(config["k_true"]),
        "--max-k",
        str(config["max_k"]),
        "--bootstraps",
        str(config["bootstraps"]),
        "--rule-types",
        ",".join(config["rule_types"]),
        "--max-candidates",
        str(config["max_candidates"]),
        "--out",
        str(out_path),
        "--summary",
        str(summary_path),
    ]

    subprocess.run(cmd, check=True)
    records = load_results(out_path)
    summary = summarize(records, robust_level)
    return summary, out_path, summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Run a parameter sweep for minimal majority-vote ensembles."
    )
    parser.add_argument("--seeds", type=parse_int_list, default=parse_int_list("11,13"))
    parser.add_argument("--n-features", type=parse_int_list, default=parse_int_list("8,10"))
    parser.add_argument("--n-samples", type=parse_int_list, default=parse_int_list("10,20"))
    parser.add_argument("--k-true", type=parse_int_list, default=parse_int_list("3,5"))
    parser.add_argument("--max-k", type=int, default=7)
    parser.add_argument("--datasets", type=int, default=10)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--bootstraps", type=int, default=10)
    parser.add_argument("--robust-level", type=float, default=0.2)
    parser.add_argument(
        "--rule-types",
        type=parse_rule_types,
        default=parse_rule_types("stumps"),
        help="Comma-separated list: stumps, conj2.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Optional cap on candidate rules; 0 disables.",
    )
    parser.add_argument("--min-multi-frac", type=float, default=0.2)
    parser.add_argument("--stability-low", type=float, default=0.3)
    parser.add_argument("--stability-high", type=float, default=0.9)
    parser.add_argument("--min-test-acc", type=float, default=0.7)
    parser.add_argument("--out-dir", type=str, default=str(Path("exp") / "sweep_runs"))
    parser.add_argument(
        "--summary-out", type=str, default=str(Path("exp") / "sweep_summary.jsonl")
    )
    args = parser.parse_args()

    run_dir = Path(args.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    thresholds = {
        "min_multi_frac": args.min_multi_frac,
        "stability_low": args.stability_low,
        "stability_high": args.stability_high,
        "min_test_acc": args.min_test_acc,
    }

    run_id = 0
    summaries = []
    with summary_path.open("w", encoding="utf-8") as f:
        for seed in args.seeds:
            for n_features in args.n_features:
                for n_samples in args.n_samples:
                    for k_true in args.k_true:
                        if k_true > args.max_k or k_true % 2 != 1:
                            continue
                        config = {
                            "seed": seed,
                            "datasets": args.datasets,
                            "n_features": n_features,
                            "n_samples": n_samples,
                            "n_test": args.n_test,
                            "k_true": k_true,
                            "max_k": args.max_k,
                            "bootstraps": args.bootstraps,
                            "rule_types": args.rule_types,
                            "max_candidates": args.max_candidates,
                        }
                        summary, out_path, run_summary_path = run_one(
                            config, run_dir, run_id, args.robust_level
                        )
                        ready = is_ready(summary, thresholds)
                        record = {
                            "run_id": run_id,
                            "config": config,
                            "summary": summary,
                            "ready": ready,
                            "results_path": str(out_path),
                            "run_summary_path": str(run_summary_path),
                        }
                        f.write(json.dumps(record, ensure_ascii=True) + "\n")
                        summaries.append(record)
                        print(
                            f"run {run_id}: features={n_features} samples={n_samples} "
                            f"k_true={k_true} ready={ready}"
                        )
                        run_id += 1

    ready_runs = [r for r in summaries if r["ready"]]
    overview = {
        "total_runs": len(summaries),
        "ready_runs": len(ready_runs),
        "ready_run_ids": [r["run_id"] for r in ready_runs],
    }
    overview_path = summary_path.with_suffix(".overview.json")
    with overview_path.open("w", encoding="utf-8") as f:
        json.dump(overview, f, ensure_ascii=True, indent=2)


if __name__ == "__main__":
    main()
