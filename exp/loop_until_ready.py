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


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def clamp_list(values, min_val, max_val):
    return sorted({v for v in values if min_val <= v <= max_val})


def adjust_grid(stats, n_features, n_samples, thresholds, feature_step, sample_step, bounds):
    avg_stability = sum(r["avg_stability_mean"] for r in stats) / len(stats)
    avg_multi = sum(r["multi_solution_mean"] for r in stats) / len(stats)
    avg_test = sum(r["avg_test_acc_mean"] for r in stats) / len(stats)

    if avg_stability > thresholds["stability_high"] or avg_multi < thresholds["min_multi_frac"]:
        n_samples = [v - sample_step for v in n_samples]
        n_features = [v + feature_step for v in n_features]
    elif avg_stability < thresholds["stability_low"] or avg_test < thresholds["min_test_acc"]:
        n_samples = [v + sample_step for v in n_samples]
        n_features = [v - feature_step for v in n_features]

    n_samples = clamp_list(n_samples, bounds["min_samples"], bounds["max_samples"])
    n_features = clamp_list(n_features, bounds["min_features"], bounds["max_features"])
    return n_features, n_samples


def main():
    parser = argparse.ArgumentParser(
        description="Loop sweep experiments until thresholds are met."
    )
    parser.add_argument("--seeds", type=parse_int_list, default=parse_int_list("11,13,17"))
    parser.add_argument("--n-features", type=parse_int_list, default=parse_int_list("8,10"))
    parser.add_argument("--n-samples", type=parse_int_list, default=parse_int_list("10,12"))
    parser.add_argument("--k-true", type=parse_int_list, default=parse_int_list("3,5"))
    parser.add_argument("--max-k", type=int, default=7)
    parser.add_argument("--datasets", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--bootstraps", type=int, default=20)
    parser.add_argument("--robust-level", type=float, default=0.2)
    parser.add_argument("--min-multi-frac", type=float, default=0.2)
    parser.add_argument("--stability-low", type=float, default=0.3)
    parser.add_argument("--stability-high", type=float, default=0.9)
    parser.add_argument("--min-test-acc", type=float, default=0.7)
    parser.add_argument("--ready-rate", type=float, default=0.5)
    parser.add_argument("--max-iters", type=int, default=3)
    parser.add_argument("--feature-step", type=int, default=2)
    parser.add_argument("--sample-step", type=int, default=2)
    parser.add_argument("--min-features", type=int, default=6)
    parser.add_argument("--max-features", type=int, default=14)
    parser.add_argument("--min-samples", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--out-root", type=str, default=str(Path("exp") / "loop_runs"))
    args = parser.parse_args()

    thresholds = {
        "min_multi_frac": args.min_multi_frac,
        "stability_low": args.stability_low,
        "stability_high": args.stability_high,
        "min_test_acc": args.min_test_acc,
    }
    bounds = {
        "min_features": args.min_features,
        "max_features": args.max_features,
        "min_samples": args.min_samples,
        "max_samples": args.max_samples,
    }

    n_features = args.n_features[:]
    n_samples = args.n_samples[:]

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for iteration in range(args.max_iters):
        iter_dir = out_root / f"iter_{iteration}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        summary_path = iter_dir / "sweep_summary.jsonl"

        cmd = [
            sys.executable,
            "exp/sweep_experiments.py",
            "--seeds",
            ",".join(str(v) for v in args.seeds),
            "--n-features",
            ",".join(str(v) for v in n_features),
            "--n-samples",
            ",".join(str(v) for v in n_samples),
            "--k-true",
            ",".join(str(v) for v in args.k_true),
            "--max-k",
            str(args.max_k),
            "--datasets",
            str(args.datasets),
            "--n-test",
            str(args.n_test),
            "--bootstraps",
            str(args.bootstraps),
            "--robust-level",
            str(args.robust_level),
            "--min-multi-frac",
            str(args.min_multi_frac),
            "--stability-low",
            str(args.stability_low),
            "--stability-high",
            str(args.stability_high),
            "--min-test-acc",
            str(args.min_test_acc),
            "--out-dir",
            str(iter_dir / "runs"),
            "--summary-out",
            str(summary_path),
        ]
        subprocess.run(cmd, check=True)

        agg_json = iter_dir / "sweep_agg.jsonl"
        agg_csv = iter_dir / "sweep_agg.csv"
        subprocess.run(
            [
                sys.executable,
                "exp/aggregate_sweep.py",
                "--input",
                str(summary_path),
                "--output-json",
                str(agg_json),
                "--output-csv",
                str(agg_csv),
            ],
            check=True,
        )

        stats = load_jsonl(agg_json)
        ready_configs = [
            r
            for r in stats
            if r["ready_rate"] is not None and r["ready_rate"] >= args.ready_rate
        ]
        if ready_configs:
            out_path = iter_dir / "selected_configs.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(ready_configs, f, ensure_ascii=True, indent=2)
            print(f"iteration {iteration}: ready configs found, stopping.")
            return

        if not stats:
            print(f"iteration {iteration}: no stats, stopping.")
            return

        n_features, n_samples = adjust_grid(
            stats,
            n_features,
            n_samples,
            thresholds,
            args.feature_step,
            args.sample_step,
            bounds,
        )
        print(
            f"iteration {iteration}: adjust to features={n_features} samples={n_samples}"
        )


if __name__ == "__main__":
    main()
