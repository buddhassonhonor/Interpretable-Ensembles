import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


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
    if len(values) == 1:
        return m, m
    s = std(values)
    half = 1.96 * s / math.sqrt(len(values))
    return m - half, m + half


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def parse_list(text):
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return values


def find_results_paths(summary_files, n_features, n_samples_set, k_true):
    repo_root = Path(__file__).resolve().parent.parent
    paths_by_n = {n: [] for n in n_samples_set}
    for summary_file in summary_files:
        summary_path = Path(summary_file)
        if not summary_path.is_absolute():
            summary_path = repo_root / summary_path
        if not summary_path.exists():
            continue
        for rec in load_jsonl(summary_path):
            cfg = rec.get("config", {})
            if (
                cfg.get("n_features") == n_features
                and cfg.get("k_true") == k_true
                and cfg.get("n_samples") in n_samples_set
            ):
                results_path = Path(rec["results_path"])
                if not results_path.is_absolute():
                    results_path = repo_root / results_path
                paths_by_n[cfg.get("n_samples")].append(results_path)
    return paths_by_n


def collect_noise_levels(record):
    levels = []
    for key in record.keys():
        if key.startswith("robust_acc_min_"):
            try:
                levels.append(float(key.split("_")[-1]))
            except ValueError:
                continue
    return sorted(set(levels))


def collect_stats(paths_by_n):
    stats = {}
    for n_samples, paths in paths_by_n.items():
        stats[n_samples] = {}
        levels = None
        for path in paths:
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if levels is None:
                        levels = collect_noise_levels(rec)
                        for level in levels:
                            stats[n_samples][level] = []
                    for level in levels:
                        value = rec.get(f"robust_acc_min_{level}")
                        if value is not None:
                            stats[n_samples][level].append(value)
        if levels is None:
            stats[n_samples] = {}
    return stats


def write_csv(stats, output_csv):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8") as f:
        f.write("n_samples,flip_prob,mean,ci_low,ci_high,n\n")
        for n_samples in sorted(stats.keys()):
            for level in sorted(stats[n_samples].keys()):
                values = stats[n_samples][level]
                m = mean(values)
                ci_low, ci_high = ci95(values)
                f.write(
                    f"{n_samples},{level},{m:.4f},{ci_low:.4f},{ci_high:.4f},{len(values)}\n"
                )


def plot_curve(stats, output_path):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for n_samples in sorted(stats.keys()):
        levels = sorted(stats[n_samples].keys())
        if not levels:
            continue
        means = []
        lows = []
        highs = []
        for level in levels:
            values = stats[n_samples][level]
            m = mean(values)
            ci_low, ci_high = ci95(values)
            means.append(m)
            lows.append(ci_low)
            highs.append(ci_high)
        ax.plot(levels, means, marker="o", label=f"n={n_samples}")
        ax.fill_between(levels, lows, highs, alpha=0.2)

    ax.set_xlabel("Feature flip probability (rho)")
    ax.set_ylabel("Robust accuracy")
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)


def main():
    parser = argparse.ArgumentParser(
        description="Plot robustness curves from sweep results."
    )
    parser.add_argument("--n-features", type=int, default=8)
    parser.add_argument("--k-true", type=int, default=3)
    parser.add_argument("--n-samples", type=str, default="10,12,20")
    parser.add_argument(
        "--summary-files",
        type=str,
        default="exp/sweep_summary_v2.jsonl,exp/sweep_summary.jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/robust_curve.pdf",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="exp/robust_curve_summary.csv",
    )
    args = parser.parse_args()

    n_samples_set = set(parse_list(args.n_samples))
    summary_files = [p.strip() for p in args.summary_files.split(",") if p.strip()]
    paths_by_n = find_results_paths(
        summary_files, args.n_features, n_samples_set, args.k_true
    )
    stats = collect_stats(paths_by_n)

    output_csv = Path(args.output_csv)
    if not output_csv.is_absolute():
        output_csv = Path(__file__).resolve().parent.parent / output_csv
    write_csv(stats, output_csv)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path(__file__).resolve().parent.parent / output_path
    plot_curve(stats, output_path)


if __name__ == "__main__":
    main()
