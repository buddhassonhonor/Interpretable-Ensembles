"""
MILP-based synthetic scale-up experiments.

Generates binary datasets from planted stump ensembles and solves for the
smallest odd-size subset of stumps that meets an accuracy threshold on the
training data. Designed to explore larger sample sizes (e.g., n=100, 500)
using the CBC solver backend from run_milp_solver.py.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from run_milp_solver import make_stump_predictions, solve_minimal_ensemble


def parse_int_list(text: str) -> List[int]:
    return [int(p.strip()) for p in text.split(",") if p.strip()]


def parse_float_list(text: str) -> List[float]:
    return [float(p.strip()) for p in text.split(",") if p.strip()]


def majority_from_indices(pred_matrix: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    """Compute majority votes (+1/-1) from selected stump indices."""
    if not indices:
        return np.full(pred_matrix.shape[0], -1, dtype=int)
    votes = pred_matrix[:, indices].sum(axis=1)
    preds = np.sign(votes)
    preds[preds == 0] = -1
    return preds


def ci95_halfwidth(values: Iterable[float]) -> Tuple[float, float]:
    vals = list(values)
    if not vals:
        return 0.0, 0.0
    mean = float(np.mean(vals))
    if len(vals) == 1:
        return mean, 0.0
    std = float(np.std(vals, ddof=1))
    half = 1.96 * std / math.sqrt(len(vals))
    return mean, half


def run_one(
    seed: int,
    n_samples: int,
    n_test: int,
    n_features: int,
    k_true: int,
    k_max: int,
    acc_threshold: float,
    flip_probs: Sequence[float],
):
    rng = np.random.default_rng(seed)
    true_indices = tuple(int(i) for i in rng.choice(2 * n_features, size=k_true, replace=False))

    X_train = rng.integers(0, 2, size=(n_samples, n_features), endpoint=False)
    X_test = rng.integers(0, 2, size=(n_test, n_features), endpoint=False)

    preds_train = make_stump_predictions(X_train)
    preds_test = make_stump_predictions(X_test)

    y_train = majority_from_indices(preds_train, true_indices)
    y_test = majority_from_indices(preds_test, true_indices)

    result = solve_minimal_ensemble(preds_train, y_train, acc_threshold=acc_threshold, k_max=k_max)
    test_preds = majority_from_indices(preds_test, result.selected_indices)
    test_acc = float(np.mean(test_preds == y_test)) if len(test_preds) else 0.0

    planted_test_preds = majority_from_indices(preds_test, true_indices)
    planted_test_acc = float(np.mean(planted_test_preds == y_test))

    record = {
        "seed": seed,
        "n": n_samples,
        "n_test": n_test,
        "d": n_features,
        "k_true": k_true,
        "k_max": k_max,
        "acc_threshold": acc_threshold,
        "true_indices": true_indices,
        "selected_indices": result.selected_indices,
        "selected_size": result.selected_size,
        "train_accuracy": result.training_accuracy,
        "train_misclassified": result.misclassified,
        "test_accuracy": test_acc,
        "planted_test_accuracy": planted_test_acc,
        "runtime_sec": result.runtime_sec,
        "status": result.status,
    }
    for rho in flip_probs:
        Xp = X_test.copy()
        mask = rng.random(size=Xp.shape) < rho
        Xp[mask] = 1 - Xp[mask]
        preds_pert = make_stump_predictions(Xp)
        pert_preds = majority_from_indices(preds_pert, result.selected_indices)
        record[f"robust_acc_{rho}"] = float(np.mean(pert_preds == y_test))
    return record


def aggregate(records: List[dict]) -> List[dict]:
    summary = []
    keyed = {}
    for rec in records:
        key = (rec["n"], rec["k_true"])
        keyed.setdefault(key, []).append(rec)

    for (n, k_true), group in keyed.items():
        size_mean, size_ci = ci95_halfwidth(r["selected_size"] for r in group)
        train_mean, train_ci = ci95_halfwidth(r["train_accuracy"] for r in group)
        test_mean, test_ci = ci95_halfwidth(r["test_accuracy"] for r in group)
        runtime_mean, runtime_ci = ci95_halfwidth(r["runtime_sec"] for r in group)
        summary.append(
            {
                "n": n,
                "k_true": k_true,
                "runs": len(group),
                "avg_selected_size": size_mean,
                "ci_selected_size": size_ci,
                "avg_train_acc": train_mean,
                "ci_train_acc": train_ci,
                "avg_test_acc": test_mean,
                "ci_test_acc": test_ci,
                "avg_runtime_sec": runtime_mean,
                "ci_runtime_sec": runtime_ci,
            }
        )
    return sorted(summary, key=lambda r: (r["n"], r["k_true"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic MILP scale-up experiments.")
    parser.add_argument("--seeds", type=parse_int_list, default="11,13,17,19,23", help="comma-separated seeds")
    parser.add_argument("--n-samples", type=int, nargs="+", default=[100, 500], help="list of training sizes")
    parser.add_argument("--n-features", type=int, default=10, help="number of binary features")
    parser.add_argument("--k-true", type=int, nargs="+", default=[3, 5], help="odd planted ensemble sizes")
    parser.add_argument("--k-max", type=int, default=9, help="maximum odd size allowed by the solver")
    parser.add_argument("--n-test", type=int, default=2000, help="test set size per run")
    parser.add_argument("--acc-threshold", type=float, default=1.0, help="minimum training accuracy")
    parser.add_argument(
        "--flip-probs",
        type=parse_float_list,
        default=parse_float_list("0.0,0.1,0.2,0.3"),
        help="comma-separated feature flip probabilities",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path("exp") / "milp_synth_results.jsonl"),
        help="path to write per-run JSONL records",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=str(Path("exp") / "milp_synth_summary.json"),
        help="path to write aggregated summary",
    )
    args = parser.parse_args()

    if any(k % 2 == 0 for k in args.k_true):
        raise SystemExit("k-true values must be odd to avoid ties.")
    if args.k_max % 2 == 0:
        raise SystemExit("k-max must be odd to avoid ties.")
    if args.acc_threshold > 1.0 or args.acc_threshold <= 0.0:
        raise SystemExit("acc-threshold must lie in (0, 1].")

    seeds = args.seeds if isinstance(args.seeds, list) else parse_int_list(str(args.seeds))
    records: List[dict] = []

    for n in args.n_samples:
        for k_true in args.k_true:
            for seed in seeds:
                rec = run_one(
                    seed=seed,
                    n_samples=n,
                    n_test=args.n_test,
                    n_features=args.n_features,
                    k_true=k_true,
                    k_max=args.k_max,
                    acc_threshold=args.acc_threshold,
                    flip_probs=args.flip_probs,
                )
                records.append(rec)
                print(
                    f"n={n:>4}, k_true={k_true}, seed={seed} -> "
                    f"size={rec['selected_size']}, train_acc={rec['train_accuracy']:.3f}, "
                    f"test_acc={rec['test_accuracy']:.3f}, runtime={rec['runtime_sec']:.2f}s, status={rec['status']}"
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    summary = aggregate(records)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
