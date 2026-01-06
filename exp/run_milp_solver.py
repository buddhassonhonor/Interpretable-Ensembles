"""
MILP-based minimal ensemble search for larger n/d settings.

This prototype uses PuLP's CBC solver to minimize the number of selected
stumps while meeting a training-accuracy threshold. It supports odd ensemble
sizes up to k_max and enforces the threshold via binary misclassification
indicators. Intended for quick scale-up beyond exhaustive enumeration.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pulp
from sklearn.datasets import load_breast_cancer


@dataclass
class MilpResult:
    n: int
    d: int
    k_max: int
    acc_threshold: float
    selected_size: int
    training_accuracy: float
    misclassified: int
    selected_indices: Tuple[int, ...]
    runtime_sec: float
    status: str


def binarize_by_median(X: np.ndarray) -> np.ndarray:
    """Binarize features by per-feature median (>= median -> 1, else 0)."""
    med = np.median(X, axis=0)
    return (X >= med).astype(int)


def make_stump_predictions(X_bin: np.ndarray) -> np.ndarray:
    """
    Build prediction matrix of shape (n_samples, 2*d) with values in {-1, +1}.
    For each feature j:
      - column 2*j encodes stump predicting +1 when x_j=1, else -1.
      - column 2*j+1 encodes stump predicting -1 when x_j=1, else +1.
    """
    n, d = X_bin.shape
    preds = np.empty((n, 2 * d), dtype=int)
    pos_mask = 2 * X_bin - 1  # +1 if feature=1, -1 otherwise
    preds[:, 0 :: 2] = pos_mask
    preds[:, 1 :: 2] = -pos_mask
    return preds


def solve_minimal_ensemble(
    preds: np.ndarray,
    labels: np.ndarray,
    acc_threshold: float,
    k_max: int,
) -> MilpResult:
    """
    Solve for a smallest odd-size subset of stumps that achieves the required
    training accuracy. Uses a big-M formulation with binary misclassification
    indicators. Ties on size are resolved by the primary objective only.
    """
    n, p = preds.shape
    allowed_sizes = [k for k in range(1, k_max + 1, 2)]
    model = pulp.LpProblem("minimal_ensemble", pulp.LpMinimize)

    z = [pulp.LpVariable(f"z_{j}", lowBound=0, upBound=1, cat="Binary") for j in range(p)]
    mis = [pulp.LpVariable(f"mis_{i}", lowBound=0, upBound=1, cat="Binary") for i in range(n)]
    s = {k: pulp.LpVariable(f"sel_{k}", lowBound=0, upBound=1, cat="Binary") for k in allowed_sizes}

    # Ensemble size is one of the allowed odd sizes.
    model += pulp.lpSum(s[k] for k in allowed_sizes) == 1, "one_size_choice"
    model += pulp.lpSum(z) == pulp.lpSum(k * s[k] for k in allowed_sizes), "size_match"

    # Misclassification budget to satisfy the accuracy threshold.
    max_mis = int(math.floor((1.0 - acc_threshold) * n))
    model += pulp.lpSum(mis) <= max_mis, "accuracy_budget"

    # Margin constraints: if mis_i == 0, require y_i * sum_j pred_ij * z_j >= 1.
    # Big-M = k_max is sufficient because |sum_j pred_ij * z_j| <= k_max.
    M = k_max
    for i in range(n):
        margin = pulp.lpSum(int(preds[i, j]) * z[j] for j in range(p))
        model += labels[i] * margin >= 1 - M * mis[i], f"margin_{i}"

    # Objective: minimize ensemble size.
    model += pulp.lpSum(z), "min_size"

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=60)
    start = time.perf_counter()
    status = model.solve(solver)
    runtime_sec = time.perf_counter() - start

    selected = [j for j in range(p) if pulp.value(z[j]) > 0.5]
    selected_size = len(selected)

    # Compute achieved training accuracy from the solution.
    if selected:
        preds_selected = preds[:, selected]
        signed_votes = preds_selected.sum(axis=1)
        preds_labels = np.sign(signed_votes)
        # In rare tie cases (should not happen with enforced odd sizes), label as -1.
        preds_labels[preds_labels == 0] = -1
        correct = int(np.sum(preds_labels == labels))
        training_accuracy = correct / n
    else:
        training_accuracy = 0.0
        correct = 0

    return MilpResult(
        n=n,
        d=p // 2,
        k_max=k_max,
        acc_threshold=acc_threshold,
        selected_size=selected_size,
        training_accuracy=training_accuracy,
        misclassified=n - correct,
        selected_indices=tuple(selected),
        runtime_sec=runtime_sec,
        status=pulp.LpStatus[status],
    )


def run_breast_cancer(acc_threshold: float = 0.8, k_max: int = 9) -> MilpResult:
    data = load_breast_cancer()
    X = data.data
    y_raw = data.target  # 0/1
    y = np.where(y_raw == 1, 1, -1)
    X_bin = binarize_by_median(X)
    preds = make_stump_predictions(X_bin)
    return solve_minimal_ensemble(preds, y, acc_threshold=acc_threshold, k_max=k_max)


def main() -> None:
    parser = argparse.ArgumentParser(description="MILP minimal ensemble solver (CBC).")
    parser.add_argument("--acc-threshold", type=float, default=0.8, help="minimum training accuracy (0-1)")
    parser.add_argument("--k-max", type=int, default=9, help="maximum ensemble size (odd sizes only)")
    args = parser.parse_args()

    result = run_breast_cancer(acc_threshold=args.acc_threshold, k_max=args.k_max)
    print(
        f"[breast_cancer] n={result.n}, d={result.d}, k_max={result.k_max}, "
        f"acc>= {result.acc_threshold:.2f}, size={result.selected_size}, "
        f"train_acc={result.training_accuracy:.3f}, mis={result.misclassified}, "
        f"runtime={result.runtime_sec:.2f}s, status={result.status}"
    )


if __name__ == "__main__":
    main()
