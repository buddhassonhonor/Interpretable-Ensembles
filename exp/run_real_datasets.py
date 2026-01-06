import argparse
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn import datasets
from sklearn.datasets import fetch_openml
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass(frozen=True)
class Stump:
    feature: int
    polarity: int  # +1: predict +1 if x_i==1, -1: predict +1 if x_i==0


def stump_predict(stump, x):
    val = x[stump.feature]
    if stump.polarity == 1:
        return 1 if val == 1 else -1
    return 1 if val == 0 else -1


def build_candidates(n_features):
    candidates = []
    for i in range(n_features):
        candidates.append(Stump(i, 1))
        candidates.append(Stump(i, -1))
    return candidates


def precompute_preds(candidates, xs):
    preds = []
    for stump in candidates:
        stump_preds = [stump_predict(stump, x) for x in xs]
        preds.append(stump_preds)
    return preds


def find_min_ensembles_with_min_acc(cand_preds, ys, max_k, indices, min_acc):
    n_candidates = len(cand_preds)
    odd_ks = [k for k in range(1, max_k + 1) if k % 2 == 1]
    y_list = [ys[i] for i in indices]
    for k in odd_ks:
        solutions = []
        for combo in combinations(range(n_candidates), k):
            correct = 0
            for pos, i in enumerate(indices):
                total = 0
                for idx in combo:
                    total += cand_preds[idx][i]
                pred = 1 if total >= 1 else -1
                if pred == y_list[pos]:
                    correct += 1
            if correct / len(indices) >= min_acc:
                solutions.append(combo)
        if solutions:
            return k, solutions
    return None, []


def ensemble_preds_from_combo(cand_preds, combo, indices):
    preds = []
    for i in indices:
        total = 0
        for idx in combo:
            total += cand_preds[idx][i]
        preds.append(1 if total >= 1 else -1)
    return preds


def accuracy(preds, ys):
    if not ys:
        return 0.0
    correct = sum(1 for p, y in zip(preds, ys) if p == y)
    return correct / len(ys)


def jaccard(a, b):
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def bootstrap_stability(rng, cand_preds, ys, max_k, bootstraps, min_acc):
    n_samples = len(ys)
    ensembles = []
    success = 0
    for _ in range(bootstraps):
        indices = rng.randint(0, n_samples, size=n_samples).tolist()
        _, solutions = find_min_ensembles_with_min_acc(
            cand_preds, ys, max_k, indices, min_acc
        )
        if solutions:
            success += 1
            ensembles.append(tuple(sorted(solutions[0])))
    if len(ensembles) < 2:
        return None, success / bootstraps if bootstraps else 0.0, ensembles
    total = 0.0
    count = 0
    for i in range(len(ensembles)):
        for j in range(i + 1, len(ensembles)):
            total += jaccard(set(ensembles[i]), set(ensembles[j]))
            count += 1
    return (
        total / count if count else None,
        success / bootstraps if bootstraps else 0.0,
        ensembles,
    )


def perturb_features(rng, xs, flip_prob):
    perturbed = []
    for x in xs:
        x2 = x[:]
        for i, val in enumerate(x2):
            if rng.random() < flip_prob:
                x2[i] = 1 - val
        perturbed.append(x2)
    return perturbed


def binarize_with_medians(x, medians):
    return (x >= medians).astype(int)


def binarize_labels(y, positive_label=None):
    y = np.asarray(y)
    unique = np.unique(y)
    if positive_label is None:
        if len(unique) != 2:
            raise ValueError("Expected binary labels for automatic binarization.")
        positive_label = unique[-1]
    return (y == positive_label).astype(int)


def class0_vs_rest(y):
    y = np.asarray(y)
    return (y == 0).astype(int)


def load_real_datasets():
    bc = datasets.load_breast_cancer()
    wine = datasets.load_wine()
    iris = datasets.load_iris()
    banknote = fetch_openml(
        name="banknote-authentication", version=1, as_frame=False
    )
    ionosphere = fetch_openml(name="ionosphere", version=1, as_frame=False)
    sonar = fetch_openml(name="sonar", version=1, as_frame=False)

    data = [
        ("Breast Cancer", bc.data, binarize_labels(bc.target)),
        ("Wine (class 0 vs rest)", wine.data, class0_vs_rest(wine.target)),
        ("Iris (class 0 vs rest)", iris.data, class0_vs_rest(iris.target)),
        ("Banknote", banknote.data, binarize_labels(banknote.target)),
        ("Ionosphere", ionosphere.data, binarize_labels(ionosphere.target)),
        ("Sonar", sonar.data, binarize_labels(sonar.target)),
    ]
    return data


def to_pm_one(y):
    return np.where(y == 1, 1, -1).astype(int)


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


def run(args):
    results = []
    summaries = []
    splitter = StratifiedShuffleSplit(
        n_splits=args.splits, test_size=args.test_size, random_state=args.seed
    )

    for name, X, y_raw in load_real_datasets():
        y = to_pm_one(y_raw)
        split_records = []
        for split_id, (train_idx, test_idx) in enumerate(splitter.split(X, y_raw)):
            rng = np.random.RandomState(args.seed + split_id)
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            medians = np.median(X_train, axis=0)
            Xb_train = binarize_with_medians(X_train, medians)
            Xb_test = binarize_with_medians(X_test, medians)

            if Xb_train.shape[1] > args.max_features:
                mi = mutual_info_classif(
                    Xb_train,
                    (y_train == 1).astype(int),
                    discrete_features=True,
                    random_state=args.seed + split_id,
                )
                top_idx = np.argsort(mi)[::-1][: args.max_features]
                Xb_train = Xb_train[:, top_idx]
                Xb_test = Xb_test[:, top_idx]
            else:
                top_idx = np.arange(Xb_train.shape[1])

            candidates = build_candidates(Xb_train.shape[1])
            cand_preds_train = precompute_preds(candidates, Xb_train.tolist())
            cand_preds_test = precompute_preds(candidates, Xb_test.tolist())

            train_indices = list(range(len(y_train)))
            k_min, min_solutions = find_min_ensembles_with_min_acc(
                cand_preds_train,
                y_train.tolist(),
                args.max_k,
                train_indices,
                args.min_acc,
            )

            record = {
                "dataset": name,
                "split_id": split_id,
                "n_samples": int(X.shape[0]),
                "n_features_raw": int(X.shape[1]),
                "n_features_used": int(Xb_train.shape[1]),
                "k_min": k_min,
                "num_min_solutions": len(min_solutions),
                "min_acc_threshold": args.min_acc,
                "max_k": args.max_k,
                "max_features": args.max_features,
                "flip_prob": args.flip_prob,
            }

            if not min_solutions:
                split_records.append(record)
                results.append(record)
                continue

            min_combo = min_solutions[0]
            test_indices = list(range(len(y_test)))
            min_test_preds = ensemble_preds_from_combo(
                cand_preds_test, min_combo, test_indices
            )

            stability, success_rate, boot_ensembles = bootstrap_stability(
                np.random.RandomState(args.seed + 100 + split_id),
                cand_preds_train,
                y_train.tolist(),
                args.max_k,
                args.bootstraps,
                args.min_acc,
            )

            # Lexicographic selection: among minimal ensembles, pick the one that
            # appears most frequently across bootstrap resamples (ties broken by
            # lexicographic order). This enforces size minimization first and
            # stability (resample frequency) second.
            lexi_combo = min_combo
            lexi_support = 0.0
            if boot_ensembles:
                from collections import Counter

                counts = Counter(boot_ensembles)
                best_combo, best_count = None, -1
                for combo in min_solutions:
                    key = tuple(sorted(combo))
                    if counts[key] > best_count or (
                        counts[key] == best_count and (best_combo is None or key < best_combo)
                    ):
                        best_combo = key
                        best_count = counts[key]
                if best_combo is not None:
                    lexi_combo = best_combo
                    lexi_support = best_count / len(boot_ensembles)

            perturbed_train = perturb_features(
                np.random.RandomState(args.seed + 300 + split_id),
                Xb_train.tolist(),
                args.flip_prob,
            )
            cand_preds_train_pert = precompute_preds(
                candidates, perturbed_train
            )

            perturbed = perturb_features(
                np.random.RandomState(args.seed + 200 + split_id),
                Xb_test.tolist(),
                args.flip_prob,
            )
            cand_preds_pert = precompute_preds(candidates, perturbed)
            min_pert_preds = ensemble_preds_from_combo(
                cand_preds_pert, min_combo, test_indices
            )

            # Stability-aware selection: choose the minimal ensemble with highest
            # mean Jaccard similarity to other minimal solutions (medoid).
            if len(min_solutions) > 1:
                def avg_jaccard(combo):
                    s = set(combo)
                    total = 0.0
                    count = 0
                    for other in min_solutions:
                        if other is combo:
                            continue
                        total += jaccard(s, set(other))
                        count += 1
                    return total / count if count else 1.0

                stable_combo = max(min_solutions, key=avg_jaccard)
            else:
                stable_combo = min_combo

            stable_test_preds = ensemble_preds_from_combo(
                cand_preds_test, stable_combo, test_indices
            )
            stable_pert_preds = ensemble_preds_from_combo(
                cand_preds_pert, stable_combo, test_indices
            )
            lexi_test_preds = ensemble_preds_from_combo(
                cand_preds_test, lexi_combo, test_indices
            )
            lexi_pert_preds = ensemble_preds_from_combo(
                cand_preds_pert, lexi_combo, test_indices
            )

            best_combo = min_combo
            best_score = None
            for combo in min_solutions:
                combo_preds = ensemble_preds_from_combo(
                    cand_preds_train_pert, combo, train_indices
                )
                score = accuracy(combo_preds, y_train.tolist())
                if best_score is None or score > best_score:
                    best_score = score
                    best_combo = combo

            best_test_preds = ensemble_preds_from_combo(
                cand_preds_test, best_combo, test_indices
            )
            best_pert_preds = ensemble_preds_from_combo(
                cand_preds_pert, best_combo, test_indices
            )

            record.update(
                {
                    "stability_jaccard": stability,
                    "stability_success_rate": success_rate,
                    "lexi_support": lexi_support,
                    "test_acc_min": accuracy(min_test_preds, y_test.tolist()),
                    "robust_acc_min": accuracy(min_pert_preds, y_test.tolist()),
                    "test_acc_stable": accuracy(
                        stable_test_preds, y_test.tolist()
                    ),
                    "robust_acc_stable": accuracy(
                        stable_pert_preds, y_test.tolist()
                    ),
                    "test_acc_lexi": accuracy(
                        lexi_test_preds, y_test.tolist()
                    ),
                    "robust_acc_lexi": accuracy(
                        lexi_pert_preds, y_test.tolist()
                    ),
                    "test_acc_best": accuracy(
                        best_test_preds, y_test.tolist()
                    ),
                    "robust_acc_best": accuracy(
                        best_pert_preds, y_test.tolist()
                    ),
                    "robust_train_acc_best": best_score,
                }
            )
            split_records.append(record)
            results.append(record)

        stability_vals = [
            r["stability_jaccard"]
            for r in split_records
            if r.get("stability_jaccard") is not None
        ]
        multi_vals = [
            1.0 if r.get("num_min_solutions", 0) > 1 else 0.0
            for r in split_records
        ]
        test_vals = [
            r["test_acc_min"]
            for r in split_records
            if r.get("test_acc_min") is not None
        ]
        robust_vals = [
            r["robust_acc_min"]
            for r in split_records
            if r.get("robust_acc_min") is not None
        ]
        test_best_vals = [
            r["test_acc_best"]
            for r in split_records
            if r.get("test_acc_best") is not None
        ]
        test_lexi_vals = [
            r["test_acc_lexi"]
            for r in split_records
            if r.get("test_acc_lexi") is not None
        ]
        test_stable_vals = [
            r["test_acc_stable"]
            for r in split_records
            if r.get("test_acc_stable") is not None
        ]
        robust_best_vals = [
            r["robust_acc_best"]
            for r in split_records
            if r.get("robust_acc_best") is not None
        ]
        robust_lexi_vals = [
            r["robust_acc_lexi"]
            for r in split_records
            if r.get("robust_acc_lexi") is not None
        ]
        lexi_support_vals = [
            r["lexi_support"]
            for r in split_records
            if r.get("lexi_support") is not None
        ]
        robust_stable_vals = [
            r["robust_acc_stable"]
            for r in split_records
            if r.get("robust_acc_stable") is not None
        ]

        summary = {
            "dataset": name,
            "n_samples": int(X.shape[0]),
            "n_features_used": int(split_records[0]["n_features_used"]),
            "splits": args.splits,
            "stability_mean": mean(stability_vals),
            "stability_ci_low": ci95(stability_vals)[0],
            "stability_ci_high": ci95(stability_vals)[1],
            "multiplicity_mean": mean(multi_vals),
            "multiplicity_ci_low": ci95(multi_vals)[0],
            "multiplicity_ci_high": ci95(multi_vals)[1],
            "test_acc_mean": mean(test_vals),
            "test_acc_ci_low": ci95(test_vals)[0],
            "test_acc_ci_high": ci95(test_vals)[1],
            "robust_acc_mean": mean(robust_vals),
            "robust_acc_ci_low": ci95(robust_vals)[0],
            "robust_acc_ci_high": ci95(robust_vals)[1],
            "test_acc_stable_mean": mean(test_stable_vals),
            "test_acc_stable_ci_low": ci95(test_stable_vals)[0],
            "test_acc_stable_ci_high": ci95(test_stable_vals)[1],
            "test_acc_lexi_mean": mean(test_lexi_vals),
            "test_acc_lexi_ci_low": ci95(test_lexi_vals)[0],
            "test_acc_lexi_ci_high": ci95(test_lexi_vals)[1],
            "test_acc_best_mean": mean(test_best_vals),
            "test_acc_best_ci_low": ci95(test_best_vals)[0],
            "test_acc_best_ci_high": ci95(test_best_vals)[1],
            "robust_acc_stable_mean": mean(robust_stable_vals),
            "robust_acc_stable_ci_low": ci95(robust_stable_vals)[0],
            "robust_acc_stable_ci_high": ci95(robust_stable_vals)[1],
            "robust_acc_lexi_mean": mean(robust_lexi_vals),
            "robust_acc_lexi_ci_low": ci95(robust_lexi_vals)[0],
            "robust_acc_lexi_ci_high": ci95(robust_lexi_vals)[1],
            "robust_acc_best_mean": mean(robust_best_vals),
            "robust_acc_best_ci_low": ci95(robust_best_vals)[0],
            "robust_acc_best_ci_high": ci95(robust_best_vals)[1],
            "lexi_support_mean": mean(lexi_support_vals),
            "lexi_support_ci_low": ci95(lexi_support_vals)[0],
            "lexi_support_ci_high": ci95(lexi_support_vals)[1],
        }
        summaries.append(summary)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "seed": args.seed,
                    "splits": args.splits,
                    "test_size": args.test_size,
                    "min_acc": args.min_acc,
                    "max_features": args.max_features,
                    "max_k": args.max_k,
                    "bootstraps": args.bootstraps,
                    "flip_prob": args.flip_prob,
                },
                "summaries": summaries,
            },
            f,
            ensure_ascii=True,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run real-data experiments for minimal ensembles."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--min-acc", type=float, default=0.8)
    parser.add_argument("--max-features", type=int, default=8)
    parser.add_argument("--max-k", type=int, default=9)
    parser.add_argument("--bootstraps", type=int, default=5)
    parser.add_argument("--flip-prob", type=float, default=0.2)
    parser.add_argument(
        "--out", type=str, default=str(Path("exp") / "real_results.jsonl")
    )
    parser.add_argument(
        "--summary", type=str, default=str(Path("exp") / "real_summary.json")
    )
    args = parser.parse_args()
    if args.max_k % 2 != 1:
        raise SystemExit("max-k must be odd to avoid ties.")
    run(args)


if __name__ == "__main__":
    main()
