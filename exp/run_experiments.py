import argparse
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stump:
    feature: int
    polarity: int  # +1: predict +1 if x_i==1, -1: predict +1 if x_i==0


@dataclass(frozen=True)
class Conjunction:
    feature_a: int
    polarity_a: int
    feature_b: int
    polarity_b: int


def majority_vote(preds):
    return 1 if sum(preds) >= 1 else -1


def stump_predict(stump, x):
    val = x[stump.feature]
    if stump.polarity == 1:
        return 1 if val == 1 else -1
    return 1 if val == 0 else -1


def conjunction_predict(rule, x):
    a = x[rule.feature_a]
    b = x[rule.feature_b]
    a_ok = a == 1 if rule.polarity_a == 1 else a == 0
    b_ok = b == 1 if rule.polarity_b == 1 else b == 0
    return 1 if (a_ok and b_ok) else -1


def rule_predict(rule, x):
    if isinstance(rule, Stump):
        return stump_predict(rule, x)
    if isinstance(rule, Conjunction):
        return conjunction_predict(rule, x)
    raise TypeError(f"Unknown rule type: {type(rule)}")


def build_candidates(n_features, rule_types, rng, max_candidates):
    stumps = []
    conjunctions = []
    if "stumps" in rule_types or "stump" in rule_types:
        for i in range(n_features):
            stumps.append(Stump(i, 1))
            stumps.append(Stump(i, -1))
    if "conj2" in rule_types:
        for i in range(n_features):
            for j in range(i + 1, n_features):
                for pa in (1, -1):
                    for pb in (1, -1):
                        conjunctions.append(Conjunction(i, pa, j, pb))

    candidates = stumps + conjunctions
    if max_candidates and len(candidates) > max_candidates:
        if len(stumps) >= max_candidates:
            rng.shuffle(stumps)
            return stumps[:max_candidates]
        remaining = max_candidates - len(stumps)
        rng.shuffle(conjunctions)
        candidates = stumps + conjunctions[:remaining]
    return candidates


def generate_examples(rng, n_samples, n_features, ensemble, label_noise):
    xs = []
    ys = []
    for _ in range(n_samples):
        x = [rng.randrange(2) for _ in range(n_features)]
        y = majority_vote([rule_predict(s, x) for s in ensemble])
        if label_noise > 0.0 and rng.random() < label_noise:
            y = -y
        xs.append(x)
        ys.append(y)
    return xs, ys


def precompute_preds(candidates, xs):
    preds = []
    for stump in candidates:
        stump_preds = [rule_predict(stump, x) for x in xs]
        preds.append(stump_preds)
    return preds


def find_min_ensembles_with_indices(cand_preds, ys, max_k, indices):
    n_candidates = len(cand_preds)
    odd_ks = [k for k in range(1, max_k + 1) if k % 2 == 1]
    for k in odd_ks:
        solutions = []
        for combo in itertools.combinations(range(n_candidates), k):
            ok = True
            for i in indices:
                total = 0
                for idx in combo:
                    total += cand_preds[idx][i]
                pred = 1 if total >= 1 else -1
                if pred != ys[i]:
                    ok = False
                    break
            if ok:
                solutions.append(combo)
        if solutions:
            return k, solutions
    return None, []


def ensemble_preds_from_combo(cand_preds, combo, n_samples):
    preds = []
    for i in range(n_samples):
        total = 0
        for idx in combo:
            total += cand_preds[idx][i]
        preds.append(1 if total >= 1 else -1)
    return preds


def accuracy(preds, ys):
    correct = sum(1 for p, y in zip(preds, ys) if p == y)
    return correct / len(ys) if ys else 0.0


def jaccard(a, b):
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def bootstrap_stability(rng, cand_preds, ys, max_k, bootstraps):
    n_samples = len(ys)
    ensembles = []
    success = 0
    for _ in range(bootstraps):
        indices = [rng.randrange(n_samples) for _ in range(n_samples)]
        k, solutions = find_min_ensembles_with_indices(
            cand_preds, ys, max_k, indices
        )
        if solutions:
            success += 1
            ensembles.append(set(solutions[0]))
    if len(ensembles) < 2:
        return None, success / bootstraps if bootstraps else 0.0
    total = 0.0
    count = 0
    for i in range(len(ensembles)):
        for j in range(i + 1, len(ensembles)):
            total += jaccard(ensembles[i], ensembles[j])
            count += 1
    return total / count if count else None, success / bootstraps if bootstraps else 0.0


def perturb_features(rng, xs, flip_prob):
    perturbed = []
    for x in xs:
        x2 = x[:]
        for i, val in enumerate(x2):
            if rng.random() < flip_prob:
                x2[i] = 1 - val
        perturbed.append(x2)
    return perturbed


def parse_noise_levels(text):
    levels = []
    for part in text.split(","):
        part = part.strip()
        if part:
            levels.append(float(part))
    return levels


def parse_rule_types(text):
    parts = []
    for part in text.split(","):
        part = part.strip().lower()
        if part:
            parts.append(part)
    return parts


def run(args):
    rng = random.Random(args.seed)
    candidates = build_candidates(
        args.n_features, args.rule_types, rng, args.max_candidates
    )
    if not candidates:
        raise SystemExit("Candidate set is empty; check rule-types or max-candidates.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for dataset_id in range(args.datasets):
        true_ensemble = rng.sample(candidates, args.k_true)
        train_x, train_y = generate_examples(
            rng, args.n_samples, args.n_features, true_ensemble, args.label_noise
        )
        test_x, test_y = generate_examples(
            rng, args.n_test, args.n_features, true_ensemble, 0.0
        )

        cand_preds_train = precompute_preds(candidates, train_x)
        cand_preds_test = precompute_preds(candidates, test_x)
        indices = list(range(len(train_y)))
        k_min, min_solutions = find_min_ensembles_with_indices(
            cand_preds_train, train_y, args.max_k, indices
        )

        record = {
            "dataset_id": dataset_id,
            "n_features": args.n_features,
            "n_samples": args.n_samples,
            "n_test": args.n_test,
            "k_true": args.k_true,
            "k_min": k_min,
            "num_min_solutions": len(min_solutions),
            "rule_types": args.rule_types,
            "max_candidates": args.max_candidates,
            "candidate_count": len(candidates),
        }

        if not min_solutions:
            results.append(record)
            continue

        min_combo = min_solutions[0]
        min_train_preds = ensemble_preds_from_combo(
            cand_preds_train, min_combo, len(train_y)
        )
        min_test_preds = ensemble_preds_from_combo(
            cand_preds_test, min_combo, len(test_y)
        )
        true_combo = tuple(candidates.index(s) for s in true_ensemble)
        true_test_preds = ensemble_preds_from_combo(
            cand_preds_test, true_combo, len(test_y)
        )

        stability, success_rate = bootstrap_stability(
            rng, cand_preds_train, train_y, args.max_k, args.bootstraps
        )

        record.update(
            {
                "train_acc_min": accuracy(min_train_preds, train_y),
                "test_acc_min": accuracy(min_test_preds, test_y),
                "test_acc_true": accuracy(true_test_preds, test_y),
                "stability_jaccard": stability,
                "stability_success_rate": success_rate,
            }
        )

        for level in args.noise_levels:
            perturbed = perturb_features(rng, test_x, level)
            cand_preds_pert = precompute_preds(candidates, perturbed)
            min_pert_preds = ensemble_preds_from_combo(
                cand_preds_pert, min_combo, len(test_y)
            )
            true_pert_preds = ensemble_preds_from_combo(
                cand_preds_pert, true_combo, len(test_y)
            )
            record[f"robust_acc_min_{level}"] = accuracy(min_pert_preds, test_y)
            record[f"robust_acc_true_{level}"] = accuracy(true_pert_preds, test_y)
            record[f"consistency_min_{level}"] = accuracy(
                min_pert_preds, min_test_preds
            )
            record[f"consistency_true_{level}"] = accuracy(
                true_pert_preds, true_test_preds
            )

        results.append(record)
        print(
            f"dataset {dataset_id + 1}/{args.datasets}: "
            f"k_min={k_min} solutions={len(min_solutions)}"
        )

    with out_path.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    summary = {
        "datasets": args.datasets,
        "found_rate": sum(1 for r in results if r["k_min"] is not None)
        / args.datasets
        if args.datasets
        else 0.0,
        "avg_k_min": (
            sum(r["k_min"] for r in results if r["k_min"] is not None)
            / max(1, sum(1 for r in results if r["k_min"] is not None))
        ),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Toy experiments for minimal majority-vote ensembles."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--datasets", type=int, default=20)
    parser.add_argument("--n-features", type=int, default=6)
    parser.add_argument("--n-samples", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--k-true", type=int, default=3)
    parser.add_argument("--max-k", type=int, default=7)
    parser.add_argument("--bootstraps", type=int, default=20)
    parser.add_argument("--label-noise", type=float, default=0.0)
    parser.add_argument(
        "--noise-levels",
        type=parse_noise_levels,
        default=parse_noise_levels("0.0,0.1,0.2,0.3"),
    )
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
    parser.add_argument(
        "--out", type=str, default=str(Path("exp") / "results.jsonl")
    )
    parser.add_argument(
        "--summary", type=str, default=str(Path("exp") / "summary.json")
    )
    args = parser.parse_args()
    if args.k_true % 2 != 1:
        raise SystemExit("k-true must be odd to avoid ties.")
    if args.max_k % 2 != 1:
        raise SystemExit("max-k must be odd to avoid ties.")
    if args.k_true > args.max_k:
        raise SystemExit("k-true cannot exceed max-k.")
    run(args)


if __name__ == "__main__":
    main()
