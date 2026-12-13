"""Run the traffic disruption experiments on the sampled CSV."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from analysis import feature_groups, rank_features, variants
from data import SEED, SPLITS, load_pool, prepare


def forest():
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced",
        random_state=SEED, n_jobs=-1,
    )


def evaluate(model, val, truth):
    """Rank crashes by P(3) + P(4). Count an alert if the top class is 3 or 4."""
    probs = model.predict_proba(val)
    high_score = probs[:, model.classes_ >= 3].sum(axis=1)
    prediction = model.classes_[probs.argmax(axis=1)]
    cm = confusion_matrix(truth, prediction, labels=[1, 2, 3, 4])
    hits = cm[2:, 2:].sum()
    metrics = dict(
        n_eval=len(truth),
        accuracy=cm.trace() / len(truth),
        macro_f1=f1_score(truth, prediction, average="macro"),
        auprc_high=average_precision_score(truth >= 3, high_score),
        base_rate_high=(truth >= 3).mean(),
        high_precision=hits / max(1, cm[:, 2:].sum()),
        high_recall=hits / cm[2:].sum(),
    )
    for level in (3, 4):
        row = cm[level - 1]
        total = row.sum() or np.nan
        metrics[f"recall_{level}"] = row[level - 1] / total
        metrics[f"flagged_rate_{level}"] = row[2:].sum() / total
    metrics["false_alerts"] = cm[:2, 2:].sum()
    return metrics, cm


def baselines(train, target, val, truth, groups):
    """Repeat the initial five-model comparison on three sets of inputs."""
    for name, cols in variants(train.columns, groups):
        if name not in ("both", "weather", "location"):
            continue
        models = {
            "majority": DummyClassifier(strategy="most_frequent"),
            "lr": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "knn": KNeighborsClassifier(n_neighbors=25, n_jobs=-1),
            "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=SEED),
            "rf": forest(),
        }
        for key, model in models.items():
            x, y = train[cols], target
            if key == "knn" and len(x) > 100_000:
                idx = np.random.default_rng(SEED).choice(len(x), 100_000, replace=False)
                x, y = x.iloc[idx], y.iloc[idx]
            print(f"Baseline: {name} / {key}", flush=True)
            model.fit(x, y)
            metrics, _ = evaluate(model, val[cols], truth)
            yield dict(model=key, feature_set=name, **metrics)


def gains(summary):
    pairs = {
        "weather_added_to_location": ("both", "location"),
        "road_context_added_to_geography": ("location", "geography"),
        "precip_amount_with_condition": ("both", "without_precip_amount"),
        "precip_amount_without_condition": ("without_condition", "without_condition_or_precip"),
    }
    columns = ["auprc_high", "macro_f1", "recall_3", "recall_4", "flagged_rate_3", "flagged_rate_4"]
    for split, frame in summary.groupby("split", sort=False):
        scores = frame.set_index("feature_set")[columns]
        for label, (full, reduced) in pairs.items():
            delta = scores.loc[full] - scores.loc[reduced]
            yield dict(split=split, comparison=label, **delta)


def run(args):
    pool = load_pool(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, matrices = [], []
    for split in args.splits:
        train, target, val, truth = prepare(pool, split)
        groups = feature_groups(train.columns)
        if args.baselines:
            scores = baselines(train, target, val, truth, groups)
            pd.DataFrame(scores).to_csv(args.out / "baselines.csv", index=False)
            return
        for name, cols in variants(train.columns, groups):
            print(f"{split} / {name}", flush=True)
            model = forest().fit(train[cols], target)
            metrics, matrix = evaluate(model, val[cols], truth)
            rows.append(dict(split=split, feature_set=name, **metrics))
            for level, counts in enumerate(matrix, 1):
                matrices.append([split, name, level, *counts])
            if split == "random" and name == "both" and args.repeats:
                ranking = rank_features(model, train, target, val, truth, groups, args.repeats)
                ranking.to_csv(args.out / "random_feature_ranking.csv", index=False)
            del model
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(gains(summary)).to_csv(args.out / "gains.csv", index=False)
    labels = ["split", "feature_set", "actual_vs_predicted", "1", "2", "3", "4"]
    pd.DataFrame(matrices, columns=labels).to_csv(args.out / "confusion.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/US_Accidents_March23_sampled_500k.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    mode.add_argument("--baselines", action="store_true", help="Run the random-split model comparison")
    parser.add_argument("--repeats", type=int, default=5, help="Permutation repeats (0 skips ranking)")
    args = parser.parse_args()
    if args.repeats < 0 or len(set(args.splits)) != len(args.splits):
        parser.error("Use nonnegative repeats and specify each split once.")
    run(args)
