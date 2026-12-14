"""Export a presentation-ready comprehensive RQ1 results table."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from pipeline.evaluate import load_results

SHORT = {
    "DummyClassifier": "Dummy (majority)",
    "LogisticRegression": "Logistic regression",
    "KNeighborsClassifier": "kNN (k=25)",
    "MLPClassifier": "Neural net (MLP)",
    "RandomForestClassifier": "Random forest",
    "HighImpactThreshold": "RF + high-impact threshold",
}

EXTRAS = {
    "nobalance": "no class_weight",
    "undersample": "undersample majority",
    "thr0.20": "threshold 0.20",
    "thr0.30": "threshold 0.30",
    "thr0.40": "threshold 0.40",
    "thr0.50": "threshold 0.50",
    "leaf10": "min_samples_leaf=10",
    "C0.1": "C=0.1",
}


def variant(name: str) -> str:
    stem = name[:-6] if name.endswith("_train") else name
    for k, v in EXTRAS.items():
        if k in stem:
            return v
    if stem.startswith("majority"):
        return "most_frequent baseline"
    if stem.startswith("knn"):
        return "defaults; train cap 100k"
    if stem.startswith("mlp"):
        return "early_stopping (64,32)"
    if stem.startswith("rf"):
        return "class_weight=balanced; 200 trees; leaf=5"
    if stem.startswith("lr"):
        return "class_weight=balanced; C=1.0"
    return "defaults"


def block(row) -> str:
    n = row["name"]
    if n.endswith("_train"):
        return "2. Train diagnostics (both, random) — not val"
    if any(x in n for x in EXTRAS):
        return "4. Class imbalance and robustness (RF/LR, both, random, val)"
    if row["split"] == "temporal":
        return "3. Temporal transfer (both features, val 2021-22)"
    return "1. Model ladder (val) — location vs weather vs both"


def main():
    df = load_results()
    df = df.sort_values("timestamp").drop_duplicates("name", keep="last")

    out = pd.DataFrame({
        "block": df.apply(block, axis=1),
        "eval_set": df["name"].map(lambda n: "train" if n.endswith("_train") else "val"),
        "model": df["model"].map(lambda m: SHORT.get(m, m)),
        "feature_set": df["feature_set"],
        "split": df["split"],
        "variant": df["name"].map(variant),
        "experiment": df["name"],
        "n_eval": df["n_eval"].astype(int),
        "accuracy": df["accuracy"],
        "balanced_accuracy": df["balanced_accuracy"],
        "macro_f1": df["macro_f1"],
        "weighted_f1": df["weighted_f1"],
        "auprc_macro": df["auprc"],
        "auprc_high": df["auprc_high"],
        "base_rate_high": df["base_rate_high"],
        "auprc_high_lift": df["auprc_high_lift"],
        "auroc": df["auroc"],
        "brier_high": df["brier_high"],
        "precision_1": df["precision_1"], "recall_1": df["recall_1"], "f1_1": df["f1_1"],
        "precision_2": df["precision_2"], "recall_2": df["recall_2"], "f1_2": df["f1_2"],
        "precision_3": df["precision_3"], "recall_3": df["recall_3"], "f1_3": df["f1_3"],
        "precision_4": df["precision_4"], "recall_4": df["recall_4"], "f1_4": df["f1_4"],
        "notes": df["notes"],
    })
    skip = {"block", "eval_set", "model", "feature_set", "split", "variant", "experiment", "n_eval", "notes"}
    metric_cols = [c for c in out.columns if c not in skip]
    out[metric_cols] = out[metric_cols].apply(pd.to_numeric, errors="coerce").round(4)

    order = {
        "Dummy (majority)": 0,
        "Logistic regression": 1,
        "kNN (k=25)": 2,
        "Neural net (MLP)": 3,
        "Random forest": 4,
        "RF + high-impact threshold": 5,
    }
    out["_m"] = out["model"].map(order).fillna(9)
    out["_f"] = out["feature_set"].map({"location": 0, "weather": 1, "both": 2}).fillna(9)
    out["_s"] = out["split"].map({"random": 0, "temporal": 1, "state": 2}).fillna(9)
    out["_b"] = out["block"].str[0].astype(int)
    out = out.sort_values(["_b", "_s", "_f", "_m", "experiment"]).drop(columns=["_m", "_f", "_s", "_b"])

    dest = Path(__file__).resolve().parents[1] / "results" / "rq1_main_results.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(out)} rows)")


if __name__ == "__main__":
    main()
