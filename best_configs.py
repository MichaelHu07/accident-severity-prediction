"""Role A (Vivian) — hyperparameters to freeze for B/C and the Dec 1+ full-file rerun.

Import from experiment scripts only. Do not wire this into pipeline/features.py or
pipeline/config.py (those stay group-locked).

Headline pick on the 500k sample, random split, location+weather:
  RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced")
  AUPRC_high ≈ 0.483  (≈2.5× the 19.4% high-impact base rate)

Keep `max_samples=1_000_000` on the 7.7M file. Never lift that cap.
kNN trains on at most KNN_MAX_ROWS rows (instance-based; will not scale).
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

SEED = 334
KNN_MAX_ROWS = 100_000
RF_MAX_SAMPLES_FULLFILE = 1_000_000

# Frozen after the 500k ladder + class-handling sweep (scripts/rq1_signal.py).
LR = dict(max_iter=2000, class_weight="balanced", C=1.0, solver="lbfgs")
RF = dict(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED)
KNN = dict(n_neighbors=25, n_jobs=-1)
MLP = dict(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=SEED)

# Best *reported* experiment: model + feature set + split + target.
BEST = dict(
    key="rf",
    feature_set="both",
    split="random",
    target="multiclass",
    name="rf_both_random_multiclass",
    notes="class_weight=balanced; min_samples_leaf=5; n_estimators=200",
)


def make_model(key: str, n_train: int = 0, class_weight: str | None = "balanced", **overrides):
    """Build an unfitted sklearn estimator. `key` in {majority, lr, rf, knn, mlp}."""
    key = key.lower()
    if key in ("majority", "dummy"):
        return DummyClassifier(strategy="most_frequent")
    if key == "lr":
        params = {**LR, **overrides}
        if "class_weight" not in overrides:
            params["class_weight"] = class_weight
        return LogisticRegression(**params)
    if key == "rf":
        params = {**RF, **overrides}
        if "class_weight" not in overrides:
            params["class_weight"] = class_weight
        cap = params.pop("max_samples", RF_MAX_SAMPLES_FULLFILE)
        if n_train and cap and n_train > cap:
            params["max_samples"] = cap
        return RandomForestClassifier(**params)
    if key == "knn":
        return KNeighborsClassifier(**{**KNN, **overrides})
    if key == "mlp":
        return MLPClassifier(**{**MLP, **overrides})
    raise ValueError(f"unknown model key {key!r}")
