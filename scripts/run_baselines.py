"""
Day-3 smoke test and the first results table: every model at DEFAULT settings,
for the requested feature sets and split, logged to results/results.csv.

    python scripts/run_baselines.py                                  # both features, random split
    python scripts/run_baselines.py --split temporal --features location weather both
    python scripts/run_baselines.py --models lr rf --target binary --who justin
    python scripts/run_baselines.py --data data/fake_accidents.csv  # dry run on fake data

Models (all with class_weight='balanced' unless --no-balance):
    majority  DummyClassifier(most_frequent)          -- the accuracy trap
    lr        LogisticRegression
    rf        RandomForestClassifier
    knn       KNeighborsClassifier (trained on <= --knn-max-rows rows)
    mlp       MLPClassifier (small, early stopping)   -- no class_weight support
    lgbm      LightGBM (optional, if installed)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                             # noqa: E402
from sklearn.dummy import DummyClassifier                      # noqa: E402
from sklearn.ensemble import RandomForestClassifier            # noqa: E402
from sklearn.linear_model import LogisticRegression            # noqa: E402
from sklearn.neighbors import KNeighborsClassifier             # noqa: E402
from sklearn.neural_network import MLPClassifier               # noqa: E402

from pipeline import config as C                               # noqa: E402
from pipeline.data import load_data                            # noqa: E402
from pipeline.evaluate import evaluate, results_table          # noqa: E402


def build_model(key: str, balanced: bool, seed: int, n_train: int = 0, rf_max_samples: int = 1_000_000):
    cw = "balanced" if balanced else None
    if key == "majority":
        return DummyClassifier(strategy="most_frequent")
    if key == "lr":
        return LogisticRegression(max_iter=2000, class_weight=cw)
    if key == "rf":
        # max_samples caps the bootstrap rows per tree: on the full 7.7M file an uncapped forest
        # with min_samples_leaf=5 needs >10 GB of RAM. 1M rows/tree keeps it at ~2-3 GB.
        ms = rf_max_samples if (rf_max_samples and n_train > rf_max_samples) else None
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight=cw,
                                      max_samples=ms, n_jobs=-1, random_state=seed)
    if key == "knn":
        return KNeighborsClassifier(n_neighbors=25, n_jobs=-1)
    if key == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=seed)
    if key == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                  class_weight=cw, random_state=seed, verbose=-1)
    raise ValueError(key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--sample-n", type=int, default=None, help="random subsample for speed, e.g. 100000")
    ap.add_argument("--split", default="random", choices=C.SPLITS)
    ap.add_argument("--features", nargs="+", default=["both"], choices=C.FEATURE_SETS)
    ap.add_argument("--target", default="multiclass", choices=C.TARGETS)
    ap.add_argument("--models", nargs="+", default=["majority", "lr", "rf", "knn", "mlp"])
    ap.add_argument("--knn-max-rows", type=int, default=100_000)
    ap.add_argument("--rf-max-samples", type=int, default=1_000_000, help="bootstrap rows per tree (memory cap); 0 = all rows")
    ap.add_argument("--no-balance", action="store_true", help="disable class_weight='balanced'")
    ap.add_argument("--who", default="")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    for fs in a.features:
        X_tr, y_tr, X_va, y_va = load_data(fs, a.split, a.target, path=a.data, sample_n=a.sample_n, seed=a.seed)
        print(f"\n=== feature_set={fs}  split={a.split}  target={a.target}  "
              f"train={X_tr.shape}  val={X_va.shape}  (classes in train: {sorted(set(y_tr))})")
        for key in a.models:
            model = build_model(key, not a.no_balance, a.seed, n_train=len(X_tr), rf_max_samples=a.rf_max_samples)
            Xf, yf = X_tr, y_tr
            note = "defaults" + ("" if a.no_balance or key in ("majority", "knn", "mlp") else "; class_weight=balanced")
            if key == "rf" and getattr(model, "max_samples", None):
                note += f"; max_samples={model.max_samples}"
            if key == "knn" and len(X_tr) > a.knn_max_rows:
                rng = np.random.default_rng(a.seed)
                idx = rng.choice(len(X_tr), size=a.knn_max_rows, replace=False)
                Xf, yf = X_tr.iloc[idx], y_tr.iloc[idx]
                note += f"; trained on {a.knn_max_rows} rows"
            t0 = time.time()
            model.fit(Xf, yf)
            fit_s = time.time() - t0
            evaluate(model, X_va, y_va, name=f"{key}_{fs}_{a.split}_{a.target}", feature_set=fs,
                     split=a.split, who=a.who, notes=f"{note}; fit {fit_s:.0f}s")

    print("\nAUPRC_high table (latest run per name):")
    print(results_table(metric="auprc_high").to_string())
    print("\nmacro-F1 table:")
    print(results_table(metric="macro_f1").to_string())
