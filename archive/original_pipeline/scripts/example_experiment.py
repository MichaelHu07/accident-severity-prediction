"""Minimal template for an experiment. Copy, rename, edit.

    python scripts/example_experiment.py                      # real 500k sample
    python scripts/example_experiment.py data/fake_accidents.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.linear_model import LogisticRegression
from pipeline import load_data, evaluate, results_table

DATA = sys.argv[1] if len(sys.argv) > 1 else None   # default: the real 500k sample in data/
X_tr, y_tr, X_va, y_va, meta_tr, meta_va = load_data("both", "temporal", path=DATA, return_meta=True)
model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
res = evaluate(model, X_va, y_va, name="lr_both_temporal_multiclass", feature_set="both", split="temporal", who="me")

# per-state breakdown (RQ2 style): recall on high-impact rows, by state
import numpy as np, pandas as pd
hi = (y_va >= 3).to_numpy()
pred_hi = (model.predict(X_va) >= 3)
by_state = pd.DataFrame({"state": meta_va["State"].astype(str), "hit": pred_hi & hi, "pos": hi}).groupby("state").sum()
print((by_state["hit"] / by_state["pos"]).round(3).sort_values().to_string())
print(results_table("auprc_high"))
