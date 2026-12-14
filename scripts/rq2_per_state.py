"""Per-state high-impact recall on the random-split val set (RQ2 diagnostic).

Default: 500k sample (minutes). Full file: pass the parquet path (adds load+fit time).

    python scripts/rq2_per_state.py
    python scripts/rq2_per_state.py data/US_Accidents_March23.parquet
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from best_configs import make_model
from pipeline import load_data, evaluate
from pipeline import config as C

DATA = sys.argv[1] if len(sys.argv) > 1 else str(C.SAMPLE_CSV)
OUT = C.RESULTS_DIR / "rq2_per_state.csv"

print("load_data both/random", DATA)
X_tr, y_tr, X_va, y_va, meta_tr, meta_va = load_data(
    "both", "random", path=DATA, return_meta=True, seed=C.SEED)
model = make_model("rf", n_train=len(X_tr))
print("fit RF", X_tr.shape)
model.fit(X_tr, y_tr)
evaluate(model, X_va, y_va, name="rf_both_random_multiclass_rq2meta",
         feature_set="both", split="random", who="vivian",
         notes="RQ2 per-state diagnostic; same frozen RF")

hi = (y_va.to_numpy() >= 3)
pred = np.asarray(model.predict(X_va))
pred_hi = pred >= 3
tab = pd.DataFrame({
    "state": meta_va["State"].astype(str),
    "hit": pred_hi & hi,
    "pos": hi,
    "n": 1,
})
g = tab.groupby("state").sum()
g["recall_high"] = g["hit"] / g["pos"].replace(0, np.nan)
g = g.sort_values("recall_high")
g.to_csv(OUT)
print("wrote", OUT)
print(g["recall_high"].round(3).to_string())
