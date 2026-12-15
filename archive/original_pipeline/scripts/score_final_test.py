"""Score the locked final test set ONCE, with the frozen configurations.

Put this file in the pipeline's scripts/ folder and run from the pipeline folder:

    FINAL_TEST_UNLOCKED=1 python scripts/score_final_test.py --data data/US_Accidents_March23.parquet

Trains majority / LR / RF on the whole development pool (everything except the
locked rows) and scores them on the locked rows, for both test kinds:
  temporal = all 2023 reports
  state    = all reports from GA, OH, AZ, NJ (region IDs dropped by the loader)
Results are appended to results/results.csv with split = final_temporal / final_state.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from pipeline.config import SEED
from pipeline.data import load_final_test
from pipeline.evaluate import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None,
                help="CSV or parquet path; omit to use the pipeline default (500k sample)")
ap.add_argument("--kinds", default="temporal,state")
ap.add_argument("--models", default="majority,lr,rf")
ap.add_argument("--who", default="justin")
ap.add_argument("--rf-max-samples", type=int, default=1_000_000,
                help="rows per tree for the forest (memory cap on full data)")
args = ap.parse_args()

for kind in args.kinds.split(","):
    kwargs = {"unlock": True}
    if args.data:
        kwargs["path"] = args.data
    X_tr, y_tr, X_te, y_te = load_final_test("both", kind=kind, **kwargs)
    n_tr = len(X_tr)
    print(f"\n[{kind}] train {n_tr:,} rows  |  locked test {len(X_te):,} rows  |  "
          f"test base rate (sev>=3) {(y_te >= 3).mean():.3f}", flush=True)

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "lr": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "rf": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            max_samples=min(args.rf_max_samples, n_tr), n_jobs=-1, random_state=SEED),
    }
    for name in args.models.split(","):
        t0 = time.time()
        model = models[name].fit(X_tr, y_tr)
        print(f"  {name}: fit in {time.time() - t0:.0f}s", flush=True)
        evaluate(model, X_te, y_te,
                 name=f"{name}_final_{kind}", feature_set="both",
                 split=f"final_{kind}", who=args.who,
                 notes=f"locked test set, kind={kind}, data={args.data or 'default'}")
