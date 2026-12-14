#!/bin/bash
# Headline full-file RQ1 (Dummy + LR + RF). Do not run MLP/kNN here.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=results/full_rq1_headline.log
mkdir -p results
PY="${PYTHON:-python}"
echo "=== start $(date)  python=$($PY -c 'import sys; print(sys.executable)') ===" | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "=== 1/3 both + random  majority lr rf ===" | tee -a "$LOG"
$PY scripts/run_baselines.py --data data/US_Accidents_March23.parquet \
  --features both --split random --models majority lr rf --who vivian 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "=== 2/3 both + temporal  majority lr rf ===" | tee -a "$LOG"
$PY scripts/run_baselines.py --data data/US_Accidents_March23.parquet \
  --features both --split temporal --models majority lr rf --who vivian 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "=== 3/3 location weather + random  rf ===" | tee -a "$LOG"
$PY scripts/run_baselines.py --data data/US_Accidents_March23.parquet \
  --features location weather --split random --models rf --who vivian 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "=== done $(date) ===" | tee -a "$LOG"
$PY - <<'PY' | tee -a "$LOG"
from pipeline.evaluate import load_results, results_table
import pandas as pd
df = load_results()
v = df[df["who"]=="vivian"].copy()
v = v.sort_values("timestamp").drop_duplicates("name", keep="last")
keep = v[v["name"].isin([
    "majority_both_random_multiclass","lr_both_random_multiclass","rf_both_random_multiclass",
    "majority_both_temporal_multiclass","lr_both_temporal_multiclass","rf_both_temporal_multiclass",
    "rf_location_random_multiclass","rf_weather_random_multiclass",
])]
cols = ["name","n_eval","auprc_high","base_rate_high","auprc_high_lift","macro_f1","recall_3","recall_4","accuracy"]
print("\n=== FULL-FILE HEADLINE (latest vivian) ===")
print(keep[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
PY
