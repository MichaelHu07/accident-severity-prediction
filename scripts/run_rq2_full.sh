#!/bin/bash
# RQ2 on the full parquet. Random+temporal BOTH already done.
# This adds: state split (both), and location vs weather under temporal + state.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/US_Accidents_March23.parquet
LOG=results/rq2_full.log
mkdir -p results
echo "=== RQ2 start $(date) ===" | tee -a "$LOG"

run() {
  echo "" | tee -a "$LOG"
  echo "=== $*  $(date) ===" | tee -a "$LOG"
  python scripts/run_baselines.py --data "$DATA" --who vivian "$@" 2>&1 | tee -a "$LOG"
}

run --features both --split state --models majority lr rf
run --features location --split temporal --models rf
run --features weather --split temporal --models rf
run --features location --split state --models rf
run --features weather --split state --models rf

echo "=== RQ2 DONE $(date) ===" | tee -a "$LOG"
python scripts/rq2_summarize.py 2>&1 | tee -a "$LOG"
