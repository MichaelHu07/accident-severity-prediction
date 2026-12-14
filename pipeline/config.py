"""
Project-wide constants. Change these ONLY by group agreement, because every
experiment depends on them. If you change a split definition after results
exist, those results must be rerun.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Put the Kaggle files here (https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)
SAMPLE_CSV = DATA_DIR / "US_Accidents_March23_sampled_500k.csv"   # 500k sample (dev)
FULL_CSV = DATA_DIR / "US_Accidents_March23.csv"                  # 7.7M rows (final runs)
DEFAULT_CSV = SAMPLE_CSV

RESULTS_CSV = RESULTS_DIR / "results.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 334

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
# Severity 1-4 = impact on traffic flow (NOT injury). Binary task: high-impact = 3 or 4.
HIGH_IMPACT_MIN_SEVERITY = 3

# ---------------------------------------------------------------------------
# LOCKED FINAL TEST SET  (do not evaluate on it until the agreed date)
# ---------------------------------------------------------------------------
# Rows are in the final test set if (Year == FINAL_TEST_YEAR) OR (State in TEST_STATES).
# Everything else is the "development pool" that the three split protocols draw from.
FINAL_TEST_YEAR = 2023
TEST_STATES = ["GA", "OH", "AZ", "NJ"]

# ---------------------------------------------------------------------------
# Development split protocols (all operate on the development pool only)
# ---------------------------------------------------------------------------
# random:   stratified 80/20 split of the pool
RANDOM_VAL_FRACTION = 0.20

# temporal: train on TEMPORAL_TRAIN_YEARS, validate on TEMPORAL_VAL_YEARS (2020 skipped: COVID / break year)
TEMPORAL_TRAIN_YEARS = [2016, 2017, 2018, 2019]
TEMPORAL_VAL_YEARS = [2021, 2022]

# state:    train on all pool states except VAL_STATES, validate on VAL_STATES
#           (region identifiers State/County/Grid_Cell are dropped for this protocol)
VAL_STATES = ["NC", "VA", "MN", "OR", "TN"]

SPLITS = ("random", "temporal", "state")
FEATURE_SETS = ("location", "weather", "both")
TARGETS = ("multiclass", "binary")

# Coordinate grid size (degrees) for the Grid_Cell location feature
GRID_DEG = 0.5
