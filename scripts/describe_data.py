"""
Print the numbers the report's Dataset section needs and verify the splits.

    python scripts/describe_data.py                      # uses config.DEFAULT_CSV (500k sample)
    python scripts/describe_data.py --data data/US_Accidents_March23.parquet
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import config as C          # noqa: E402
from pipeline.data import describe        # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="CSV or parquet path (default: config.DEFAULT_CSV)")
    ap.add_argument("--sample-n", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON instead")
    a = ap.parse_args()

    info = describe(a.data, a.sample_n)
    if a.json:
        print(json.dumps(info, indent=1, default=str))
        sys.exit(0)

    print(f"\nFile: {a.data or C.DEFAULT_CSV}")
    print(f"Rows total:          {info['rows_total']:>10,}")
    print(f"Final test (locked): {info['rows_final_test']:>10,}   (Year == {C.FINAL_TEST_YEAR} or State in {C.TEST_STATES})")
    print(f"Development pool:    {info['rows_dev_pool']:>10,}")
    print(f"States:              {info['n_states']}")
    print("\nSeverity share (all rows):")
    for k, v in info["severity_share_total"].items():
        print(f"  {k}: {v:6.2%}   ({info['severity_counts_total'][k]:,})")
    print("\nRows per year:")
    for k, v in info["year_counts"].items():
        print(f"  {k}: {v:,}")
    print("\nSplit protocols (development pool only):")
    for s, d in info["splits"].items():
        print(f"  {s:9s} train={d['train']:>9,}  val={d['val']:>9,}  val high-impact share={d['val_high_impact_share']:.2%}")
    print("\nWeather missingness:")
    for k, v in info["weather_missing_share"].items():
        print(f"  {k:18s} {v:6.2%}")
    print()
