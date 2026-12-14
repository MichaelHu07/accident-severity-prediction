"""
One-time conversion of the full Kaggle CSV (3 GB) to a compact parquet (~400 MB) with only the
columns the pipeline needs. Streams, so it is safe on a laptop. Takes a few minutes.

    python scripts/cache_parquet.py                                    # data/US_Accidents_March23.csv
    python scripts/cache_parquet.py data/US_Accidents_March23.csv data/full.parquet

Then use path="data/US_Accidents_March23.parquet" in load_data() / --data in the scripts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import config as C                     # noqa: E402
from pipeline.data import cache_to_parquet           # noqa: E402

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else str(C.FULL_CSV)
    dst = sys.argv[2] if len(sys.argv) > 2 else None
    out = cache_to_parquet(src, dst)
    print(f"done. use: load_data(..., path='{out}')  or  --data {out}")
