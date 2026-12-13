"""Recreate the development sample from the Kaggle March 2023 CSV or single-file ZIP."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/US_Accidents_March23_sampled_500k.csv"))
    args = parser.parse_args()
    total = 7_728_394
    indices = np.random.RandomState(334).choice(total, 500_000, replace=False)
    pieces = []
    count = 0
    for chunk in pd.read_csv(args.source, chunksize=125_000, dtype=str, keep_default_na=False):
        selected = indices[(indices >= count) & (indices < count + len(chunk))]
        pieces.append(chunk.loc[selected])
        count += len(chunk)
    if count != total:
        raise ValueError(f"Expected {total} March 2023 records, got {count}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(pieces).loc[indices].to_csv(args.out, index=False, mode="x")


if __name__ == "__main__":
    main()
