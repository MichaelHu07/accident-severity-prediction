"""
Loading and splitting.

    from pipeline.data import load_data
    X_tr, y_tr, X_va, y_va = load_data(feature_set="both", split="temporal")

Definitions (see config.py for the constants):

  development pool  = all rows EXCEPT the locked final test set
  final test set    = Year == 2023  OR  State in TEST_STATES          (locked until the agreed date)

  split="random"    : stratified 80/20 split of the pool
  split="temporal"  : train Years 2016-2019, validate Years 2021-2022   (2020 skipped)
  split="state"     : train pool states not in VAL_STATES, validate VAL_STATES
                      -> State / County / Grid_Cell are dropped automatically

The preprocessor (imputation, scaling, encodings) is always FIT ON THE TRAINING ROWS ONLY
and then applied to validation/test rows.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .features import (
    META_COLS, RAW_USECOLS, TARGET_COL, build_preprocessor, clean_raw, feature_columns,
)

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
_CSV_DTYPES = {
    "ID": "string", "Source": "category", "Severity": "int8", "Start_Time": "string",
    "Start_Lat": "float32", "Start_Lng": "float32", "County": "category", "State": "category",
    "Timezone": "category", "Temperature(F)": "float32", "Wind_Chill(F)": "float32",
    "Humidity(%)": "float32", "Pressure(in)": "float32", "Visibility(mi)": "float32",
    "Wind_Direction": "category", "Wind_Speed(mph)": "float32", "Precipitation(in)": "float32",
    "Weather_Condition": "category", "Sunrise_Sunset": "category",
}


# For the streaming converter, categoricals are read as plain strings so every chunk has the same
# arrow schema (per-chunk category codes would not). Parquet dictionary-encodes them anyway.
_CSV_DTYPES_STREAM = {k: ("string" if v == "category" else v) for k, v in _CSV_DTYPES.items()}


def cache_to_parquet(csv_path: str | Path, parquet_path: str | Path | None = None,
                     chunksize: int = 500_000, verbose: bool = True) -> Path:
    """One-time conversion of the (large) CSV to a compact parquet with only the needed columns.
    Streams chunk by chunk, so peak memory is ~1 chunk (safe on an 8 GB laptop).
    After this, pass the .parquet path to load_data(path=...) - it loads in seconds."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    csv_path = Path(csv_path)
    parquet_path = Path(parquet_path) if parquet_path else csv_path.with_suffix(".parquet")
    writer, n = None, 0
    for chunk in pd.read_csv(csv_path, usecols=RAW_USECOLS, dtype=_CSV_DTYPES_STREAM,
                             chunksize=chunksize, low_memory=False):
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(parquet_path, table.schema, compression="zstd")
        else:
            table = table.cast(writer.schema)   # keep one schema across chunks
        writer.write_table(table)
        n += len(chunk)
        if verbose:
            print(f"  {n:,} rows written", end="\r")
    if writer is not None:
        writer.close()
    if verbose:
        print(f"\nwrote {n:,} rows -> {parquet_path} ({parquet_path.stat().st_size / 1e6:.0f} MB)")
    return parquet_path


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, usecols=RAW_USECOLS, dtype=_CSV_DTYPES, low_memory=False)


@functools.lru_cache(maxsize=4)
def load_raw(path: str | Path | None = None, sample_n: int | None = None, seed: int = C.SEED) -> pd.DataFrame:
    """Read + clean the raw file. Cached in-process so repeated load_data() calls are free.
    sample_n: optional random subsample (after loading) for quick experiments."""
    path = Path(path) if path else C.DEFAULT_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle files into {C.DATA_DIR} "
            f"(or pass path=...). For a dry run use scripts/make_fake_data.py.")
    df = _read_raw(path)
    df = clean_raw(df)
    if sample_n is not None and sample_n < len(df):
        df = df.sample(n=sample_n, random_state=seed)
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def is_final_test(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the locked final test rows."""
    return (df["Year"] == C.FINAL_TEST_YEAR) | df["State"].astype("string").isin(C.TEST_STATES)


def dev_pool(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[~is_final_test(df)]


def split_indices(pool: pd.DataFrame, split: str, seed: int = C.SEED):
    """Return (train_index, val_index) into `pool` for the given protocol."""
    if split == "random":
        tr, va = train_test_split(pool.index, test_size=C.RANDOM_VAL_FRACTION,
                                  stratify=pool[TARGET_COL], random_state=seed)
        return pd.Index(tr), pd.Index(va)
    if split == "temporal":
        tr = pool.index[pool["Year"].isin(C.TEMPORAL_TRAIN_YEARS)]
        va = pool.index[pool["Year"].isin(C.TEMPORAL_VAL_YEARS)]
        return tr, va
    if split == "state":
        st = pool["State"].astype("string")
        tr = pool.index[~st.isin(C.VAL_STATES)]
        va = pool.index[st.isin(C.VAL_STATES)]
        return tr, va
    raise ValueError(f"split must be one of {C.SPLITS}, got {split!r}")


def make_target(sev: pd.Series, target: str = "multiclass") -> pd.Series:
    if target == "multiclass":
        return sev.astype("int8")
    if target == "binary":
        return (sev >= C.HIGH_IMPACT_MIN_SEVERITY).astype("int8")
    raise ValueError(f"target must be one of {C.TARGETS}, got {target!r}")


def _fit_transform(train_df, other_df, cols):
    pre = build_preprocessor(cols)
    X_tr = pre.fit_transform(train_df[cols])
    X_ot = pre.transform(other_df[cols])
    # keep float32 to halve memory on the full data
    X_tr = X_tr.astype("float32")
    X_ot = X_ot.astype("float32")
    return X_tr, X_ot, pre


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_data(feature_set: str = "both", split: str = "random", target: str = "multiclass",
              path: str | Path | None = None, sample_n: int | None = None, seed: int = C.SEED,
              drop_region_ids: bool | None = None, return_meta: bool = False,
              return_preprocessor: bool = False):
    """
    Returns X_train, y_train, X_val, y_val  (pandas DataFrames / Series).

    feature_set : "location" | "weather" | "both"
    split       : "random" | "temporal" | "state"
    target      : "multiclass" (Severity 1-4) | "binary" (1 if Severity >= 3)
    path        : CSV or parquet; default config.DEFAULT_CSV (the 500k sample)
    sample_n    : random subsample of rows for quick experiments (e.g. 100_000)
    drop_region_ids : drop State/County/Grid_Cell. Default: True for split="state", else False
    return_meta : also return (meta_train, meta_val) with ID, Source, Year, State, Severity
                  aligned row-for-row with X (useful for per-state / per-source analysis)
    return_preprocessor : also return the fitted ColumnTransformer
    """
    if drop_region_ids is None:
        drop_region_ids = (split == "state")
    cols = feature_columns(feature_set, drop_region_ids)

    raw = load_raw(path, sample_n, seed)
    pool = dev_pool(raw)
    tr_idx, va_idx = split_indices(pool, split, seed)
    tr, va = pool.loc[tr_idx], pool.loc[va_idx]

    X_tr, X_va, pre = _fit_transform(tr, va, cols)
    y_tr = make_target(tr[TARGET_COL], target).reset_index(drop=True)
    y_va = make_target(va[TARGET_COL], target).reset_index(drop=True)
    X_tr = X_tr.reset_index(drop=True)
    X_va = X_va.reset_index(drop=True)

    out = [X_tr, y_tr, X_va, y_va]
    if return_meta:
        meta_cols = ["ID", "Source", "Year", "State", "Severity"]
        out += [tr[meta_cols].reset_index(drop=True), va[meta_cols].reset_index(drop=True)]
    if return_preprocessor:
        out.append(pre)
    return tuple(out)


def load_final_test(feature_set: str = "both", kind: str = "temporal", target: str = "multiclass",
                    path: str | Path | None = None, seed: int = C.SEED, unlock: bool = False,
                    return_meta: bool = False):
    """
    LOCKED. Returns X_dev, y_dev, X_test, y_test where the model should be trained on the
    WHOLE development pool and evaluated ONCE on the test rows.

    kind="temporal": test = Year 2023 rows in non-test states        (region ids kept)
    kind="state"   : test = TEST_STATES rows in years <= 2022         (region ids dropped)

    Requires unlock=True AND the environment variable FINAL_TEST_UNLOCKED=1 so that nobody
    calls it by accident before the agreed date.
    """
    if not (unlock and os.environ.get("FINAL_TEST_UNLOCKED") == "1"):
        raise PermissionError(
            "The final test set is locked. Agree on the date with the group, then call with "
            "unlock=True and set FINAL_TEST_UNLOCKED=1 in your environment.")
    raw = load_raw(path, None, seed)
    test_mask = is_final_test(raw)
    pool = raw.loc[~test_mask]
    st = raw["State"].astype("string")
    if kind == "temporal":
        test = raw.loc[(raw["Year"] == C.FINAL_TEST_YEAR) & ~st.isin(C.TEST_STATES)]
        cols = feature_columns(feature_set, drop_region_ids=False)
    elif kind == "state":
        test = raw.loc[st.isin(C.TEST_STATES) & (raw["Year"] != C.FINAL_TEST_YEAR)]
        cols = feature_columns(feature_set, drop_region_ids=True)
    else:
        raise ValueError("kind must be 'temporal' or 'state'")

    X_dev, X_te, _ = _fit_transform(pool, test, cols)
    y_dev = make_target(pool[TARGET_COL], target).reset_index(drop=True)
    y_te = make_target(test[TARGET_COL], target).reset_index(drop=True)
    out = [X_dev.reset_index(drop=True), y_dev, X_te.reset_index(drop=True), y_te]
    if return_meta:
        meta_cols = ["ID", "Source", "Year", "State", "Severity"]
        out += [pool[meta_cols].reset_index(drop=True), test[meta_cols].reset_index(drop=True)]
    return tuple(out)


def describe(path: str | Path | None = None, sample_n: int | None = None) -> dict:
    """Row counts for every split, class balance, and weather missingness. Used by scripts/describe_data.py."""
    raw = load_raw(path, sample_n)
    pool = dev_pool(raw)
    info = {
        "rows_total": int(len(raw)),
        "rows_final_test": int(is_final_test(raw).sum()),
        "rows_dev_pool": int(len(pool)),
        "severity_counts_total": raw[TARGET_COL].value_counts().sort_index().to_dict(),
        "severity_share_total": raw[TARGET_COL].value_counts(normalize=True).sort_index().round(4).to_dict(),
        "year_counts": raw["Year"].value_counts().sort_index().to_dict(),
        "n_states": int(raw["State"].nunique()),
        "splits": {},
        "weather_missing_share": {},
    }
    for s in C.SPLITS:
        tr, va = split_indices(pool, s)
        info["splits"][s] = {
            "train": int(len(tr)), "val": int(len(va)),
            "val_high_impact_share": float((pool.loc[va, TARGET_COL] >= C.HIGH_IMPACT_MIN_SEVERITY).mean()) if len(va) else float("nan"),
        }
    from .features import WEATHER_NUMERIC
    for c in WEATHER_NUMERIC + ["Weather_Group", "Sunrise_Sunset"]:
        col = raw[c]
        miss = col.isna() if c in WEATHER_NUMERIC else (col.astype("string") == "Unknown")
        info["weather_missing_share"][c] = round(float(miss.mean()), 4)
    return info
