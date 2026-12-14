"""
Feature policy for the US Accidents (2016-2023) dataset.

This file is the single source of truth for:
  * which raw columns are LEAKAGE (never used),
  * which columns form the LOCATION and WEATHER feature sets,
  * how messy raw columns are cleaned (weather grouping, wind grouping, grid cell),
  * the sklearn preprocessor that encodes everything (fit on TRAINING rows only).

Nothing here touches the target or the split logic (see data.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import GRID_DEG

# ---------------------------------------------------------------------------
# Raw column names in the Kaggle CSV -> safe names used everywhere downstream
# (parentheses/percent signs break LightGBM and some plotting code)
# ---------------------------------------------------------------------------
RENAME = {
    "Distance(mi)": "Distance_mi",
    "Temperature(F)": "Temperature_F",
    "Wind_Chill(F)": "Wind_Chill_F",
    "Humidity(%)": "Humidity_pct",
    "Pressure(in)": "Pressure_in",
    "Visibility(mi)": "Visibility_mi",
    "Wind_Speed(mph)": "Wind_Speed_mph",
    "Precipitation(in)": "Precipitation_in",
}

# ---------------------------------------------------------------------------
# Column policy
# ---------------------------------------------------------------------------
TARGET_COL = "Severity"

# Recorded AFTER the accident, or identify the outcome -> never features.
LEAKAGE_COLS = [
    "End_Time",        # when the traffic impact ended  (defines severity)
    "End_Lat", "End_Lng",
    "Distance_mi",     # length of road affected        (defines severity)
    "Description",     # free text written after the fact
    "Source",          # reporting provider (reporting-habit leak; kept in meta for audits)
    "Weather_Timestamp",
]

# Clock-time features are excluded BY DESIGN (project scope: place + weather only).
# Start_Time is used only to derive Year for the temporal split.
TIME_COLS_EXCLUDED = ["Start_Time", "Civil_Twilight", "Nautical_Twilight", "Astronomical_Twilight"]

# Identifiers / too high-cardinality / constant -> dropped.
DROPPED_COLS = ["ID", "Street", "City", "Zipcode", "Country", "Airport_Code"]

# 13 road-context ("points of interest") boolean flags
POI_FLAGS = [
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway",
    "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal", "Turning_Loop",
]

# Region identifiers: legitimate location features for random/temporal splits, but
# meaningless for unseen states -> dropped automatically under the state split.
REGION_ID_COLS = ["State", "County", "Grid_Cell"]

LOCATION_NUMERIC = ["Start_Lat", "Start_Lng"]
LOCATION_LOWCARD = ["State", "Timezone"]          # one-hot
LOCATION_HIGHCARD = ["County", "Grid_Cell"]       # frequency-encoded
LOCATION_COLS = LOCATION_NUMERIC + LOCATION_LOWCARD + LOCATION_HIGHCARD + POI_FLAGS

WEATHER_NUMERIC = [
    "Temperature_F", "Wind_Chill_F", "Humidity_pct", "Pressure_in",
    "Visibility_mi", "Wind_Speed_mph", "Precipitation_in",
]
WEATHER_LOWCARD = ["Weather_Group", "Wind_Dir_Group", "Sunrise_Sunset"]   # one-hot
WEATHER_COLS = WEATHER_NUMERIC + WEATHER_LOWCARD

ALL_COLS = LOCATION_COLS + WEATHER_COLS

# Raw columns we must read from the CSV to build everything above (+ meta)
META_COLS = ["ID", "Source", "Start_Time", "State", "Severity"]
RAW_USECOLS = sorted(set(
    META_COLS
    + ["Start_Lat", "Start_Lng", "County", "Timezone"]
    + POI_FLAGS
    + ["Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)",
       "Wind_Speed(mph)", "Precipitation(in)", "Wind_Direction", "Weather_Condition", "Sunrise_Sunset"]
))


def feature_columns(feature_set: str = "both", drop_region_ids: bool = False) -> list[str]:
    """Column list for a feature set. drop_region_ids=True removes State/County/Grid_Cell."""
    if feature_set == "location":
        cols = list(LOCATION_COLS)
    elif feature_set == "weather":
        cols = list(WEATHER_COLS)
    elif feature_set == "both":
        cols = list(ALL_COLS)
    else:
        raise ValueError(f"feature_set must be one of location/weather/both, got {feature_set!r}")
    if drop_region_ids:
        cols = [c for c in cols if c not in REGION_ID_COLS]
    return cols


# ---------------------------------------------------------------------------
# Cleaning of raw columns (pure functions on a DataFrame; no fitting, no target)
# ---------------------------------------------------------------------------
_WEATHER_RULES = [
    # (group, keywords) -- order matters: first match wins
    ("Thunderstorm", ["thunder", "t-storm", "tstorm"]),
    ("Snow_Ice",     ["snow", "sleet", "ice", "wintry", "hail", "freezing", "pellets", "blizzard"]),
    ("Fog_Haze",     ["fog", "mist", "haze", "smoke"]),
    ("Rain",         ["rain", "drizzle", "shower", "precip"]),
    ("Windy_Dust",   ["wind", "dust", "sand", "squall", "tornado", "funnel"]),
    ("Cloudy",       ["cloud", "overcast"]),
    ("Clear",        ["fair", "clear"]),
]


def group_weather_condition(s: pd.Series) -> pd.Series:
    """Map ~140 raw Weather_Condition strings to 8 groups (+ 'Unknown' for missing)."""
    low = s.astype("string").str.lower()
    out = pd.Series("Other", index=s.index, dtype="object")
    assigned = pd.Series(False, index=s.index)
    for group, kws in _WEATHER_RULES:
        hit = pd.Series(False, index=s.index)
        for kw in kws:
            hit |= low.str.contains(kw, regex=False).fillna(False).astype(bool)
        hit &= ~assigned
        out[hit] = group
        assigned |= hit
    out[low.isna() | low.str.contains("n/a", regex=False).fillna(False).astype(bool)] = "Unknown"
    return out.astype("category")


_COMPASS_WORDS = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}


def group_wind_direction(s: pd.Series) -> pd.Series:
    """Map Wind_Direction to 8 compass sectors + Calm + Variable + Unknown."""
    up = s.astype("string").str.upper().str.strip()

    def one(v):
        if v is pd.NA or v is None:
            return "Unknown"
        if v.startswith("CALM"):
            return "Calm"
        if v.startswith("VAR"):
            return "Variable"
        if v in _COMPASS_WORDS:
            return _COMPASS_WORDS[v]
        if len(v) == 3:          # NNE -> NE, ESE -> SE, ...
            v = v[1:]
        if v in {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}:
            return v
        return "Unknown"

    return up.map(one).astype("category")


def add_grid_cell(df: pd.DataFrame, size_deg: float = GRID_DEG) -> pd.Series:
    """Coarse lat/lng grid cell id, e.g. '67_-169' for a 0.5-degree grid."""
    lat = np.floor(df["Start_Lat"] / size_deg).astype("Int64").astype("string")
    lng = np.floor(df["Start_Lng"] / size_deg).astype("Int64").astype("string")
    return (lat + "_" + lng).astype("category")


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply renames + derived columns. Returns a new DataFrame with:
      safe column names, Year, Grid_Cell, Weather_Group, Wind_Dir_Group,
      POI flags as int8, Sunrise_Sunset with 'Unknown' for missing.
    Raw columns not needed downstream are left as-is (data.py decides what to keep).
    """
    df = df.rename(columns=RENAME)   # rename already returns a new frame; no extra deep copy (matters at 7.7M rows)

    # Start_Time sometimes carries fractional seconds -> slice to seconds, parse
    st = pd.to_datetime(df["Start_Time"].astype("string").str.slice(0, 19),
                        format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df["Start_Time"] = st
    df["Year"] = st.dt.year.astype("Int16")

    df["Grid_Cell"] = add_grid_cell(df)
    df["Weather_Group"] = group_weather_condition(df["Weather_Condition"])
    df["Wind_Dir_Group"] = group_wind_direction(df["Wind_Direction"])

    ss = df["Sunrise_Sunset"].astype("string").fillna("Unknown")
    df["Sunrise_Sunset"] = ss.where(ss.isin(["Day", "Night"]), "Unknown").astype("category")

    for c in POI_FLAGS:
        df[c] = df[c].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype("int8")

    for c in ["State", "County", "Timezone"]:
        df[c] = df[c].astype("string").fillna("Unknown").astype("category")
    for c in ["Source", "Wind_Direction", "Weather_Condition"]:   # same dtype whether loaded from CSV or parquet
        df[c] = df[c].astype("category")

    for c in WEATHER_NUMERIC + LOCATION_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")

    df["Severity"] = df["Severity"].astype("int8")
    return df


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its relative frequency in the TRAINING data.
    Unseen categories -> 0. Leak-free (never looks at the target)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.maps_ = {}
        for c in X.columns:
            vc = X[c].astype("string").value_counts(normalize=True, dropna=False)
            self.maps_[c] = vc.to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros((len(X), len(self.feature_names_in_)), dtype=np.float32)
        for j, c in enumerate(self.feature_names_in_):
            out[:, j] = X[c].astype("string").map(self.maps_[c]).fillna(0.0).astype(np.float32).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_freq" for c in self.feature_names_in_], dtype=object)


def build_preprocessor(cols: list[str]) -> ColumnTransformer:
    """
    ColumnTransformer for the given feature columns:
      numeric  -> median impute (+ missing indicator for weather) -> standardize
      low-card -> one-hot (unknown categories ignored)
      high-card-> frequency encoding
      flags    -> passthrough (already 0/1)
    Output is a pandas DataFrame with readable column names.
    """
    num_weather = [c for c in cols if c in WEATHER_NUMERIC]
    num_loc = [c for c in cols if c in LOCATION_NUMERIC]
    lowcard = [c for c in cols if c in LOCATION_LOWCARD + WEATHER_LOWCARD]
    highcard = [c for c in cols if c in LOCATION_HIGHCARD]
    flags = [c for c in cols if c in POI_FLAGS]

    parts = []
    if num_weather:
        parts.append(("wx_num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), num_weather))
    if num_loc:
        parts.append(("loc_num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_loc))
    if lowcard:
        parts.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), lowcard))
    if highcard:
        parts.append(("freq", FrequencyEncoder(), highcard))
    if flags:
        parts.append(("flags", "passthrough", flags))

    pre = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre
