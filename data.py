"""Prepare three validation splits and keep the final test rows out of every run."""
import pandas as pd
from sklearn.model_selection import train_test_split

from features import POI_FLAGS, build_preprocessor, clean_raw

SEED = 334
SPLITS = ("random", "temporal", "state")
_CSV_DTYPES = {
    "Severity": "int8", "Start_Time": "string",
    "Start_Lat": "float32", "Start_Lng": "float32", "County": "category", "State": "category",
    "Timezone": "category", "Temperature(F)": "float32", "Wind_Chill(F)": "float32",
    "Humidity(%)": "float32", "Pressure(in)": "float32", "Visibility(mi)": "float32",
    "Wind_Direction": "category", "Wind_Speed(mph)": "float32", "Precipitation(in)": "float32",
    "Weather_Condition": "category", "Sunrise_Sunset": "category",
}


def load_pool(path):
    raw = pd.read_csv(path, usecols=list(_CSV_DTYPES) + POI_FLAGS, dtype=_CSV_DTYPES, low_memory=False)
    df = clean_raw(raw)
    reserved = (df.Year == 2023) | df.State.isin(["GA", "OH", "AZ", "NJ"])
    return df.loc[~reserved]


def split_rows(pool, split):
    if split == "random":
        return train_test_split(pool, test_size=0.20, stratify=pool.Severity, random_state=SEED)
    if split == "temporal":
        return pool[pool.Year.between(2016, 2019)], pool[pool.Year.isin([2021, 2022])]
    if split == "state":
        validation = pool.State.isin(["NC", "VA", "MN", "OR", "TN"])
        return pool[~validation], pool[validation]
    raise ValueError(f"Unknown split {split}")


def prepare(pool, split):
    train, val = split_rows(pool, split)
    if set(train.Severity) != {1, 2, 3, 4} or (val.Severity >= 3).nunique() < 2:
        raise ValueError(f"Insufficient class coverage for {split}. Use a larger sample.")
    encoder = build_preprocessor(state_split=split == "state")
    x_train = encoder.fit_transform(train).astype("float32")
    x_val = encoder.transform(val).astype("float32")
    return x_train, train.Severity, x_val, val.Severity
