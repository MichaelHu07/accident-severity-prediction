"""Convert report-time fields to model inputs. Fit encoders only on training rows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GRID_DEG = 0.5

RENAME = {
    "Temperature(F)": "Temperature_F",
    "Wind_Chill(F)": "Wind_Chill_F",
    "Humidity(%)": "Humidity_pct",
    "Pressure(in)": "Pressure_in",
    "Visibility(mi)": "Visibility_mi",
    "Wind_Speed(mph)": "Wind_Speed_mph",
    "Precipitation(in)": "Precipitation_in",
}

# 13 road-context ("points of interest") boolean flags
POI_FLAGS = [
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway",
    "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal", "Turning_Loop",
]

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
    """Derive the split year, geographic grid, weather groups and binary road flags."""
    df = df.rename(columns=RENAME)
    # Start_Time sometimes carries fractional seconds -> slice to seconds, parse
    st = pd.to_datetime(df["Start_Time"].astype("string").str.slice(0, 19),
                        format="%Y-%m-%d %H:%M:%S", errors="coerce")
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

    for c in WEATHER_NUMERIC + LOCATION_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")

    df["Severity"] = df["Severity"].astype("int8")
    return df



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


def build_preprocessor(state_split):
    """Leave state, county and grid identifiers out of geographic validation."""
    weather = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    coordinates = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categories = (["Timezone"] if state_split else LOCATION_LOWCARD) + WEATHER_LOWCARD
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    parts = [
        ("weather", weather, WEATHER_NUMERIC),
        ("coordinates", coordinates, LOCATION_NUMERIC),
        ("categories", one_hot, categories),
    ]
    if not state_split:
        parts.append(("frequency", FrequencyEncoder(), LOCATION_HIGHCARD))
    parts.append(("roads", "passthrough", POI_FLAGS))
    return ColumnTransformer(parts, verbose_feature_names_out=False).set_output(transform="pandas")
