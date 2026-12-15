"""
Generate a FAKE CSV with the exact 46 columns of US_Accidents_March23.csv so the pipeline
can be smoke-tested before the real download finishes.

    python scripts/make_fake_data.py --rows 50000 --out data/fake_accidents.csv

The values are synthetic (realistic types, ranges, missingness, and a weak planted signal
so models have something to learn). NEVER report numbers from this file.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "ID", "Source", "Severity", "Start_Time", "End_Time", "Start_Lat", "Start_Lng", "End_Lat", "End_Lng",
    "Distance(mi)", "Description", "Street", "City", "County", "State", "Zipcode", "Country", "Timezone",
    "Airport_Code", "Weather_Timestamp", "Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)",
    "Visibility(mi)", "Wind_Direction", "Wind_Speed(mph)", "Precipitation(in)", "Weather_Condition",
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway", "Roundabout", "Station",
    "Stop", "Traffic_Calming", "Traffic_Signal", "Turning_Loop", "Sunrise_Sunset", "Civil_Twilight",
    "Nautical_Twilight", "Astronomical_Twilight",
]

# (state, weight, lat, lng, timezone)
STATES = [
    ("CA", 22, 36.5, -119.5, "US/Pacific"), ("FL", 11, 28.5, -81.8, "US/Eastern"), ("TX", 8, 31.0, -97.5, "US/Central"),
    ("SC", 5, 33.9, -80.9, "US/Eastern"), ("NY", 4, 42.0, -75.0, "US/Eastern"), ("NC", 4, 35.6, -79.4, "US/Eastern"),
    ("VA", 4, 37.5, -78.6, "US/Eastern"), ("PA", 4, 40.9, -77.8, "US/Eastern"), ("MN", 3, 45.0, -93.3, "US/Central"),
    ("OR", 3, 44.9, -122.9, "US/Pacific"), ("GA", 3, 33.8, -84.3, "US/Eastern"), ("AZ", 3, 33.4, -112.0, "US/Mountain"),
    ("OH", 3, 40.4, -82.9, "US/Eastern"), ("NJ", 3, 40.2, -74.6, "US/Eastern"), ("TN", 3, 36.0, -86.5, "US/Central"),
    ("IL", 3, 41.8, -88.0, "US/Central"), ("MI", 3, 42.6, -83.6, "US/Eastern"), ("LA", 2, 30.5, -91.1, "US/Central"),
    ("MD", 2, 39.1, -76.8, "US/Eastern"), ("WA", 2, 47.4, -122.3, "US/Pacific"), ("UT", 1, 40.7, -111.9, "US/Mountain"),
    ("CO", 1, 39.7, -105.0, "US/Mountain"), ("MO", 1, 38.6, -90.4, "US/Central"), ("AL", 1, 33.5, -86.8, "US/Central"),
]
WEATHER = ["Fair", "Mostly Cloudy", "Cloudy", "Partly Cloudy", "Clear", "Light Rain", "Overcast", "Scattered Clouds",
           "Rain", "Light Snow", "Fog", "Haze", "Heavy Rain", "Light Drizzle", "Snow", "Thunder", "T-Storm",
           "Wintry Mix", "Mist", "Smoke", "Fair / Windy", "Light Rain / Windy", "Blowing Dust", "Squalls",
           "Heavy T-Storm", "Light Freezing Rain", "Drizzle", "Shallow Fog", "Patches of Fog", "N/A Precipitation"]
WEATHER_P = np.array([30, 15, 10, 9, 8, 6, 5, 3, 2.5, 1.5, 1.2, 1, 0.8, 0.8, 0.6, 0.5, 0.5, 0.4, 0.4, 0.3, 0.3, 0.3,
                      0.2, 0.1, 0.3, 0.2, 0.4, 0.2, 0.2, 0.5]); WEATHER_P = WEATHER_P / WEATHER_P.sum()
WIND = ["CALM", "Calm", "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW",
        "NNW", "VAR", "Variable", "North", "South", "East", "West"]
POI_P = {"Amenity": 0.012, "Bump": 0.0005, "Crossing": 0.07, "Give_Way": 0.004, "Junction": 0.075, "No_Exit": 0.002,
         "Railway": 0.009, "Roundabout": 0.0003, "Station": 0.025, "Stop": 0.02, "Traffic_Calming": 0.001,
         "Traffic_Signal": 0.15, "Turning_Loop": 0.0}


def make(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = np.array([s[1] for s in STATES], dtype=float); w /= w.sum()
    si = rng.choice(len(STATES), size=n, p=w)
    state = np.array([STATES[i][0] for i in si])
    lat = np.array([STATES[i][2] for i in si]) + rng.normal(0, 1.2, n)
    lng = np.array([STATES[i][3] for i in si]) + rng.normal(0, 1.6, n)
    tz = np.array([STATES[i][4] for i in si])

    start = pd.Timestamp("2016-02-08") + pd.to_timedelta(rng.integers(0, 7 * 365 + 45, n), unit="D") \
        + pd.to_timedelta(rng.integers(0, 86400, n), unit="s")
    year = start.year.values
    # more rows in recent years, like the real data
    keep = rng.random(n) < np.clip((year - 2014) / 9, 0.25, 1.0)
    source = rng.choice(["Source1", "Source2", "Source3"], size=n, p=[0.6, 0.33, 0.07])

    temp = rng.normal(62, 18, n); hum = np.clip(rng.normal(65, 23, n), 1, 100); pres = rng.normal(29.6, 0.9, n)
    vis = np.clip(rng.normal(9.2, 2.5, n), 0, 10); wind = np.clip(rng.gamma(2.5, 3, n), 0, 60)
    precip = np.where(rng.random(n) < 0.85, 0.0, rng.exponential(0.08, n)).round(2)
    wchill = temp - np.where(temp < 50, wind * 0.7, 0)
    wcond = rng.choice(WEATHER, size=n, p=WEATHER_P)
    night = rng.random(n) < 0.3
    poi = {k: (rng.random(n) < p) for k, p in POI_P.items()}

    # planted signal: higher severity at night, low visibility, junctions, in some states, in early years
    logit = (-1.4 + 0.5 * night + 0.6 * (vis < 3) + 0.5 * poi["Junction"] - 0.6 * poi["Traffic_Signal"]
             + 0.4 * np.isin(state, ["PA", "NY", "IL", "MI", "OH"]) + 0.5 * (year <= 2019) + 0.3 * (source == "Source2")
             + rng.normal(0, 0.8, n))
    p_high = 1 / (1 + np.exp(-logit))
    high = rng.random(n) < p_high
    sev = np.where(high, np.where(rng.random(n) < 0.86, 3, 4), np.where(rng.random(n) < 0.011, 1, 2))
    dur_min = np.where(sev == 1, 20, np.where(sev == 2, 45, np.where(sev == 3, 120, 300))) * rng.lognormal(0, 0.6, n)
    end = start + pd.to_timedelta(dur_min, unit="m")
    dist = (np.where(sev >= 3, 2.0, 0.4) * rng.lognormal(0, 0.9, n)).round(3)

    def nanify(a, frac):
        a = a.astype(float).copy(); a[rng.random(n) < frac] = np.nan; return a

    county = np.array([f"{s} County {rng.integers(1, 40)}" for s in state])
    df = pd.DataFrame({
        "ID": [f"A-{i+1}" for i in range(n)], "Source": source, "Severity": sev,
        "Start_Time": start.strftime("%Y-%m-%d %H:%M:%S"), "End_Time": end.strftime("%Y-%m-%d %H:%M:%S"),
        "Start_Lat": lat.round(6), "Start_Lng": lng.round(6),
        "End_Lat": nanify(lat + rng.normal(0, 0.01, n), 0.44).round(6), "End_Lng": nanify(lng + rng.normal(0, 0.01, n), 0.44).round(6),
        "Distance(mi)": dist, "Description": [f"Accident on I-{rng.integers(5, 99)} near Exit {rng.integers(1, 300)}." for _ in range(n)],
        "Street": [f"I-{rng.integers(5, 99)} N" for _ in range(n)], "City": [f"City {rng.integers(1, 400)}" for _ in range(n)],
        "County": county, "State": state, "Zipcode": [f"{rng.integers(10000, 99999)}" for _ in range(n)], "Country": "US",
        "Timezone": tz, "Airport_Code": ["K" + "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), 3)) for _ in range(n)],
        "Weather_Timestamp": (start.floor("h")).strftime("%Y-%m-%d %H:%M:%S"),
        "Temperature(F)": nanify(temp, 0.02).round(1), "Wind_Chill(F)": nanify(wchill, 0.26).round(1),
        "Humidity(%)": nanify(hum, 0.02).round(0), "Pressure(in)": nanify(pres, 0.02).round(2),
        "Visibility(mi)": nanify(vis, 0.02).round(1), "Wind_Direction": rng.choice(WIND, size=n),
        "Wind_Speed(mph)": nanify(wind, 0.07).round(1), "Precipitation(in)": nanify(precip, 0.29),
        "Weather_Condition": wcond,
        **{k: v for k, v in poi.items()},
        "Sunrise_Sunset": np.where(night, "Night", "Day"), "Civil_Twilight": np.where(night, "Night", "Day"),
        "Nautical_Twilight": np.where(night, "Night", "Day"), "Astronomical_Twilight": np.where(night, "Night", "Day"),
    })
    for c in ["Weather_Condition", "Wind_Direction"]:
        df.loc[rng.random(n) < 0.02, c] = np.nan
    df.loc[rng.random(n) < 0.003, ["Sunrise_Sunset", "Civil_Twilight", "Nautical_Twilight", "Astronomical_Twilight"]] = np.nan
    df = df[COLUMNS].loc[keep].reset_index(drop=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=50_000, help="rows to generate before year-thinning (~70%% kept)")
    ap.add_argument("--out", default="data/fake_accidents.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = make(a.rows, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} fake rows x {df.shape[1]} columns -> {a.out}")
    print(df["Severity"].value_counts(normalize=True).sort_index().round(3).to_dict())
