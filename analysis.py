"""Feature comparisons and grouped permutation importance for the random forest."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from data import SEED
from features import ALL_COLS, LOCATION_COLS, POI_FLAGS, WEATHER_COLS


def feature_groups(columns):
    """Keep dummy variables and missing indicators with their original feature."""
    groups = {}
    for column in columns:
        name = column.removeprefix("missingindicator_")
        feature = next(f for f in ALL_COLS if name == f or name.startswith(f + "_"))
        groups.setdefault(feature, []).append(column)
    return groups


def variants(columns, groups):
    geography = set(LOCATION_COLS) - set(POI_FLAGS)
    available = set(groups)
    choices = {
        "both": available,
        "location": set(LOCATION_COLS),
        "weather": set(WEATHER_COLS),
        "geography": geography,
        "road_context": set(POI_FLAGS),
        "without_precip_amount": available - {"Precipitation_in"},
        "without_condition": available - {"Weather_Group"},
        "without_condition_or_precip": available - {"Weather_Group", "Precipitation_in"},
    }
    for name, features in choices.items():
        # Keep the original column order so the seeded forest samples the same inputs.
        selected = {col for f, cols in groups.items() if f in features for col in cols}
        yield name, [col for col in columns if col in selected]


def rank_features(model, train, target, val, truth, groups, repeats):
    # Binary L1 coefficients describe high-impact risk. Scale using training rows only.
    scaled = StandardScaler().fit_transform(train)
    lr = LogisticRegression(
        solver="liblinear", l1_ratio=1.0, class_weight="balanced", C=0.01,
        tol=0.001, random_state=SEED, max_iter=2000,
    )
    lr.fit(scaled, target >= 3)
    if lr.n_iter_.max() >= lr.max_iter:
        raise RuntimeError("L1 fit did not converge. Increase max_iter before reporting.")
    coef = pd.Series(lr.coef_[0], index=train.columns)
    sample = val.sample(n=min(10000, len(val)), random_state=SEED)
    actual = truth.loc[sample.index] >= 3
    high = model.classes_ >= 3

    def score(frame):
        return average_precision_score(actual, model.predict_proba(frame)[:, high].sum(axis=1))

    baseline = score(sample)
    rng = np.random.default_rng(SEED)
    rows = []
    shuffled = sample.copy()
    for feature, cols in groups.items():
        drops = []
        values = sample[cols].to_numpy()
        for _ in range(repeats):
            shuffled[cols] = values[rng.permutation(len(sample))]
            drops.append(baseline - score(shuffled))
        shuffled[cols] = values
        rows.append(dict(feature=feature, n=len(sample), repeats=repeats,
                         mean_ap_drop=np.mean(drops), sd_ap_drop=np.std(drops),
                         max_abs_standardized_l1=coef[cols].abs().max()))
    return pd.DataFrame(rows).sort_values("mean_ap_drop", ascending=False)
