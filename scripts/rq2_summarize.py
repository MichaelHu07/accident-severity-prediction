"""Build RQ2 tables + gap chart from results.csv (latest vivian row per name)."""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import matplotlib.pyplot as plt

from pipeline.evaluate import load_results

OUT = Path(__file__).resolve().parents[1] / "results"
FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

NAMES = {
    ("Dummy", "both", "random"): "majority_both_random_multiclass",
    ("Dummy", "both", "temporal"): "majority_both_temporal_multiclass",
    ("Dummy", "both", "state"): "majority_both_state_multiclass",
    ("LR", "both", "random"): "lr_both_random_multiclass",
    ("LR", "both", "temporal"): "lr_both_temporal_multiclass",
    ("LR", "both", "state"): "lr_both_state_multiclass",
    ("RF", "both", "random"): "rf_both_random_multiclass",
    ("RF", "both", "temporal"): "rf_both_temporal_multiclass",
    ("RF", "both", "state"): "rf_both_state_multiclass",
    ("RF", "location", "random"): "rf_location_random_multiclass",
    ("RF", "location", "temporal"): "rf_location_temporal_multiclass",
    ("RF", "location", "state"): "rf_location_state_multiclass",
    ("RF", "weather", "random"): "rf_weather_random_multiclass",
    ("RF", "weather", "temporal"): "rf_weather_temporal_multiclass",
    ("RF", "weather", "state"): "rf_weather_state_multiclass",
}


def main():
    df = load_results()
    v = df.sort_values("timestamp").drop_duplicates("name", keep="last")
    by = {r["name"]: r for _, r in v.iterrows()}

    rows = []
    for (model, fs, split), name in NAMES.items():
        r = by.get(name)
        if r is None:
            rows.append(dict(model=model, feature_set=fs, split=split, name=name,
                             status="MISSING", n_eval="", auprc_high="", lift="",
                             macro_f1="", recall_3="", recall_4="", base_rate=""))
            continue
        rows.append(dict(
            model=model, feature_set=fs, split=split, name=name, status="ok",
            n_eval=int(r["n_eval"]),
            auprc_high=round(float(r["auprc_high"]), 4),
            lift=round(float(r["auprc_high_lift"]), 3),
            macro_f1=round(float(r["macro_f1"]), 4),
            recall_3=round(float(r.get("recall_3", float("nan"))), 4),
            recall_4=round(float(r.get("recall_4", float("nan"))), 4),
            base_rate=round(float(r["base_rate_high"]), 4),
        ))
    out = pd.DataFrame(rows)
    dest = OUT / "rq2_transfer.csv"
    out.to_csv(dest, index=False)
    print("wrote", dest)
    print(out.to_string(index=False))

    # gap chart: RF lift by feature set × split
    rf = out[(out["model"] == "RF") & (out["status"] == "ok")].copy()
    if rf.empty:
        print("no RF rows yet; skip chart")
        return
    splits = ["random", "temporal", "state"]
    fsets = ["location", "weather", "both"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    import numpy as np
    x = np.arange(len(splits))
    w = 0.25
    colors = {"location": "#5B7C99", "weather": "#C45C26", "both": "#2F6B4F"}
    for i, fs in enumerate(fsets):
        ys = []
        for sp in splits:
            hit = rf[(rf["feature_set"] == fs) & (rf["split"] == sp)]
            ys.append(float(hit["lift"].iloc[0]) if len(hit) else float("nan"))
        ax.bar(x + (i - 1) * w, ys, w, label=fs, color=colors[fs])
    ax.axhline(1.0, color="#6B7280", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["random", "temporal\n(2016-19 / 2021-22)", "state\n(unseen NC,VA,MN,OR,TN)"])
    ax.set_ylabel("AUPRC-high lift vs dummy")
    ax.set_title("RQ2: does the forest transfer?")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "rq2_gap_lift.png", dpi=150)
    plt.close(fig)
    print("wrote", FIGS / "rq2_gap_lift.png")


if __name__ == "__main__":
    main()
