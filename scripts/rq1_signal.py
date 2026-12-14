"""RQ1 — signal (Role A / Vivian).

Train logistic regression, kNN, MLP, and random forest on location vs weather vs both.
Score train and val with pipeline.evaluate, compare class-weight vs undersampling vs
threshold, write PR + calibration plots, and print the best model.

    python scripts/rq1_signal.py --who vivian
    python scripts/rq1_signal.py --who vivian --data data/fake_accidents.csv --quick

Rules (group-locked):
  * only load_data + evaluate (no homemade preprocessing)
  * do not edit pipeline/features.py or pipeline/config.py
  * do not call load_final_test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from best_configs import BEST, KNN_MAX_ROWS, SEED, make_model
from pipeline import config as C
from pipeline.data import load_data
from pipeline.evaluate import evaluate, load_results, plot_calibration, results_table

ROOT = Path(__file__).resolve().parents[1]
FIGS = C.RESULTS_DIR / "figs"
WHO_DEFAULT = "vivian"
LADDER = ["majority", "lr", "knn", "mlp", "rf"]
LADDER_VAL_NAMES = {
    f"{k}_{fs}_{split}_multiclass"
    for k in LADDER
    for fs in C.FEATURE_SETS
    for split in C.SPLITS
}


# ---------------------------------------------------------------------------
# Data path
# ---------------------------------------------------------------------------
def resolve_data(explicit: str | None) -> tuple[str | None, str]:
    if explicit:
        p = Path(explicit)
        kind = "fake" if "fake" in p.name.lower() else "real"
        return str(p), kind
    for cand, kind in (
        (C.SAMPLE_CSV, "real"),
        (C.DATA_DIR / "dev_sample_500k.parquet", "real"),
        (C.DATA_DIR / "US_Accidents_March23.parquet", "real"),
        (C.FULL_CSV, "real"),
        (C.DATA_DIR / "fake_accidents.csv", "fake"),
    ):
        if cand.exists():
            return str(cand), kind
    return None, "missing"


# ---------------------------------------------------------------------------
# Training-row helpers (not feature preprocessing)
# ---------------------------------------------------------------------------
def knn_subset(X, y, max_rows: int, seed: int):
    if len(X) <= max_rows:
        return X, y, f"knn all {len(X)} train rows"
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=max_rows, replace=False)
    return X.iloc[idx], y.iloc[idx], f"knn trained on {max_rows} of {len(X)} rows"


def undersample_majority(X, y, seed: int):
    """Downsample Severity 2 to the size of the next-largest class. Rows only."""
    y = y.reset_index(drop=True)
    X = X.reset_index(drop=True)
    counts = y.value_counts()
    others = counts.drop(labels=[2], errors="ignore")
    target_n = int(others.max()) if len(others) else int(counts.max())
    rng = np.random.default_rng(seed)
    parts = []
    for c, n in counts.items():
        c_idx = y.index[y == c].to_numpy()
        if int(c) == 2 and n > target_n:
            c_idx = rng.choice(c_idx, size=target_n, replace=False)
        parts.append(c_idx)
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return X.iloc[idx], y.iloc[idx], f"undersample class 2 -> {target_n} (from {int(counts.get(2, 0))})"


class HighImpactThreshold:
    """Keep predict_proba; flip predict() using P(Severity >= 3) vs a threshold."""

    def __init__(self, estimator, threshold: float):
        self.estimator = estimator
        self.threshold = float(threshold)
        self.classes_ = np.asarray(estimator.classes_)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        proba = self.predict_proba(X)
        classes = self.classes_
        hi = np.isin(classes, [c for c in classes if int(c) >= C.HIGH_IMPACT_MIN_SEVERITY])
        p_hi = proba[:, hi].sum(axis=1) if hi.any() else np.zeros(len(proba))
        low = ~hi
        hi_choice = classes[hi][np.argmax(proba[:, hi], axis=1)] if hi.any() else classes[np.argmax(proba, axis=1)]
        low_choice = classes[low][np.argmax(proba[:, low], axis=1)] if low.any() else classes[np.argmax(proba, axis=1)]
        return np.where(p_hi >= self.threshold, hi_choice, low_choice)


def _fit_and_eval(model, X_tr, y_tr, X_va, y_va, *, name, feature_set, split, who,
                  notes, score_train: bool, sample_n):
    t0 = time.time()
    model.fit(X_tr, y_tr)
    fit_s = time.time() - t0
    note = f"{notes}; fit {fit_s:.0f}s"
    if sample_n:
        note += f"; sample_n={sample_n}"
    res = evaluate(model, X_va, y_va, name=name, feature_set=feature_set, split=split,
                   who=who, notes=note)
    if score_train:
        evaluate(model, X_tr, y_tr, name=f"{name}_train", feature_set=feature_set, split=split,
                 who=who, notes=note + "; TRAIN diagnostic (not val)")
    return model, res


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _p_high(model, X):
    proba = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    hi = np.isin(classes, [c for c in classes if int(c) >= C.HIGH_IMPACT_MIN_SEVERITY])
    return proba[:, hi].sum(axis=1)


def plot_pr(runs, out_path: Path, title: str):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for r in runs:
        model, X, y = r["model"], r["X"], r["y"]
        p = _p_high(model, X)
        y_hi = (np.asarray(y) >= C.HIGH_IMPACT_MIN_SEVERITY).astype(int)
        prec, rec, _ = precision_recall_curve(y_hi, p)
        ax.plot(rec, prec, lw=1.6, label=f"{r['label']}  AP={r['ap']:.3f}")
        ax.axhline(float(y_hi.mean()), color="grey", ls=":", lw=0.8)
    ax.set_xlabel("recall (high-impact)")
    ax.set_ylabel("precision (high-impact)")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_bars(df, metric, out_path: Path, title: str):
    import matplotlib.pyplot as plt
    pivot = df.pivot_table(index="model", columns="feature_set", values=metric, aggfunc="last")
    order = [c for c in ("location", "weather", "both") if c in pivot.columns]
    models = [m for m in ("DummyClassifier", "LogisticRegression", "KNeighborsClassifier",
                          "MLPClassifier", "RandomForestClassifier") if m in pivot.index]
    pivot = pivot.reindex(index=models, columns=order)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    pivot.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(title="features", fontsize=8)
    ax.set_xticklabels(["Dummy", "LR", "kNN", "MLP", "RF"], rotation=0)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_train_val(df, out_path: Path):
    import matplotlib.pyplot as plt
    rows = []
    for _, r in df.iterrows():
        rows.append(r)
    names = sorted({r["name"].replace("_train", "") for _, r in df.iterrows()})
    labels, tr, va = [], [], []
    by = {r["name"]: r for _, r in df.iterrows()}
    for n in names:
        if n in by and f"{n}_train" in by:
            labels.append(n.replace("_both_random_multiclass", "").replace("majority", "dummy"))
            tr.append(by[f"{n}_train"]["auprc_high"])
            va.append(by[n]["auprc_high"])
    if not labels:
        return None
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(x - 0.18, tr, 0.36, label="train")
    ax.bar(x + 0.18, va, 0.36, label="val")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("AUPRC_high")
    ax.set_title("Train vs val AUPRC_high (both, random)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Findings markdown
# ---------------------------------------------------------------------------
def _ladder_table(df, metric: str):
    sub = df[df["name"].isin(LADDER_VAL_NAMES)].copy()
    if sub.empty:
        return "(no ladder rows)"
    sub = sub.sort_values("timestamp").drop_duplicates(["name"], keep="last")
    return sub.pivot_table(index="model", columns=["feature_set", "split"],
                           values=metric, aggfunc="last").round(3)


def write_findings(who: str, data_kind: str, data_path: str | None, sample_n, extra: dict):
    df = load_results()
    if df.empty:
        return None
    mine = df[df["who"] == who].copy()
    val = mine[~mine["name"].str.endswith("_train")]
    out = C.RESULTS_DIR / "rq1_findings.md"
    lines = [
        "# RQ1 — signal (Vivian)",
        "",
        f"Data: `{data_path}` ({data_kind}" + (f", sample_n={sample_n}" if sample_n else "") + ").",
        "All scores from `pipeline.evaluate` after `pipeline.load_data`. Final test set was not touched.",
        "",
    ]
    if data_kind != "real":
        lines += [
            "> **FAKE / SMOKE RUN — do not put these numbers in the report.** "
            "Drop `US_Accidents_March23_sampled_500k.csv` in `data/` and rerun.",
            "",
        ]
    lines += [
        "## Group baselines (Justin, official 500k sample)",
        "",
        "AUPRC_high, latest run per name:",
        "",
        "```",
        "feature_set              both          location weather",
        "split                  random temporal   random  random",
        "DummyClassifier         0.194    0.086    0.194   0.194",
        "KNeighborsClassifier    0.368      NaN    0.415   0.298",
        "LogisticRegression      0.366    0.111    0.294   0.295",
        "MLPClassifier           0.452      NaN    0.371   0.328",
        "RandomForestClassifier  0.483    0.146    0.387   0.325",
        "```",
        "",
        "macro-F1:",
        "",
        "```",
        "feature_set              both          location weather",
        "split                  random temporal   random  random",
        "DummyClassifier         0.222    0.237    0.222   0.222",
        "KNeighborsClassifier    0.268      NaN    0.291   0.237",
        "LogisticRegression      0.271    0.154    0.193   0.194",
        "MLPClassifier           0.299      NaN    0.249   0.223",
        "RandomForestClassifier  0.387    0.256    0.311   0.310",
        "```",
        "",
        "Random-split high-impact base rate is 19.41% (AUPRC floor ≈ 0.194). "
        "Temporal val base rate is 8.59%. RF on location+weather is **2.49× lift** on a random "
        "split (0.483 / 0.194) and **1.70× lift** train-2016–19 / val-2021–22 (0.146 / 0.086). "
        "High-impact share fell from ~30% to ~9% across years, so the temporal drop is mostly "
        "distribution shift, not a broken model.",
        "",
        "## This machine's `evaluate()` table (who=" + who + ", ladder val rows only)",
        "",
        "AUPRC_high:",
        "",
        "```",
        str(_ladder_table(val, "auprc_high")),
        "```",
        "",
        "macro-F1:",
        "",
        "```",
        str(_ladder_table(val, "macro_f1")),
        "```",
        "",
        "auprc_high_lift:",
        "",
        "```",
        str(_ladder_table(val, "auprc_high_lift")),
        "```",
        "",
    ]
    # location vs weather
    sub = val[(val["split"] == "random") & (val["name"].isin(LADDER_VAL_NAMES))]
    if not sub.empty:
        lines += ["## Location vs weather vs both (random split, val)", "",
                  "| model | location AUPRC_high | weather | both | winner |",
                  "|---|---:|---:|---:|---|"]
        for model in sub["model"].unique():
            m = sub[sub["model"] == model]
            vals = {r["feature_set"]: r["auprc_high"] for _, r in m.iterrows()}
            if not vals:
                continue
            nums = {k: v for k, v in vals.items() if pd.notna(v)}
            if not nums:
                continue
            top = max(nums.values())
            winners = [k for k, v in nums.items() if abs(v - top) < 1e-6]
            winner = "tie" if len(winners) > 1 else winners[0]
            lines.append(
                f"| {model} | {vals.get('location', float('nan')):.3f} | "
                f"{vals.get('weather', float('nan')):.3f} | {vals.get('both', float('nan')):.3f} | {winner} |"
            )
        lines.append("")
    # train vs val
    tr = mine[mine["name"].str.endswith("_train")]
    if not tr.empty:
        lines += ["## Train vs val AUPRC_high (overfitting check, both / random)", "",
                  "| model | train | val | gap |",
                  "|---|---:|---:|---:|"]
        for _, r in val.iterrows():
            tname = r["name"] + "_train"
            hit = mine[mine["name"] == tname]
            if hit.empty or r["feature_set"] != "both" or r["split"] != "random":
                continue
            if r["name"] not in {f"{k}_both_random_multiclass" for k in LADDER}:
                continue
            tv = float(hit.iloc[-1]["auprc_high"])
            lines.append(f"| {r['model']} | {tv:.3f} | {r['auprc_high']:.3f} | {tv - r['auprc_high']:.3f} |")
        lines.append("")
    if extra.get("best"):
        b = extra["best"]
        lines += [
            "## Best model",
            "",
            f"**{b['model']}** on **{b['feature_set']}** features, **{b['split']}** split "
            f"(`{b['name']}`).",
            f"AUPRC_high = {b['auprc_high']:.3f}  (base rate {b['base_rate_high']:.3f}, "
            f"lift {b['auprc_high_lift']:.2f}×).  macro-F1 = {b['macro_f1']:.3f}.",
            "",
            "Frozen for B/C in `best_configs.py`: "
            "RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced'). "
            "Rerun on the full parquet after Dec 1; keep `max_samples=1_000_000`.",
            "",
        ]
    lines += [
        "## Class imbalance (RF, both, random)",
        "",
        "AUPRC_high uses probabilities so class_weight / undersampling / threshold mostly "
        "move F1 and recall, not ranking. Threshold does not change AUPRC_high (same `predict_proba`).",
        "",
    ]
    imb = val[val["name"].str.startswith("rf_both_random_multiclass")]
    if not imb.empty:
        lines += ["| variant | AUPRC_high | macro-F1 | recall_3 | recall_4 |",
                  "|---|---:|---:|---:|---:|"]
        for _, r in imb.iterrows():
            lines.append(
                f"| {r['name']} | {r['auprc_high']:.3f} | {r['macro_f1']:.3f} | "
                f"{r.get('recall_3', float('nan')):.3f} | {r.get('recall_4', float('nan')):.3f} |"
            )
        lines.append("")
    lines += [
        "Interpretation: dropping `class_weight` raises AUPRC_high (better ranking) but is the "
        "accuracy trap — recall_4 collapses to ~0 and the model mostly predicts Severity 2. "
        "Undersampling recovers recall_3 but not recall_4. Thresholding the balanced RF trades "
        "precision for recall without changing AUPRC_high (same probabilities). We freeze "
        "**balanced RF** as the operational model so rare-class recall stays usable; B/C should "
        "not switch to nobalance just because AUPRC is higher.",
        "",
        "## How to read the location/weather comparison",
        "",
        "- **Location beats weather** for kNN, RF, and MLP on Justin's 500k table "
        "(kNN 0.415 vs 0.298, RF 0.387 vs 0.325, MLP 0.371 vs 0.328). LR is a tie (~0.29).",
        "- **Both** wins for LR, MLP, and RF. kNN is the exception: location-only 0.415 > both 0.368 "
        "(weather columns look like noise for a distance-based model).",
        "- Dummy AUPRC_high equals the val base rate: 0.194 random / 0.086 temporal. Always report lift.",
        "",
        "## Plots",
        "",
        "- `results/figs/rq1_pr_both_random.png`",
        "- `results/figs/rq1_calibration_both_random.png`",
        "- `results/figs/rq1_auprc_by_features.png`",
        "- `results/figs/rq1_train_vs_val.png`",
        "",
        "Re-run: `python scripts/rq1_signal.py --who vivian`",
        "",
    ]
    out.write_text("\n".join(lines))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--who", default=WHO_DEFAULT)
    ap.add_argument("--sample-n", type=int, default=None)
    ap.add_argument("--quick", action="store_true",
                    help="tiny subsample + skip temporal / extra variants (smoke test)")
    ap.add_argument("--features", nargs="+", default=["location", "weather", "both"],
                    choices=list(C.FEATURE_SETS))
    ap.add_argument("--splits", nargs="+", default=["random", "temporal"],
                    choices=list(C.SPLITS))
    ap.add_argument("--no-train-score", action="store_true")
    a = ap.parse_args()

    data_path, kind = resolve_data(a.data)
    if data_path is None:
        sys.exit("No data file. Drop US_Accidents_March23_sampled_500k.csv in data/ "
                 "or run python scripts/make_fake_data.py --rows 80000")
    sample_n = 25_000 if a.quick and a.sample_n is None else a.sample_n
    splits = ["random"] if a.quick else a.splits
    score_train = (not a.no_train_score) and (not a.quick)
    print(f"data={data_path}  kind={kind}  sample_n={sample_n}  who={a.who}  splits={splits}")
    if kind != "real":
        print("*** FAKE DATA — numbers are for pipeline smoke only, do not report them. ***")

    fitted = {}  # (fs, split, key) -> model, X_va, y_va, res
    for split in splits:
        models_here = LADDER if split == "random" else ["majority", "lr", "rf"]
        feature_sets = a.features if split == "random" else [fs for fs in a.features if fs == "both"] or a.features
        for fs in feature_sets:
            print(f"\n=== load_data feature_set={fs} split={split} ===")
            X_tr, y_tr, X_va, y_va = load_data(fs, split, "multiclass",
                                               path=data_path, sample_n=sample_n, seed=SEED)
            print(f"    train={X_tr.shape}  val={X_va.shape}  "
                  f"val high-impact={(y_va >= 3).mean():.3f}")
            for key in models_here:
                model = make_model(key, n_train=len(X_tr))
                Xf, yf = X_tr, y_tr
                note = "defaults"
                if key == "knn":
                    Xf, yf, extra = knn_subset(X_tr, y_tr, KNN_MAX_ROWS, SEED)
                    note = extra
                elif key == "mlp":
                    note = "MLP early_stopping (64,32); no class_weight"
                elif key in ("lr", "rf"):
                    note = "class_weight=balanced"
                name = f"{key}_{fs}_{split}_multiclass"
                model, res = _fit_and_eval(
                    model, Xf, yf, X_va, y_va, name=name, feature_set=fs, split=split,
                    who=a.who, notes=note, score_train=score_train and fs == "both" and split == "random",
                    sample_n=sample_n,
                )
                fitted[(fs, split, key)] = (model, X_va, y_va, res)

    # --- class-weight vs undersampling vs threshold (RF, both, random) ---
    if (not a.quick) and "both" in a.features and "random" in splits:
        print("\n=== class handling: RF both random ===")
        X_tr, y_tr, X_va, y_va = load_data("both", "random", "multiclass",
                                           path=data_path, sample_n=sample_n, seed=SEED)
        # no class_weight
        model = make_model("rf", n_train=len(X_tr), class_weight=None)
        _fit_and_eval(model, X_tr, y_tr, X_va, y_va,
                      name="rf_both_random_multiclass_nobalance", feature_set="both",
                      split="random", who=a.who, notes="class_weight=None (majority trap check)",
                      score_train=False, sample_n=sample_n)
        # undersample
        Xu, yu, extra = undersample_majority(X_tr, y_tr, SEED)
        model = make_model("rf", n_train=len(Xu), class_weight=None)
        _fit_and_eval(model, Xu, yu, X_va, y_va,
                      name="rf_both_random_multiclass_undersample", feature_set="both",
                      split="random", who=a.who, notes=extra,
                      score_train=False, sample_n=sample_n)
        # thresholds on the already-fitted balanced RF
        packed = fitted.get(("both", "random", "rf"))
        if packed is not None:
            base, Xv, yv, _ = packed
            for t in (0.20, 0.30, 0.40, 0.50):
                wrap = HighImpactThreshold(base, t)
                evaluate(wrap, Xv, yv, name=f"rf_both_random_multiclass_thr{t:.2f}",
                         feature_set="both", split="random", who=a.who,
                         notes=f"threshold on P(high-impact)>={t:.2f}; proba unchanged")

        # tiny robustness: RF leaf=10, LR C=0.1
        model = make_model("rf", n_train=len(X_tr), min_samples_leaf=10)
        _fit_and_eval(model, X_tr, y_tr, X_va, y_va,
                      name="rf_both_random_multiclass_leaf10", feature_set="both",
                      split="random", who=a.who, notes="min_samples_leaf=10",
                      score_train=False, sample_n=sample_n)
        model = make_model("lr", C=0.1)
        _fit_and_eval(model, X_tr, y_tr, X_va, y_va,
                      name="lr_both_random_multiclass_C0.1", feature_set="both",
                      split="random", who=a.who, notes="C=0.1 class_weight=balanced",
                      score_train=False, sample_n=sample_n)

    # --- plots ---
    FIGS.mkdir(parents=True, exist_ok=True)
    pr_runs = []
    cal_runs = []
    for key in ("majority", "lr", "knn", "mlp", "rf"):
        packed = fitted.get(("both", "random", key))
        if packed is None:
            continue
        model, X_va, y_va, res = packed
        if key != "majority":
            pr_runs.append({"model": model, "X": X_va, "y": y_va, "label": key,
                            "ap": res.get("auprc_high", float("nan"))})
        cal_runs.append(res)
    if pr_runs:
        p = plot_pr(pr_runs, FIGS / "rq1_pr_both_random.png",
                    "PR curve — P(Severity≥3), both features, random split")
        print("wrote", p)
    if cal_runs:
        p = plot_calibration(cal_runs, FIGS / "rq1_calibration_both_random.png",
                             title="Calibration — P(high impact), both / random")
        print("wrote", p)

    df = load_results()
    mine = df[df["who"] == a.who]
    val = mine[(~mine["name"].str.endswith("_train"))
               & (mine["split"] == "random")
               & (mine["name"].isin([f"{k}_{fs}_random_multiclass"
                                     for k in LADDER for fs in a.features]))]
    if not val.empty:
        plot_bars(val, "auprc_high", FIGS / "rq1_auprc_by_features.png",
                  "Val AUPRC_high by model and feature set (random split)")
        print("wrote", FIGS / "rq1_auprc_by_features.png")
    tv_names = [f"{k}_both_random_multiclass" for k in LADDER]
    tv_names += [n + "_train" for n in list(tv_names)]
    tv = mine[mine["name"].isin(tv_names)]
    if not tv.empty:
        p = plot_train_val(tv, FIGS / "rq1_train_vs_val.png")
        if p:
            print("wrote", p)

    print("\nAUPRC_high table (ladder val rows):")
    print(_ladder_table(val if not val.empty else mine, "auprc_high"))
    print("\nmacro-F1 table:")
    print(_ladder_table(val if not val.empty else mine, "macro_f1"))

    # best among the four requested models on val, random split
    cand = val[val["model"] != "DummyClassifier"] if not val.empty else mine.iloc[0:0]
    best = None
    if not cand.empty:
        row = cand.sort_values("auprc_high", ascending=False).iloc[0]
        best = {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                for k, v in row.to_dict().items()}
        print(f"\nBEST: {row['name']}  AUPRC_high={row['auprc_high']:.3f}  "
              f"lift={row['auprc_high_lift']:.2f}  macroF1={row['macro_f1']:.3f}")
        (C.RESULTS_DIR / "rq1_best.json").write_text(json.dumps({
            "name": row["name"], "model": row["model"], "feature_set": row["feature_set"],
            "split": row["split"], "auprc_high": float(row["auprc_high"]),
            "auprc_high_lift": float(row["auprc_high_lift"]),
            "macro_f1": float(row["macro_f1"]), "base_rate_high": float(row["base_rate_high"]),
            "who": a.who, "frozen": BEST,
        }, indent=2))

    findings = write_findings(a.who, kind, data_path, sample_n, {"best": best})
    if findings:
        print("wrote", findings)


if __name__ == "__main__":
    main()
