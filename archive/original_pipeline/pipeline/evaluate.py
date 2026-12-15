"""
One scoring function for every experiment, so results are comparable.

    from pipeline.evaluate import evaluate
    res = evaluate(model, X_va, y_va, name="rf_both_random", feature_set="both", split="random", who="justin")

What it computes (multiclass or binary, figured out from y):
  accuracy, balanced accuracy, macro-F1, weighted-F1
  per-class precision / recall / F1 (classes 1-4, or 0/1)
  AUPRC  - binary: average precision of class 1
           multiclass: macro one-vs-rest average precision over the 4 classes
  AUPRC_high - average precision for the "high impact" event (Severity >= 3), using
               P(3)+P(4) in multiclass; identical to AUPRC in binary.  <- headline rare-event metric
  AUROC (macro OVR), Brier score of the high-impact probability
  calibration curve (10 bins) of the high-impact probability
  confusion matrix

Every call appends one flat row to results/results.csv and writes the curve/matrix
to results/runs/<name>.json so plots can be regenerated later.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from . import config as C

RESULT_COLUMNS = [
    "timestamp", "who", "name", "model", "feature_set", "split", "target", "n_eval",
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
    "auprc", "auprc_high", "base_rate_high", "auprc_high_lift", "auroc", "brier_high",
    "precision_0", "recall_0", "f1_0",
    "precision_1", "recall_1", "f1_1", "precision_2", "recall_2", "f1_2",
    "precision_3", "recall_3", "f1_3", "precision_4", "recall_4", "f1_4",
    "notes",
]


def _high_impact_proba(model, proba: np.ndarray, binary: bool) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if binary:
        return proba[:, list(classes).index(1)]
    hi = np.isin(classes, [c for c in classes if int(c) >= C.HIGH_IMPACT_MIN_SEVERITY])
    return proba[:, hi].sum(axis=1)


def evaluate(model, X, y, name: str, feature_set: str = "", split: str = "", who: str = "",
             notes: str = "", results_path: str | Path | None = None, save: bool = True,
             verbose: bool = True) -> dict:
    """Score a FITTED model on (X, y). Returns a dict; appends a row to results.csv if save=True."""
    y = np.asarray(y).astype(int)
    classes_present = np.unique(y)
    binary = set(classes_present).issubset({0, 1})
    labels = [0, 1] if binary else [1, 2, 3, 4]

    y_pred = np.asarray(model.predict(X)).astype(int)
    proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None

    res = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "who": who or os.environ.get("USER", ""),
        "name": name,
        "model": type(model).__name__,
        "feature_set": feature_set,
        "split": split,
        "target": "binary" if binary else "multiclass",
        "n_eval": int(len(y)),
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y, y_pred, average="weighted", labels=labels, zero_division=0),
        "notes": notes,
    }

    # Per-class columns are keyed by the LABEL VALUE:
    #   multiclass -> _1.._4 are Severity levels (_0 is NaN)
    #   binary     -> _0 = low impact, _1 = high impact (_2.._4 are NaN)
    p, r, f, _ = precision_recall_fscore_support(y, y_pred, labels=labels, zero_division=0)
    for lab, pi, ri, fi in zip(labels, p, r, f):
        res[f"precision_{lab}"] = pi
        res[f"recall_{lab}"] = ri
        res[f"f1_{lab}"] = fi

    y_hi = (y >= C.HIGH_IMPACT_MIN_SEVERITY).astype(int) if not binary else y
    res.update({"auprc": np.nan, "auprc_high": np.nan, "auroc": np.nan, "brier_high": np.nan,
                # share of high-impact rows in THIS evaluation set = the floor of AUPRC_high.
                # It differs a lot between splits (e.g. ~30% in 2016-19 vs ~9% in 2021-22),
                # so always read auprc_high next to it; auprc_high_lift = auprc_high / base_rate_high.
                "base_rate_high": float(y_hi.mean()), "auprc_high_lift": np.nan,
                "calibration": None, "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
                "labels": labels})

    if proba is not None:
        p_hi = _high_impact_proba(model, proba, binary)
        res["auprc_high"] = average_precision_score(y_hi, p_hi) if y_hi.min() != y_hi.max() else np.nan
        if res["base_rate_high"] > 0:
            res["auprc_high_lift"] = res["auprc_high"] / res["base_rate_high"]
        res["brier_high"] = brier_score_loss(y_hi, p_hi)
        try:
            if binary:
                res["auprc"] = res["auprc_high"]
                res["auroc"] = roc_auc_score(y_hi, p_hi)
            else:
                Yb = label_binarize(y, classes=list(model.classes_))
                res["auprc"] = average_precision_score(Yb, proba, average="macro")
                res["auroc"] = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(model.classes_))
        except ValueError:
            pass  # a class missing from y (e.g. tiny subsample) -> leave NaN
        try:
            frac_pos, mean_pred = calibration_curve(y_hi, p_hi, n_bins=10, strategy="uniform")
            res["calibration"] = {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()}
        except ValueError:
            pass

    if save:
        _append_row(res, results_path)
        _save_run(res)
    if verbose:
        hi = (f"recall_1={res.get('recall_1', float('nan')):.3f}" if binary else
              f"recall_3={res.get('recall_3', float('nan')):.3f}  recall_4={res.get('recall_4', float('nan')):.3f}")
        print(f"[{res['name']}] macroF1={res['macro_f1']:.3f}  AUPRC_high={res['auprc_high']:.3f} "
              f"(base {res['base_rate_high']:.3f}, lift {res['auprc_high_lift']:.2f})  "
              f"{hi}  acc={res['accuracy']:.3f}  (n={res['n_eval']})")
    return res


def _migrate_results(path: Path) -> None:
    """Rewrite results.csv so its header matches RESULT_COLUMNS. Handles files written by an
    older version of this module (fewer columns) and files where old and new rows are mixed.
    Rows are matched by their own header when they have the old width, by the current
    columns when they have the current width; anything else is dropped."""
    import csv
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    header, body = rows[0], rows[1:]
    if header == RESULT_COLUMNS:
        return
    out = []
    for r in body:
        if len(r) == len(header):
            d = dict(zip(header, r))
        elif len(r) == len(RESULT_COLUMNS):
            d = dict(zip(RESULT_COLUMNS, r))
        else:
            continue
        out.append([d.get(c, "") for c in RESULT_COLUMNS])
    backup = path.with_suffix(".csv.bak")
    path.replace(backup)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(RESULT_COLUMNS)
        w.writerows(out)
    print(f"[evaluate] results.csv migrated to the current schema ({len(out)} rows kept; old file -> {backup.name})")


def _append_row(res: dict, results_path=None):
    path = Path(results_path) if results_path else C.RESULTS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _migrate_results(path)
    row = {k: res.get(k, np.nan) for k in RESULT_COLUMNS}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def _save_run(res: dict):
    run_dir = C.RESULTS_DIR / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in res["name"])
    keep = {k: v for k, v in res.items()}
    with open(run_dir / f"{safe}.json", "w") as f:
        json.dump(keep, f, indent=1, default=float)


def load_results(results_path=None) -> pd.DataFrame:
    path = Path(results_path) if results_path else C.RESULTS_CSV
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    _migrate_results(path)
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Small plotting helpers (matplotlib only). Each saves a PNG and returns the path.
# ---------------------------------------------------------------------------
def plot_calibration(runs: list[dict], out_path: str | Path, title: str = "Calibration (P(high impact))"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect")
    for r in runs:
        cal = r.get("calibration")
        if cal:
            ax.plot(cal["mean_predicted"], cal["fraction_positive"], marker="o", lw=1.5, label=r["name"])
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed fraction high-impact")
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def plot_confusion(res: dict, out_path: str | Path, normalize: bool = True):
    import matplotlib.pyplot as plt
    cm = np.asarray(res["confusion_matrix"], dtype=float)
    if normalize:
        cm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    labels = res["labels"]
    fig, ax = plt.subplots(figsize=(4, 3.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(res["name"], fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}",
                    ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def results_table(metric: str = "auprc_high", results_path=None) -> pd.DataFrame:
    """Pivot: rows = model, columns = (feature_set, split), values = metric (latest run wins).
    metric: any numeric column of results.csv, e.g. "auprc_high", "macro_f1", "recall_4"."""
    df = load_results(results_path)
    if df.empty:
        return df
    df = df.sort_values("timestamp").drop_duplicates(["name"], keep="last")
    return df.pivot_table(index="model", columns=["feature_set", "split"], values=metric, aggfunc="last").round(3)
