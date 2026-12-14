> Michael's analysis entrypoints (`analysis.py`, `run.py`, `data.py`, `features.py`) stay at repo root. This README documents the shared `pipeline/` + `scripts/` used for RQ1/RQ2.

# CS 334 project — shared pipeline

Predicting traffic-accident severity (impact on traffic flow, 1–4) from **report-time location and weather**
on the US Accidents (2016–2023) dataset. This repo is the code **all three of us** use to load data,
split it, and score models, so every result is comparable.

```python
from pipeline import load_data, evaluate
from sklearn.ensemble import RandomForestClassifier

X_tr, y_tr, X_va, y_va = load_data(feature_set="weather", split="temporal")
model = RandomForestClassifier(class_weight="balanced", n_jobs=-1).fit(X_tr, y_tr)
evaluate(model, X_va, y_va, name="rf_weather_temporal", feature_set="weather", split="temporal", who="justin")
```

That is one experiment. It prints the headline metrics and appends a row to `results/results.csv`.

---

## 1. Setup (10 minutes)

```bash
git clone <repo>  &&  cd accident_severity_pipeline
pip install -r requirements.txt
```

Download from Kaggle (https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) into `data/`:

| file | rows | use |
|---|---|---|
| `US_Accidents_March23_sampled_500k.csv` | 500k | **all development** (loads in ~5 s) |
| `US_Accidents_March23.csv` | 7.7M, 3 GB | final runs only — convert once with `python scripts/cache_parquet.py`, then pass `path='data/US_Accidents_March23.parquet'` (see §6) |

Smoke test before/without the download:

```bash
python scripts/make_fake_data.py --rows 80000          # fake CSV with the real 46 columns (never report its numbers)
python scripts/describe_data.py --data data/fake_accidents.csv
python scripts/run_baselines.py --data data/fake_accidents.csv --features location weather both
```

With the real sample downloaded, drop the `--data` flag (default = the 500k file).

---

## 2. The rules (agreed, do not change without telling the group)

1. **Features = location + weather only.** The policy lives in `pipeline/features.py`:
   - **Leakage, never used:** `End_Time`, `End_Lat/Lng`, `Distance(mi)`, `Description`, `Source`, `Weather_Timestamp`.
   - **Clock-time excluded by design:** `Start_Time` (only used to derive `Year` for splits), twilight columns.
   - **Dropped (ids / too sparse):** `ID`, `Street`, `City`, `Zipcode`, `Country`, `Airport_Code`.
   - **Location (28):** `Start_Lat`, `Start_Lng`, `State`, `Timezone`, `County`, `Grid_Cell` (0.5° lat/lng cell), + 13 road flags
     (`Amenity, Bump, Crossing, Give_Way, Junction, No_Exit, Railway, Roundabout, Station, Stop, Traffic_Calming, Traffic_Signal, Turning_Loop`).
   - **Weather (10):** `Temperature_F, Wind_Chill_F, Humidity_pct, Pressure_in, Visibility_mi, Wind_Speed_mph, Precipitation_in`
     (each with a `_missing` indicator), `Weather_Group` (8 groups from ~140 raw strings), `Wind_Dir_Group` (8 compass + Calm/Variable), `Sunrise_Sunset`.
2. **Everything is fit on training rows only** (imputation medians, scalers, one-hot vocabularies, frequency maps). `load_data` does this for you.
3. **The final test set is locked.** `Year == 2023` **or** `State ∈ {GA, OH, AZ, NJ}` never appears in anything `load_data` returns.
   `load_final_test()` refuses to run unless you pass `unlock=True` **and** set `FINAL_TEST_UNLOCKED=1`. We do that once, on **Dec 9**.
4. **Score with `evaluate()`**, nothing else, so every row in `results.csv` means the same thing.

---

## 3. API

### `load_data(feature_set, split, target="multiclass", path=None, sample_n=None, drop_region_ids=None, return_meta=False, return_preprocessor=False)`

| arg | values | meaning |
|---|---|---|
| `feature_set` | `"location"`, `"weather"`, `"both"` | which columns |
| `split` | `"random"` | stratified 80/20 of the development pool |
|  | `"temporal"` | train **2016–2019**, validate **2021–2022** (2020 skipped) |
|  | `"state"` | train on pool states, validate on **NC, VA, MN, OR, TN**; `State/County/Grid_Cell` dropped automatically |
| `target` | `"multiclass"` (1–4) or `"binary"` (1 if Severity ≥ 3) | |
| `sample_n` | e.g. `100_000` | random subsample for quick iteration |
| `return_meta` | `True` | also returns `meta_train, meta_val` (`ID, Source, Year, State, Severity`) aligned with X — for per-state / per-source analysis |

Returns pandas DataFrames (float32, readable column names like `State_CA`, `Weather_Group_Rain`, `Precipitation_in_missing`) and int Series.

### `evaluate(model, X, y, name, feature_set, split, who, notes="", save=True)`

Computes accuracy, balanced accuracy, **macro-F1**, weighted-F1, per-class precision/recall/F1, **AUPRC** (macro one-vs-rest),
**AUPRC_high** (average precision for P(Severity ≥ 3) — our headline rare-event metric), **base_rate_high** (share of high-impact rows in the
evaluation set = AUPRC's floor; ~30% in 2016–19 but ~9% in 2021–22, so always read AUPRC next to it) and **auprc_high_lift** (AUPRC ÷ base rate), AUROC, Brier score,
a 10-bin calibration curve, and the confusion matrix. Appends one row to `results/results.csv` and the full result
(curve, matrix) to `results/runs/<name>.json`.

Per-class columns are keyed by label value: multiclass → `recall_1..recall_4`; binary → `recall_0` (low) / `recall_1` (high).

Helpers: `results_table(metric="auprc_high")` pivots the CSV (model × feature set × split); `plot_calibration([res, ...], path)`;
`plot_confusion(res, path)`; `load_results()`.

### `load_final_test(feature_set, kind, target, unlock=False)` — **Dec 9 only**

`kind="temporal"` → train on the whole development pool, test on 2023 rows of non-test states.
`kind="state"` → train on the pool without region ids, test on GA/OH/AZ/NJ rows ≤ 2022.

---

## 4. Naming convention for `name`

`<model>_<feature_set>_<split>_<target>[_<variant>]`, e.g. `rf_both_temporal_multiclass`, `lr_weather_random_binary_l1`.
`results_table()` keeps the **latest** row per name, so re-running a name overwrites it in the pivot (history stays in the CSV).

---

## 5. Who owns what

| | Days 1–3 (pipeline) | Days 4–17 | Days 18–21 |
|---|---|---|---|
| **A** | `evaluate.py` review | **RQ1 — signal:** model ladder (LR, RF, kNN, NN), location vs. weather vs. both, class-weight vs. undersampling vs. threshold; main results table, PR + calibration curves | merge the report |
| **B** | `data.py` review | **RQ2 — transfer:** best configs under random vs. temporal vs. state; gap chart; per-state analysis via `return_meta`; optional "which Source reported it" audit | build the deck |
| **C** | `features.py` review | **RQ3 — features:** permutation importance, L1 path, mutual information; interaction features (precip × night…); the precipitation / "Weather Paradox" test; related-work section | fact-check every number |

Checkpoints: results on the 500k sample by **Dec 1** → full-data runs by **Dec 5** → test set unlocked **Dec 9**.
A publishes a `best_configs.py` (hyperparameters per model) by Dec 1 so B and C can rerun with tuned models.

---

## 6. Running the full 7.7M-row file

Develop on the 500k sample. Use the full file for the final numbers (Dec 2–5), ideally as one overnight run.

```bash
python scripts/cache_parquet.py                 # once: 3 GB CSV -> ~400 MB parquet, streams, 3-6 min
python scripts/describe_data.py --data data/US_Accidents_March23.parquet
python scripts/run_baselines.py --data data/US_Accidents_March23.parquet \
       --features location weather both --split random --models majority lr rf lgbm --who <you>
```

Rough cost on an 8-core laptop, 16 GB RAM, `both` features (5.5M training rows):

| step | time | RAM | notes |
|---|---|---|---|
| parquet conversion | 3–6 min | < 3 GB | once |
| `load_data` (any split) | 1–2 min | 4–6 GB peak | X is float32; ~2 GB resident |
| majority / logistic regression | seconds / 3–10 min | +1 GB | |
| LightGBM | 3–8 min | +1 GB | best speed/quality; needs `brew install libomp` on macOS |
| random forest (200 trees, `max_samples=1M`) | 20–40 min | +2–3 GB | **never remove the cap** on the full file |
| kNN | ~5 min | small | trains on 100k rows (capped), predicts on all val rows |
| MLP | 30–90 min | +1 GB | run last, or overnight |

If you have 8 GB RAM: pass `--sample-n 2000000` (a random 2M rows) and say so in the report. Close the browser.
Check your RAM with `sysctl -n hw.memsize | awk '{print $1/1073741824 " GB"}'` (Mac) or `free -g` (Linux).

## 7. Gotchas

- Random forest / LightGBM on the full 7.7M rows take a while; iterate on the 500k sample (`sample_n` for even faster) and scale at the end.
- kNN: train on ≤ 100k rows (`run_baselines.py` does this) — it is instance-based and will not scale.
- Without `class_weight="balanced"` most models predict Severity 2 for everything (≈80% accuracy, ~0 recall on 3/4). That *is* the accuracy trap; keep the majority baseline row in every table.
- Feature names are stable across splits except for the region-id columns, which exist only when `drop_region_ids=False`.
- To add a feature or change a grouping: edit `features.py`, tell the group, and rerun — do not hack it in a notebook.
