# RQ1 — signal (Vivian)

Data: `data/dev_sample_500k.parquet` — 500k-row draw (`random_state=334`) from the full 7,728,394-row parquet. Same recipe as the official Kaggle 500k sample, not the identical rows, so `describe_data` counts differ by ~0.2%. All scores from `pipeline.evaluate` after `pipeline.load_data`. Final test set was not touched. Full file is ready at `data/US_Accidents_March23.parquet` for the Dec 1+ overnight rerun; do not score it until configs are frozen.

## Group baselines (Justin, official 500k sample)

AUPRC_high, latest run per name:

```
feature_set              both          location weather
split                  random temporal   random  random
DummyClassifier         0.194    0.086    0.194   0.194
KNeighborsClassifier    0.368      NaN    0.415   0.298
LogisticRegression      0.366    0.111    0.294   0.295
MLPClassifier           0.452      NaN    0.371   0.328
RandomForestClassifier  0.483    0.146    0.387   0.325
```

macro-F1:

```
feature_set              both          location weather
split                  random temporal   random  random
DummyClassifier         0.222    0.237    0.222   0.222
KNeighborsClassifier    0.268      NaN    0.291   0.237
LogisticRegression      0.271    0.154    0.193   0.194
MLPClassifier           0.299      NaN    0.249   0.223
RandomForestClassifier  0.387    0.256    0.311   0.310
```

Random-split high-impact base rate is 19.41% (AUPRC floor ≈ 0.194). Temporal val base rate is 8.59%. RF on location+weather is **2.49× lift** on a random split (0.483 / 0.194) and **1.70× lift** train-2016–19 / val-2021–22 (0.146 / 0.086). High-impact share fell from ~30% to ~9% across years, so the temporal drop is mostly distribution shift, not a broken model.

## This machine's `evaluate()` table (who=vivian, ladder val rows only)

AUPRC_high:

```
feature_set              both          location weather
split                  random temporal   random  random
model                                                  
DummyClassifier         0.195    0.087    0.195   0.195
KNeighborsClassifier    0.372      NaN    0.414   0.298
LogisticRegression      0.369    0.109    0.291   0.300
MLPClassifier           0.451      NaN    0.380   0.331
RandomForestClassifier  0.483    0.148    0.389   0.326
```

macro-F1:

```
feature_set              both          location weather
split                  random temporal   random  random
model                                                  
DummyClassifier         0.222    0.237    0.222   0.222
KNeighborsClassifier    0.273      NaN    0.291   0.236
LogisticRegression      0.274    0.198    0.198   0.192
MLPClassifier           0.292      NaN    0.242   0.227
RandomForestClassifier  0.390    0.255    0.319   0.315
```

auprc_high_lift:

```
feature_set              both          location weather
split                  random temporal   random  random
model                                                  
DummyClassifier         1.000    1.000    1.000   1.000
KNeighborsClassifier    1.907      NaN    2.125   1.530
LogisticRegression      1.891    1.260    1.496   1.539
MLPClassifier           2.315      NaN    1.951   1.697
RandomForestClassifier  2.480    1.713    1.997   1.675
```

## Location vs weather vs both (random split, val)

| model | location AUPRC_high | weather | both | winner |
|---|---:|---:|---:|---|
| DummyClassifier | 0.195 | 0.195 | 0.195 | tie |
| LogisticRegression | 0.291 | 0.300 | 0.369 | both |
| KNeighborsClassifier | 0.414 | 0.298 | 0.372 | location |
| MLPClassifier | 0.380 | 0.331 | 0.451 | both |
| RandomForestClassifier | 0.389 | 0.326 | 0.483 | both |

## Train vs val AUPRC_high (overfitting check, both / random)

| model | train | val | gap |
|---|---:|---:|---:|
| DummyClassifier | 0.195 | 0.195 | -0.000 |
| LogisticRegression | 0.366 | 0.369 | -0.002 |
| KNeighborsClassifier | 0.452 | 0.372 | 0.081 |
| MLPClassifier | 0.468 | 0.451 | 0.017 |
| RandomForestClassifier | 0.645 | 0.483 | 0.162 |

## Best model

**RandomForestClassifier** on **both** features, **random** split (`rf_both_random_multiclass`).
AUPRC_high = 0.483  (base rate 0.195, lift 2.48×).  macro-F1 = 0.390.

Frozen for B/C in `best_configs.py`: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced'). Rerun on the full parquet after Dec 1; keep `max_samples=1_000_000`.

## Class imbalance (RF, both, random)

AUPRC_high uses probabilities so class_weight / undersampling / threshold mostly move F1 and recall, not ranking. Threshold does not change AUPRC_high (same `predict_proba`).

| variant | AUPRC_high | macro-F1 | recall_3 | recall_4 |
|---|---:|---:|---:|---:|
| rf_both_random_multiclass | 0.483 | 0.390 | 0.654 | 0.515 |
| rf_both_random_multiclass_nobalance | 0.541 | 0.316 | 0.250 | 0.002 |
| rf_both_random_multiclass_undersample | 0.519 | 0.363 | 0.740 | 0.071 |
| rf_both_random_multiclass_thr0.20 | 0.483 | 0.207 | 0.869 | 0.614 |
| rf_both_random_multiclass_thr0.30 | 0.483 | 0.268 | 0.834 | 0.603 |
| rf_both_random_multiclass_thr0.40 | 0.483 | 0.330 | 0.763 | 0.586 |
| rf_both_random_multiclass_thr0.50 | 0.483 | 0.371 | 0.678 | 0.547 |
| rf_both_random_multiclass_leaf10 | 0.463 | 0.362 | 0.634 | 0.567 |

Interpretation: dropping `class_weight` raises AUPRC_high (better ranking) but is the accuracy trap — recall_4 collapses to ~0 and the model mostly predicts Severity 2. Undersampling recovers recall_3 but not recall_4. Thresholding the balanced RF trades precision for recall without changing AUPRC_high (same probabilities). We freeze **balanced RF** as the operational model so rare-class recall stays usable; B/C should not switch to nobalance just because AUPRC is higher.

## How to read the location/weather comparison

- **Location beats weather** for kNN, RF, and MLP on Justin's 500k table (kNN 0.415 vs 0.298, RF 0.387 vs 0.325, MLP 0.371 vs 0.328). LR is a tie (~0.29).
- **Both** wins for LR, MLP, and RF. kNN is the exception: location-only 0.415 > both 0.368 (weather columns look like noise for a distance-based model).
- Dummy AUPRC_high equals the val base rate: 0.194 random / 0.086 temporal. Always report lift.

## Plots

- `results/figs/rq1_pr_both_random.png`
- `results/figs/rq1_calibration_both_random.png`
- `results/figs/rq1_auprc_by_features.png`
- `results/figs/rq1_train_vs_val.png`

Re-run: `python scripts/rq1_signal.py --who vivian`
