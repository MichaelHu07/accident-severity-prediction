# Predicting traffic-accident severity from report-time location and weather

CS 334 (Machine Learning), Emory University, Fall 2026 — **Justin Han, Vivian Cao, Michael Hu**

How much does the severity of a US traffic accident — its impact on traffic flow, levels 1–4 — depend on
only what is known when the accident is reported: where it is and what the weather is? We train a ladder
of classifiers on 28 location and 10 weather features, exclude every column recorded after the accident
(which leaks the label), and evaluate under three protocols — a random split, a temporal split
(train 2016–2019, validate 2021–2022) and five held-out states — with 10% of the data locked away and
scored once at the end. The metric is AUPRC for high-impact accidents (severity 3–4) read against its
base rate as a lift, not accuracy.

## Dataset

**US Accidents (2016–2023)** by Sobhan Moosavi, Kaggle, licensed CC BY-NC-SA 4.0:

**https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents**

Download `US_Accidents_March23.csv` (7,728,394 rows, ~3 GB) and `US_Accidents_March23_sampled_500k.csv`
(500,000 rows) from that page into `data/`. They are not included in this repository (see `data/README.md`);
`sample.py` recreates the 500k sample from the full file with seed 334.

## Setup

```bash
pip install -r requirements.txt            # numpy, pandas, scipy, scikit-learn
python -m unittest test_project.py         # fast checks, no data needed
```

## Running

```bash
# model ladder (dummy, logistic regression, kNN, MLP, random forest) x (location, weather, both),
# random split of the 500k sample -> outputs/baselines.csv
python run.py --baselines

# frozen random forest on every feature group under the random, temporal and state splits,
# plus grouped permutation importance -> outputs/summary.csv, gains.csv, confusion.csv, random_feature_ranking.csv
python run.py

# the same on the full file (the headline numbers in the report)
python run.py --data data/US_Accidents_March23.csv --out outputs_full
```

Feature policy, encoders and the split rules are in `features.py` and `data.py`; the model configurations
are in `run.py` (`forest()`), and feature groups, ablations and permutation importance in `analysis.py`.
Seed 334 throughout.

## Files

| path | what |
|---|---|
| `features.py` | leak-free feature policy: 28 location + 10 weather features, weather grouping, imputation with missing indicators, one-hot and frequency encoding; encoders fit on training rows only |
| `data.py` | the locked test rows (all of 2023, and GA / OH / AZ / NJ) excluded from every run; random, temporal and state splits |
| `run.py` | model ladder, evaluation (AUPRC-high, lift, macro-F1, per-class recall, confusion matrices) and the feature-group experiments |
| `analysis.py` | feature groups, ablation variants (with / without precipitation and weather condition), grouped permutation importance |
| `sample.py` | recreates the 500k development sample from the Kaggle file |
| `test_project.py` | unit tests for the split rules and the reported tables |
| `results/rq1_main_results.csv` | model ladder on the 500k sample, random and temporal splits, all metrics (report Table 3, Figures 1–2) |
| `results/summary.csv`, `results/confusion.csv` | frozen forest by feature group and split on the 500k sample (report Table 6) |
| `results/gains.csv` | what adding weather / road context / precipitation changes, per split |
| `results/random_feature_ranking.csv` | grouped permutation importance on the random split (report Figure 3) |
| `results/locked_test_500k.csv` | the locked test set, scored once with the frozen configurations (report Table 7) |
| `figures/` | Figure 1 (AUPRC-high by model and feature set) and Figure 2 (precision–recall curves) |
| `archive/original_pipeline/` | the shared pipeline package the team started from (Nov 2026): `pipeline/` (config, features, data, evaluate), `scripts/run_baselines.py`, `scripts/score_final_test.py`. The top-level files above are the consolidated version used for the final runs |
| `data/` | dataset download instructions (the CSVs themselves are git-ignored) |

## Report

The final report (PDF) will be added under `report/` on submission.
