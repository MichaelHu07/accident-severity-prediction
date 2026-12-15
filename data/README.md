# Data

The dataset is **US Accidents (2016–2023)** by Sobhan Moosavi, hosted on Kaggle under CC BY-NC-SA 4.0:

https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents

Download it from that page (a free Kaggle account is required) and place the files here:

| file | rows | used for |
|---|---|---|
| `US_Accidents_March23_sampled_500k.csv` | 500,000 | model selection, kNN / MLP, class-imbalance sweep, feature-group ablation, locked test |
| `US_Accidents_March23.csv` | 7,728,394 | headline dummy / logistic regression / random forest numbers and the transfer experiments |

The 500k sample can also be recreated from the full file with `python sample.py data/US_Accidents_March23.csv`
(seed 334, same rows as the Kaggle sample).

The CSVs are listed in `.gitignore` and are not part of this repository.
