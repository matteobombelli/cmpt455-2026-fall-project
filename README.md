# Preempting Hard Drive Failures

CMPT 455/459 Data Mining, Fall 2026.
Predicting hard drive failures within 3, 7 and 30 days from Backblaze Drive Stats SMART telemetry.

## Data

Backblaze Drive Stats, Q1 and Q2 2026:
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The raw data is not stored in this repository. `EDA_Preprocessing.ipynb` downloads it to `data/raw/` and writes the prepared files to `data/`.

## How to run

The notebooks are in `notebooks/`. They run in Google Colab or Kaggle, or locally from the `notebooks/` folder. Each notebook installs its packages in its first cell. For a local setup, `pip install -r requirements.txt` installs them all.

| Notebook | Contents |
|---|---|
| `EDA_Preprocessing.ipynb` | Data download, EDA, labels, train/test split and preprocessing |
| `Feature_Engineering.ipynb` | Rolling features over the past 7 and 30 days |
| `Clustering_Outliers.ipynb` | K-Means clustering and k-NN distance outlier detection |
| `Classification_Tuning.ipynb` | XGBoost: cross-validation, hyperparameter tuning and feature selection |

Run them in this order. The last three can also be opened on their own: if the data files are missing, their setup cell runs the earlier notebooks first, which includes the download of the raw data. `helpers.py` holds the code they share.

## Team

- Matteo Bombelli
- Huang Pan
- Mujtaba Fatah Mohammed
