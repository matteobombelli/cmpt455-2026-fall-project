# Preempting Hard Drive Failures

CMPT 455/459 Data Mining, Fall 2026.
Predicting hard drive failures within 3, 7 and 30 days from Backblaze Drive Stats SMART telemetry.

## Data

Backblaze Drive Stats, Q1 and Q2 2026:
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The raw data is not stored in this repository. `EDA_Preprocessing.ipynb` downloads it to `data/raw/` and writes the prepared files to `data/`.

## How to run

The notebooks are in `notebooks/`. They run in Google Colab or Kaggle, or locally from the `notebooks/` folder. Each notebook installs its packages in its first code cell. For a local setup, `pip install -r requirements.txt` installs them all.

Run `EDA_Preprocessing.ipynb` first, then `Feature_Engineering.ipynb`. The other notebooks can then be run in any order.

| Notebook | Contents | Member |
|---|---|---|
| `EDA_Preprocessing.ipynb` | Data download, EDA, labels, train/test split and preprocessing | All |
| `Feature_Engineering.ipynb` | Rolling features over the past 7 and 30 days | Matteo |
| `KMeans_kNNDistance.ipynb` | K-Means clustering and k-NN distance outlier detection | Matteo |
| `XGBoost_Classification_Tuning.ipynb` | XGBoost: cross-validation, hyperparameter tuning and feature selection | Matteo |
| `DBSCAN.ipynb` | DBSCAN clustering | Huang |
| `LOF.ipynb` | Local Outlier Factor outlier detection | Huang |
| `LogisticRegression_Tuning.ipynb` | Logistic Regression: classification and hyperparameter tuning | Huang |
| `04_muji_rf_hierarchical_elliptic.ipynb` | Random Forest (tuning and feature selection), hierarchical clustering and Elliptic Envelope | Mujtaba |

`helpers.py` holds the shared code for loading the data, cross-validation, metrics and plots.

### Opening a notebook on its own

Every notebook except `EDA_Preprocessing.ipynb` and `04_muji_rf_hierarchical_elliptic.ipynb` starts with a setup cell. On Colab or Kaggle, this cell fetches the repository. If the data files are missing, it runs the earlier notebooks first, which includes the download of the raw data. Each of these notebooks can therefore be opened and run on its own.

### `04_muji_rf_hierarchical_elliptic.ipynb`

This notebook reads `train_encoded.parquet` and `test_encoded.parquet`, which `EDA_Preprocessing.ipynb` writes, so run that notebook on the same machine first. It takes about 26 minutes on an 11-core laptop and about an hour on Colab, and saves its final numbers to `results/muji_results.json`.

Colab runs notebooks from `/content`, so `../data` resolves to `/data`. Each Colab notebook gets its own machine, so the encoded files are passed to this notebook through Google Drive:

1. Open `EDA_Preprocessing.ipynb` in Colab (File → Open notebook → GitHub, then paste this repository's URL) and run all cells. Then save the two shared files to your Drive:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !mkdir -p /content/drive/MyDrive/cmpt459 && cp /data/*_encoded.parquet /content/drive/MyDrive/cmpt459/
   ```
2. Open `04_muji_rf_hierarchical_elliptic.ipynb` in Colab and, before running it, add a cell at the top that copies the files back:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !mkdir -p /data && cp /content/drive/MyDrive/cmpt459/*_encoded.parquet /data/
   ```
   Then run all cells. In Colab, the notebook saves its results to `/results/muji_results.json`.

### Other notebooks

`notebooks/01_load_and_sample.ipynb` and `notebooks/03_Preprocessing.ipynb` were used while building `EDA_Preprocessing.ipynb` and are not needed to reproduce the results.

## Team

- Matteo Bombelli
- Huang Pan
- Mujtaba Fatah Mohammed
