# Preempting Hard Drive Failures

CMPT 455/459 Data Mining, Fall 2026.
Predicting hard drive failures within 3, 7 and 30 days from Backblaze Drive Stats SMART telemetry.

## Data

Backblaze Drive Stats (Q1 and Q2 2026):
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The data is not stored in this repository. `EDA_Preprocessing.ipynb` downloads the raw daily CSV files into `data/raw/` the first time it runs, and writes every file it creates to `data/`.

## How to run

Run the notebooks in `notebooks/` from that folder, top to bottom, in this order:

1. `EDA_Preprocessing.ipynb`: downloads the data, explores it, and builds `train_encoded.parquet` and `test_encoded.parquet`, the shared input for every model.
2. Each member's model notebook, in any order:
   - `04_muji_rf_hierarchical_elliptic.ipynb`: Random Forest, hierarchical clustering and Elliptic Envelope. It takes about 26 minutes on an 11-core laptop and about an hour on Colab, and saves its final numbers to `results/muji_results.json`.

Each notebook's first code cell installs the packages it needs. To install them yourself, run `pip install -r requirements.txt`.

### Google Colab

Colab runs notebooks from `/content`, so `../data` resolves to `/data`. Each Colab notebook gets its own machine, so the encoded files are passed between notebooks through Google Drive:

1. Open `EDA_Preprocessing.ipynb` in Colab (File → Open notebook → GitHub, then paste this repository's URL) and run all cells. Then save the two shared files to your Drive:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !mkdir -p /content/drive/MyDrive/cmpt459 && cp /data/*_encoded.parquet /content/drive/MyDrive/cmpt459/
   ```
2. Open a model notebook in Colab and, before running it, add a cell at the top that copies the files back:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !mkdir -p /data && cp /content/drive/MyDrive/cmpt459/*_encoded.parquet /data/
   ```
   Then run all cells. In Colab, `04_muji_rf_hierarchical_elliptic.ipynb` saves its results to `/results/muji_results.json`.

`notebooks/01_load_and_sample.ipynb` and `notebooks/03_Preprocessing.ipynb` were used while building `EDA_Preprocessing.ipynb` and are not needed to reproduce the results.

## Team

- Matteo Bombelli
- Huang Pan
- Mujtaba Fatah Mohammed
