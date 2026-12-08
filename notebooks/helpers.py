"""Shared code for the final-delivery notebooks.

`Feature_Engineering.ipynb`, `XGBoost_Classification_Tuning.ipynb` and `KMeans_kNNDistance.ipynb` import from
this file, so that the data is found and every model is loaded, scored and plotted in the same way.

How a classifier is evaluated (guidelines 4.4 and 4.5):

1. `load_split` reads the training or test file for one prediction horizon (3, 7 or 30 days).
2. `cross_validate` runs 5-fold cross-validation on the training months. All rows of a drive stay in
   the same fold, because a drive's readings on consecutive days are almost identical and would
   otherwise leak between the folds.
3. `threshold_at_fpr` picks the alert threshold from the out-of-fold scores so that at most 0.1% of
   healthy rows are flagged, which is the target from our proposal.
4. `run_experiment` does all of the above, then refits on the whole training set and scores the test
   months with that threshold.
"""
import re
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path("../data")
HORIZONS = [3, 7, 30]   # prediction horizons in days
SEED = 42
N_SPLITS = 5            # cross-validation folds
TARGET_FPR = 0.001      # proposal target: flag at most 0.1% of healthy rows
FEATURE_PREFIXES = ("smart_", "roll_", "model_", "datacenter_")

# Same colours as the EDA notebook. PALETTE is used in this fixed order when a plot has several series.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#898781"

SMART_NAMES = {
    1: "read error rate", 2: "throughput performance", 3: "spin-up time", 4: "start/stop count",
    5: "reallocated sectors", 7: "seek error rate", 8: "seek time performance", 9: "power-on hours",
    10: "spin retry count", 12: "power cycle count", 22: "helium level", 187: "uncorrectable errors",
    188: "command timeouts", 190: "airflow temperature", 191: "G-sense error rate",
    192: "power-off retract count", 193: "load cycle count", 194: "temperature",
    195: "hardware ECC recovered", 196: "reallocation events", 197: "pending sectors",
    198: "offline uncorrectable", 199: "UDMA CRC errors", 220: "disk shift", 222: "loaded hours",
    223: "load retry count", 226: "load-in time", 240: "head flying hours", 241: "total LBAs written",
    242: "total LBAs read",
}


def pretty_name(column):
    """Readable label for a feature column, e.g. 'smart_197_raw' -> '197: pending sectors (raw)'."""
    m = re.fullmatch(r"smart_(\d+)_(raw|normalized)", column)
    if m:
        return f"{m[1]}: {SMART_NAMES.get(int(m[1]), 'SMART ' + m[1])} ({m[2]})"
    m = re.fullmatch(r"roll_(inc|mean|chg)(\d+)_(\d+)", column)
    if m:
        what = {"inc": "increase", "mean": "mean", "chg": "changed"}[m[1]]
        return f"{m[3]}: {SMART_NAMES.get(int(m[3]), 'SMART ' + m[3])} ({m[2]}-day {what})"
    return column.replace("_", ": ", 1)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# The notebooks that write the data files, in the order they have to run.
WRITTEN_BY = {
    "EDA_Preprocessing.ipynb": ["labeled.parquet", "train.parquet", "test.parquet",
                                "train_encoded.parquet", "test_encoded.parquet"],
    "Feature_Engineering.ipynb": ["train_final.parquet", "test_final.parquet"],
}


def ensure_data(*files):
    """Check that the data files a notebook needs exist, and run the notebook that writes them if not.

    After running the notebooks in order on one machine, the files are already there and nothing
    happens. On Colab and Kaggle every notebook starts on an empty machine, so the earlier notebooks
    are run from here first. `EDA_Preprocessing.ipynb` downloads the raw data, which takes a while.
    """
    for notebook, written in WRITTEN_BY.items():
        if any(f in written and not (DATA / f).exists() for f in files):
            print(f"{notebook} has not been run on this machine, running it first...")
            subprocess.run(
                [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", notebook,
                 "--output-dir", tempfile.mkdtemp(), "--ExecutePreprocessor.timeout=-1"],
                cwd=Path(__file__).parent, check=True)


@lru_cache(maxsize=None)
def load_split(split, horizon):
    """Load the rows of one split that have a label for this horizon.

    split is "train" or "test". Returns (X, y, meta):
    X is the feature table, y the 0/1 labels, and meta keeps `serial_number`, `date` and
    `baseline_rule` for the same rows. The result is cached, so do not modify it in place.
    """
    df = duckdb.sql(f"""
        SELECT * FROM '{DATA}/{split}_final.parquet'
        WHERE label_{horizon}d IS NOT NULL
        ORDER BY serial_number, date
    """).df()
    X = df[[c for c in df.columns if c.startswith(FEATURE_PREFIXES)]].astype("float32")
    y = df[f"label_{horizon}d"].to_numpy(dtype=int)
    return X, y, df[["serial_number", "date", "baseline_rule"]]


def undersample(X, y, ratio, seed=SEED):
    """Keep every positive row and `ratio` randomly chosen healthy rows per positive row."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = np.sort(np.concatenate([pos, rng.choice(neg, min(len(neg), ratio * len(pos)), replace=False)]))
    return X.iloc[keep], y[keep]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def threshold_at_fpr(y_true, scores, max_fpr=TARGET_FPR):
    """Lowest threshold whose false positive rate is at most `max_fpr`. A row is flagged if score >= threshold."""
    fpr, _, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    return thresholds[fpr <= max_fpr][-1]


def compute_metrics(y_true, scores, threshold):
    """All metrics we report for one set of scores, with rows at or above the threshold predicted to fail."""
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall,
        "f1": f1_score(y_true, pred, zero_division=0),
        "fpr": 1 - specificity,
        "mcc": matthews_corrcoef(y_true, pred),
        "g_mean": np.sqrt(recall * specificity),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


# ---------------------------------------------------------------------------
# Cross-validation and test
# ---------------------------------------------------------------------------

def cross_validate(make_model, X, y, groups, undersample_ratio=None):
    """Stratified 5-fold cross-validation with all rows of a drive in the same fold.

    make_model(y_train) must return a new, unfitted classifier with `fit` and `predict_proba`. It gets
    the training labels so that it can set a class weight. If `undersample_ratio` is given, the healthy
    rows are undersampled inside each training fold only; the validation fold keeps its natural balance.

    Returns the out-of-fold score and the fold number of every row.
    """
    oof, fold_of = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(cv.split(X, y, groups)):
        X_tr, y_tr = X.iloc[tr], y[tr]
        if undersample_ratio:
            X_tr, y_tr = undersample(X_tr, y_tr, undersample_ratio)
        oof[va] = make_model(y_tr).fit(X_tr, y_tr).predict_proba(X.iloc[va])[:, 1]
        fold_of[va] = fold
    return oof, fold_of


def run_experiment(name, make_model, horizon, columns=None, undersample_ratio=None):
    """Evaluate one model on one horizon: cross-validate, pick the threshold, refit, score the test set.

    name: label used in tables and plots.
    make_model: function described in `cross_validate`.
    columns: optional list of feature columns to use (default: all features).

    Returns a dict with the per-fold metrics (`cv`), the test metrics (`test`), the threshold, the test
    labels and scores, the fitted model and the fit time.
    """
    X_train, y_train, meta_train = load_split("train", horizon)
    X_test, y_test, _ = load_split("test", horizon)
    if columns is not None:
        X_train, X_test = X_train[columns], X_test[columns]

    start = time.perf_counter()
    oof, fold_of = cross_validate(make_model, X_train, y_train, meta_train["serial_number"].to_numpy(), undersample_ratio)
    threshold = threshold_at_fpr(y_train, oof)
    cv = pd.DataFrame([compute_metrics(y_train[fold_of == f], oof[fold_of == f], threshold) for f in range(N_SPLITS)])

    X_fit, y_fit = undersample(X_train, y_train, undersample_ratio) if undersample_ratio else (X_train, y_train)
    fit_start = time.perf_counter()
    model = make_model(y_fit).fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - fit_start
    scores = model.predict_proba(X_test)[:, 1]

    print(f"{name}, {horizon}-day: done in {time.perf_counter() - start:.0f}s")
    return {
        "name": name, "horizon": horizon, "threshold": threshold, "cv": cv,
        "test": compute_metrics(y_test, scores, threshold), "y_test": y_test, "scores": scores,
        "model": model, "features": list(X_train.columns), "fit_seconds": fit_seconds,
    }


def rule_result(horizon):
    """Test-set result of the baseline rule from our proposal: flag a row if SMART 5, 197 or 198 is above 0."""
    _, y_test, meta = load_split("test", horizon)
    scores = meta["baseline_rule"].to_numpy(dtype=float)
    return {"name": "SMART 5/197/198 rule", "horizon": horizon, "threshold": 0.5,
            "test": compute_metrics(y_test, scores, 0.5), "y_test": y_test, "scores": scores}


# ---------------------------------------------------------------------------
# Tables and plots
# ---------------------------------------------------------------------------

def test_table(results):
    """Test-set metrics, one row per experiment."""
    table = pd.DataFrame([r["test"] for r in results],
                         index=pd.MultiIndex.from_tuples([(r["name"], f"{r['horizon']}d") for r in results],
                                                         names=["model", "horizon"]))
    return table.round(4)


def cv_table(results):
    """Cross-validation metrics as mean ± standard deviation over the folds, one row per experiment."""
    rows = {(r["name"], f"{r['horizon']}d"): r["cv"].mean().round(3).astype(str) + " ± " + r["cv"].std().round(3).astype(str)
            for r in results if "cv" in r}
    return pd.DataFrame(rows).T.rename_axis(["model", "horizon"])


def plot_confusion_matrices(results):
    """Test-set confusion matrices at each experiment's threshold, one panel per experiment."""
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.6), squeeze=False)
    for ax, r in zip(axes[0], results):
        ConfusionMatrixDisplay.from_predictions(
            r["y_test"], (r["scores"] >= r["threshold"]).astype(int), labels=[0, 1],
            display_labels=["healthy", "fails"], cmap="Blues", colorbar=False, values_format=",d", ax=ax)
        ax.set_title(f"{r['name']}, {r['horizon']}-day", fontsize=10)
    fig.tight_layout()


def plot_roc_curves(results, title="ROC curves on the test set"):
    """Test-set ROC curves: the full curve, and a zoom on the low false-positive range we care about.

    A result with only two distinct scores (the baseline rule) is drawn as a single point.
    """
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(12, 4.2))
    for r, color in zip(results, PALETTE):
        label = f"{r['name']}, {r['horizon']}d (AUC {r['test']['roc_auc']:.3f})"
        if len(np.unique(r["scores"])) <= 2:
            for ax in (full, zoom):
                ax.plot(r["test"]["fpr"], r["test"]["recall"], marker="X", ms=9, ls="", color=GREY, label=label)
            continue
        fpr, tpr, _ = roc_curve(r["y_test"], r["scores"])
        for ax in (full, zoom):
            ax.plot(fpr, tpr, color=color, lw=2, label=label)
    full.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    full.set(xlabel="false positive rate", ylabel="recall (true positive rate)", title="Full curve")
    full.legend(fontsize=8, loc="lower right")
    zoom.axvline(TARGET_FPR, color=GREY, ls="--", lw=1)
    zoom.text(TARGET_FPR, 0.02, f" {TARGET_FPR:.1%} target", color="#52514e", fontsize=8)
    zoom.set(xlim=(0, 10 * TARGET_FPR), ylim=(0, 1), xlabel="false positive rate",
             title=f"Zoom: false positive rate up to {10 * TARGET_FPR:.0%}")
    zoom.xaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    fig.suptitle(title)
    fig.tight_layout()
