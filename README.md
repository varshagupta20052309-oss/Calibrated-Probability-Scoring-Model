# Calibrated Probability Scoring Model

A reproducible machine-learning application that trains two classifiers, calibrates their probability estimates with Platt scaling, evaluates them on an untouched test set, and produces charts and a results-backed report.

## What it does

- Uses scikit-learn's bundled Wisconsin Diagnostic Breast Cancer dataset, with **malignant** as the positive outcome. The dataset is included with scikit-learn, so no download or API key is needed.
- Creates stratified training, calibration, and test partitions (60% / 20% / 20%).
- Fits Logistic Regression and Random Forest models. Median imputation (and scaling for Logistic Regression) is fit only on training data.
- Fits a separate Platt sigmoid calibrator for each model using only the calibration partition.
- Compares calibrated and uncalibrated probabilities on the same held-out test partition using accuracy at 0.5, ROC-AUC, Brier score, log loss, and Expected Calibration Error (ECE).
- Saves a reliability diagram, probability distributions, ECE chart, test predictions, metrics, and an evaluation report.

The source dataset has no missing measurements; median imputation is included in both preprocessing pipelines so the training path handles missing feature values safely if present. No preprocessing or calibration step is fit on test observations.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Run

```bash
python -m calibrated_probability
```

Optional arguments:

```bash
python -m calibrated_probability --output-dir results --seed 7 --bins 12
```

The output directory contains:

- `metrics.csv` — held-out metrics for both models before and after calibration.
- `test_predictions.csv` — actual test labels and all four probability estimates.
- `calibration_comparison.png` — reliability curves, score distributions, and ECE comparison.
- `report.md` — results and interpretation generated from the completed run.

ECE is the sample-weighted mean absolute difference between each bin's average predicted probability and observed positive fraction, using equally spaced bins in `[0, 1]`. Lower ECE, Brier score, and log loss indicate better probability quality. Calibration may not improve every metric on a finite holdout set.

## Tests

```bash
python -m pytest
```
