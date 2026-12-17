# MLNN Diabetes Classification

Diabetes classification pipeline: data cleaning, exploratory data analysis, and
Random Forest / XGBoost models (baseline + tuned) on the MLNN assignment dataset.

## Setup

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime:

```bash
brew install libomp
```

Input data must already be present at `data/MLNN_assignment_data_2026A.xlsx`
(sheet `Data`, header on row 2).

## Run order

Run all commands from the repository root. Each script is self-contained and
creates its own output folders.

```bash
python diabetes_pipeline.py   # 1. clean data, EDA, baseline + tuned models
python models_analysis.py     # 2. deeper model diagnostics (needs step 1's output)
python eda_analysis.py        # 3. extended data-quality / EDA report (independent)
python clean_data.py          # optional: standalone re-run of just the cleaning step
```

- **`diabetes_pipeline.py`** must be run first. It loads and cleans the raw
  Excel file, runs the core EDA, trains Random Forest and XGBoost on stratified
  80/20 and 70/30 splits (seed 42), then tunes both with `RandomizedSearchCV`
  (5-fold stratified CV, optimising F1 on the positive class).
- **`models_analysis.py`** depends on `outputs/best_hyperparameters.csv`,
  written by `diabetes_pipeline.py`, so it must run after it. It reuses the
  tuned hyperparameters to produce split-stability, convergence, confusion
  matrix, and feature-importance diagnostics.
- **`eda_analysis.py`** only depends on `clean_data.py`'s cleaning functions
  and the raw Excel file, so it can be run independently (before or after the
  other two). It produces the extended data-quality audit (missingness
  mechanism, class separability, imputation check).
- **`clean_data.py`** is the standalone version of the cleaning step used by
  the other scripts. You don't need to run it separately unless you only want
  the cleaned CSVs.

## Outputs

| Script | Figures | Tables |
|---|---|---|
| `clean_data.py` / `diabetes_pipeline.py` (step 1) | — | `data/diabetes_clean.csv`, `data/diabetes_clean_imputed.csv`, `outputs/cleaning_log.csv`, `outputs/summary_before.csv`, `outputs/summary_after.csv` |
| `diabetes_pipeline.py` (EDA + models) | `figures/01_class_balance.png` … `figures/09_feature_importance.png` | `outputs/eda_feature_summary.csv`, `outputs/baseline_results.csv`, `outputs/split_stability.csv`, `outputs/tuned_results.csv`, `outputs/best_hyperparameters.csv`, `outputs/feature_importance.csv` |
| `eda_analysis.py` | `figures/eda/E1_*.png` … `figures/eda/E7_*.png` | `outputs/eda/*.csv` |
| `models_analysis.py` | `figures/models/M1_*.png` … `figures/models/M4_*.png` | `outputs/models/*.csv` |

Trained models themselves are not pickled to disk — all scripts fit models
in-memory per run and save the resulting figures/metrics/tuned hyperparameters
instead. Re-running `diabetes_pipeline.py` reproduces the same models exactly
(fixed `RANDOM_STATE = 42` throughout).
