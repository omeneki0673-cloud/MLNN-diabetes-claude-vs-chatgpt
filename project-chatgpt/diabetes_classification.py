"""
Diabetes binary-classification workflow

Run from the repository root:
    python diabetes_classification.py

Expected input:
    data/MLNN_assignment_data_2026A.xlsx
Expected sheet:
    Data

Outputs:
    figures/   EDA, confusion matrices, ROC curves
    outputs/   cleaning summaries and model results
"""
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "MLNN_assignment_data_2026A.xlsx"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLUMNS = [
    "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
    "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
    "Diabetes_Pedigree_Func", "Age"
]
TARGET = "Outcome / Target"

# In these clinical measurement fields, zero is not a physiologically plausible
# measurement for this dataset and is treated as a missing-value code.
ZERO_AS_MISSING = [
    "glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
    "Insulin (mu U/ml)", "BMI"
]


def parse_numeric(value):
    """Convert common formatting variants to numbers; retain unparseable as NaN."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().strip('"').strip("'").strip()
    if s.lower() in {"", "?", "missing", "na", "n/a", "nan", "none", "null"}:
        return np.nan
    if s.lower() == "zero":
        return 0.0
    # Dataset uses comma as decimal separator in some cells.
    s = s.replace(",", ".")
    # Remove known measurement units without changing the numeric value.
    s = re.sub(r"(?i)\s*(mg/dl|mmhg|kg/m2|kg/m²|mu\s*u/ml)\s*$", "", s).strip()
    if re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s):
        return float(s)
    return np.nan


def normalize_target(value):
    """Map mixed binary labels to 1=positive and 0=negative."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().strip('"').strip("'")
    if s in {"1", "1.0", "yes", "y", "true", "positive", "pos", "p"}:
        return 1
    if s in {"0", "0.0", "no", "n", "false", "negative", "neg"}:
        return 0
    return np.nan


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place MLNN_assignment_data_2026A.xlsx inside the data/ folder."
        )

    # Row 1 (Excel row 2) contains headers; the first Excel row is blank.
    df = pd.read_excel(DATA_PATH, sheet_name="Data", header=1)
    df.columns = [str(c).strip() for c in df.columns]

    expected = NUMERIC_COLUMNS + [TARGET]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Expected columns not found: {missing_cols}")

    # Keep a copy for an auditable before/after report.
    before_rows = len(df)
    before_missing = df[expected].isna().sum()

    # Convert feature values. Invalid/missing tokens become NaN, not dropped rows.
    conversion_counts = {}
    for col in NUMERIC_COLUMNS:
        original = df[col].copy()
        converted = original.map(parse_numeric)
        conversion_counts[col] = int((original.notna() & converted.notna() &
                                      (original.astype(str).str.strip() != converted.astype(str))).sum())
        df[col] = converted

    # Convert mixed target encodings to a consistent binary target.
    df[TARGET] = df[TARGET].map(normalize_target)

    # Treat impossible zero-coded measurements as missing. Do not change
    # zero pregnancies, since that is a valid value.
    zero_counts = {}
    for col in ZERO_AS_MISSING:
        zero_counts[col] = int((df[col] == 0).sum())
        df.loc[df[col] == 0, col] = np.nan

    # Missing target labels cannot be used for supervised learning; remove only
    # rows whose target is genuinely absent/unrecognized, and report the count.
    rows_missing_target = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    # Do not drop feature-missing rows. Median imputation is fitted inside each
    # training fold via Pipeline, preventing leakage from test data.
    after_missing = df[expected].isna().sum()
    cleaning_summary = pd.DataFrame({
        "Missing before conversion": before_missing,
        "Missing after conversion/zero handling": after_missing,
        "Zero values re-coded as missing": pd.Series(zero_counts)
    }).fillna(0).astype(int)
    cleaning_summary.to_csv(OUT_DIR / "cleaning_summary.csv")

    print("\n=== DATA CLEANING SUMMARY ===")
    print(f"Rows read: {before_rows}")
    print(f"Rows excluded for missing/unrecognized target only: {rows_missing_target}")
    print(f"Rows retained for modeling: {len(df)}")
    print("\nMissing values and zero-coded values by feature:")
    print(cleaning_summary.to_string())
    print("\nTarget balance:")
    print(df[TARGET].value_counts().sort_index().rename(index={0: "Negative", 1: "Positive"}))
    print("\nNumeric conversion counts (format corrections are retained):")
    print(pd.Series(conversion_counts).to_string())

    # Save the cleaned-but-not-imputed dataset. Missing feature values remain
    # explicit so imputation can be learned from each training fold.
    df.to_csv(OUT_DIR / "cleaned_diabetes_data.csv", index=False)

    X = df[NUMERIC_COLUMNS].copy()
    y = df[TARGET].copy()

    # ------------------------------ EDA ---------------------------------
    sns.set_theme(style="whitegrid")

    balance = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Negative (0)", "Positive (1)"], balance.values)
    ax.set_title("Diabetes Outcome Class Balance")
    ax.set_xlabel("Outcome class")
    ax.set_ylabel("Number of records")
    for b, v in zip(bars, balance.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v} ({v / len(y):.1%})",
                 ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_balance.png", dpi=200)
    plt.close(fig)

    for col in NUMERIC_COLUMNS:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.histplot(data=df, x=col, hue=TARGET, bins=25, kde=True,
                     element="step", stat="count", common_norm=False, ax=ax)
        ax.set_title(f"Distribution of {col} by Diabetes Outcome")
        ax.set_xlabel(col)
        ax.set_ylabel("Number of records")
        fig.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", col).strip("_").lower()
        fig.savefig(FIG_DIR / f"distribution_{safe_name}.png", dpi=200)
        plt.close(fig)

    # Correlations are calculated pairwise; remaining missing values are
    # excluded pairwise for the heatmap, not imputed using the full dataset.
    corr = df[NUMERIC_COLUMNS].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, linewidths=.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap (Pearson)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)

    # ------------------------- Model evaluation -------------------------
    splits = {"80/20": 0.20, "70/30": 0.30}
    rows = []

    model_grids = {
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [300, 500],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 3],
                "model__class_weight": [None, "balanced"]
            }
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=RANDOM_STATE, eval_metric="logloss",
                n_jobs=-1, tree_method="hist"
            ),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.03, 0.1],
                "model__scale_pos_weight": [1, 1.5]
            }
        )
    }

    for split_name, test_size in splits.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        for model_name, (estimator, param_grid) in model_grids.items():
            # Imputation is learned only from training data in each CV fold.
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator)
            ])

            # Untuned baseline, evaluated on the same held-out test partition.
            baseline = pipe.fit(X_train, y_train)
            base_pred = baseline.predict(X_test)
            base_prob = baseline.predict_proba(X_test)[:, 1]
            rows.append({
                "Split": split_name, "Model": model_name, "Stage": "Baseline",
                "CV best recall": np.nan, "Accuracy": accuracy_score(y_test, base_pred),
                "Precision": precision_score(y_test, base_pred, zero_division=0),
                "Recall": recall_score(y_test, base_pred, zero_division=0),
                "F1": f1_score(y_test, base_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, base_prob),
                "Balanced accuracy": balanced_accuracy_score(y_test, base_pred),
                "Best parameters": "Default parameters"
            })

            search = GridSearchCV(
                estimator=pipe, param_grid=param_grid, scoring="recall",
                cv=cv, n_jobs=-1, refit=True, verbose=0
            )
            search.fit(X_train, y_train)
            tuned = search.best_estimator_
            pred = tuned.predict(X_test)
            prob = tuned.predict_proba(X_test)[:, 1]

            rows.append({
                "Split": split_name, "Model": model_name, "Stage": "Tuned",
                "CV best recall": search.best_score_,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, prob),
                "Balanced accuracy": balanced_accuracy_score(y_test, pred),
                "Best parameters": str(search.best_params_)
            })

            # Confusion matrix for tuned model.
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            ConfusionMatrixDisplay.from_predictions(
                y_test, pred, display_labels=["Negative", "Positive"],
                cmap="Blues", values_format="d", ax=ax
            )
            ax.set_title(f"{model_name} Tuned - {split_name} Confusion Matrix")
            fig.tight_layout()
            tag = model_name.lower().replace(" ", "_")
            fig.savefig(FIG_DIR / f"confusion_{tag}_{split_name.replace('/', '_')}.png", dpi=200)
            plt.close(fig)

            # ROC curve for tuned model.
            fig, ax = plt.subplots(figsize=(6, 5))
            RocCurveDisplay.from_predictions(y_test, prob, name=model_name, ax=ax)
            ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
            ax.set_title(f"{model_name} Tuned - {split_name} ROC Curve")
            ax.set_xlabel("False Positive Rate (1 - Specificity)")
            ax.set_ylabel("True Positive Rate (Recall)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(FIG_DIR / f"roc_{tag}_{split_name.replace('/', '_')}.png", dpi=200)
            plt.close(fig)

            print(f"\n{split_name} | {model_name} | tuned")
            print(f"Best CV recall: {search.best_score_:.3f}")
            print(f"Best parameters: {search.best_params_}")
            print(f"Test metrics: accuracy={accuracy_score(y_test, pred):.3f}, "
                  f"precision={precision_score(y_test, pred, zero_division=0):.3f}, "
                  f"recall={recall_score(y_test, pred, zero_division=0):.3f}, "
                  f"F1={f1_score(y_test, pred, zero_division=0):.3f}, "
                  f"ROC-AUC={roc_auc_score(y_test, prob):.3f}")
            print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
            print(confusion_matrix(y_test, pred))

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "model_results.csv", index=False)
    print("\n=== MODEL RESULTS ===")
    print(results.drop(columns=["Best parameters"]).round(3).to_string(index=False))
    print(f"\nSaved figures to: {FIG_DIR}")
    print(f"Saved tables and cleaned data to: {OUT_DIR}")


if __name__ == "__main__":
    main()
