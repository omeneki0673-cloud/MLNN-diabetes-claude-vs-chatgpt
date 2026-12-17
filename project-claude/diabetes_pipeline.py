"""
diabetes_pipeline.py  -  complete MLNN diabetes classification project in one script.

    1. Load & clean   data/MLNN_assignment_data_2026A.xlsx  (sheet "Data", header on row 2)
    2. EDA            class balance, distributions, missingness, correlation heatmap
    3. Models         Random Forest + XGBoost on stratified 80/20 and 70/30 splits (seed 42)
    4. Tuning         RandomizedSearchCV, 5-fold stratified CV, optimising F1 (positive class)
                      -> results table, confusion matrices, ROC curves, recommended model

Run from the repository root:
    pip install -r requirements.txt
    python diabetes_pipeline.py

Outputs:  figures/*.png   outputs/*.csv   data/diabetes_clean*.csv
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs, never open windows
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# =============================================================================
# 1. LOAD & CLEAN
# =============================================================================

DATA_PATH = Path("data/MLNN_assignment_data_2026A.xlsx")
OUT_DIR = Path("outputs")
RANDOM_STATE = 42

# Original (messy) header -> clean snake_case name
COLUMN_MAP = {
    "Pregnancies": "pregnancies",
    "glucose_level (mg/dL)": "glucose",
    "Blood Pressure": "blood_pressure",
    "SKIN_THICKNESS": "skin_thickness",
    "Insulin (mu U/ml)": "insulin",
    "BMI": "bmi",
    "Diabetes_Pedigree_Func": "diabetes_pedigree",
    "Age": "age",
    "Outcome / Target": "outcome",
}
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
TARGET = "outcome"

# Tokens that mean "value not recorded"
MISSING_TOKENS = {"", "?", "missing", "na", "n/a", "nan", "none", "null", "-"}
# Words that encode a number
WORD_NUMBERS = {"zero": 0}
# Every spelling of the label found in the file -> 0/1
TARGET_MAP = {
    "1": 1, "1.0": 1, "yes": 1, "true": 1, "pos": 1, "positive": 1,
    "0": 0, "0.0": 0, "no": 0, "false": 0, "neg": 0, "negative": 0,
}
# Zero is physiologically impossible for these (it is a disguised missing value)
ZERO_MEANS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
# Plausible ranges; values outside become NaN (then imputed), never dropped
VALID_RANGES = {"age": (18, 120), "pregnancies": (0, 25)}

UNIT_RE = re.compile(r"(mg/dl|mmhg|kg/m2|kg/m²|mu ?u/ml)", flags=re.I)


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Row 1 of the sheet is blank, the header is on row 2 -> header=1."""
    df = pd.read_excel(path, sheet_name="Data", header=1)
    df.columns = df.columns.str.strip()          # ' Age ' -> 'Age', 'Pregnancies ' -> ...
    df = df.dropna(how="all")                    # fully blank rows only
    return df.rename(columns=COLUMN_MAP)


def to_number(value):
    """Convert one messy cell to a float, or NaN if it is a genuine missing token.

    Returns (number, kind) where kind describes the repair, for the cleaning log.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, "blank"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value), "ok"
    s = str(value).strip().strip('"').strip("'").strip()
    low = s.lower()
    if low in MISSING_TOKENS:
        return np.nan, "missing_token"
    if low in WORD_NUMBERS:
        return float(WORD_NUMBERS[low]), "word_number"
    kind = "text_number"
    if UNIT_RE.search(s):
        s = UNIT_RE.sub("", s).strip()
        kind = "unit_stripped"
    if re.fullmatch(r"-?\d+,\d+", s):            # European decimal comma 0,351 -> 0.351
        s = s.replace(",", ".")
        kind = "decimal_comma"
    try:
        return float(s), kind
    except ValueError:
        return np.nan, "unparseable"


def clean(df_raw: pd.DataFrame, verbose: bool = True):
    df = df_raw.copy()
    log_rows = []

    # 1) Text -> numeric for every feature, logging each repair type
    for col in FEATURES:
        parsed = df[col].map(to_number)
        df[col] = parsed.map(lambda t: t[0]).astype(float)
        counts = parsed.map(lambda t: t[1]).value_counts()
        for kind, n in counts.items():
            if kind != "ok":
                log_rows.append({"column": col, "issue": kind, "n_cells": int(n)})

    # 2) Harmonise the target labels
    raw_t = df[TARGET].astype(str).str.strip().str.lower()
    df[TARGET] = raw_t.map(TARGET_MAP)
    n_relabel = int((~raw_t.isin(["0", "1"])).sum())
    log_rows.append({"column": TARGET, "issue": "label_text_mapped_to_0_1", "n_cells": n_relabel})
    unmapped = df[TARGET].isna().sum()
    if unmapped:
        raise ValueError(f"{unmapped} target labels could not be mapped: "
                         f"{raw_t[df[TARGET].isna()].unique()}")
    df[TARGET] = df[TARGET].astype(int)

    # 3) Remove exact duplicate records (checked AFTER normalisation so that
    #    '0,258' and 0.258, or 'false' and 0, are recognised as the same value)
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log_rows.append({"column": "(all)", "issue": "exact_duplicate_rows_removed", "n_cells": n_dup})

    # 4) Disguised missing values: 0 is impossible for these measurements
    for col in ZERO_MEANS_MISSING:
        n0 = int((df[col] == 0).sum())
        df.loc[df[col] == 0, col] = np.nan
        log_rows.append({"column": col, "issue": "zero_set_to_missing", "n_cells": n0})

    # 5a) Sentinel codes such as -999 (blood pressure) -> missing
    for col in FEATURES:
        neg = df[col] < 0
        if col in VALID_RANGES:          # age -25 is handled by the range rule below
            continue
        if neg.any():
            log_rows.append({"column": col, "issue": "negative_sentinel_(e.g._-999)_set_to_missing",
                             "n_cells": int(neg.sum())})
            df.loc[neg, col] = np.nan

    # 5b) Impossible values (e.g. age -25 or 500) -> missing, not dropped
    for col, (lo, hi) in VALID_RANGES.items():
        bad = (df[col] < lo) | (df[col] > hi)
        log_rows.append({"column": col, "issue": f"out_of_range_[{lo},{hi}]_set_to_missing",
                         "n_cells": int(bad.sum())})
        df.loc[bad, col] = np.nan

    df["pregnancies"] = df["pregnancies"].round()  # counts stay whole numbers
    log = pd.DataFrame(log_rows)
    log = log[log.n_cells > 0].reset_index(drop=True)
    if verbose:
        print("\nCleaning log (cells repaired or flagged):")
        print(log.to_string(index=False))
    return df, log


def impute_mice(df: pd.DataFrame) -> pd.DataFrame:
    """Multiple-imputation-by-chained-equations style fill (sklearn IterativeImputer).

    Each feature with gaps is modelled from the others, iterating until stable.
    Values are clipped to the observed range of each column. Used for the
    reference/EDA file only - for modelling the imputer is refit inside each
    training fold to avoid test-set leakage.
    """
    imp = IterativeImputer(max_iter=25, random_state=RANDOM_STATE, sample_posterior=False,
                           min_value=df[FEATURES].min().values,
                           max_value=df[FEATURES].max().values)
    out = df.copy()
    out[FEATURES] = imp.fit_transform(df[FEATURES])
    out["pregnancies"] = out["pregnancies"].round()
    return out


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column summary that works on both the messy and the clean table."""
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "n_non_numeric_text": int((num.isna() & s.notna()).sum()),
            "n_zeros": int((num == 0).sum()),
            "n_unique": int(s.nunique()),
            "min": num.min(), "median": num.median(), "max": num.max(),
        })
    return pd.DataFrame(rows)




# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# =============================================================================

FIG_DIR = Path("figures")
NEG_C, POS_C = "#257de0", "#f47230"         # Negative = blue, Positive = orange
MODEL_C = {"Random Forest": "#257de0", "XGBoost": "#f47230"}
TEXT_2 = "#666666"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_orange", ["#1757ac", "#efefef", "#c8501a"])
PRETTY = {"pregnancies": "Pregnancies", "glucose": "Glucose (mg/dL)",
          "blood_pressure": "Diastolic blood pressure (mmHg)", "skin_thickness": "Skin thickness (mm)",
          "insulin": "Insulin (mu U/ml)", "bmi": "BMI (kg/m²)",
          "diabetes_pedigree": "Diabetes pedigree function", "age": "Age (years)",
          "outcome": "Outcome"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "axes.titleweight": "bold",
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "grid.color": "#e6e6e6", "font.size": 10,
})


def savefig(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"  saved figures/{name}")


def plot_class_balance(df):
    counts = df[TARGET].value_counts().sort_index()
    pct = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(["Negative (0)", "Positive (1)"], counts.values, color=[NEG_C, POS_C], width=0.55)
    for b, n, p in zip(bars, counts.values, pct.values):
        ax.text(b.get_x() + b.get_width() / 2, n + 8, f"{n}  ({p:.1f}%)", ha="center", color="#191919")
    ax.set_ylabel("Number of patients")
    ax.set_title(f"Class balance (n = {len(df)})")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    savefig(fig, "01_class_balance.png")
    return counts, pct


def plot_missingness(df):
    miss = df[FEATURES].isna().mean().sort_values() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([PRETTY[c] for c in miss.index], miss.values, color=NEG_C, height=0.55)
    for i, v in enumerate(miss.values):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", color="#191919")
    ax.set_xlabel("% of rows missing (after cleaning, before imputation)")
    ax.set_title("Genuinely missing values per feature")
    ax.set_xlim(0, max(miss.max() * 1.18, 5))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    savefig(fig, "02_missing_values.png")


def plot_distributions(df):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), FEATURES):
        d = df[[col, TARGET]].dropna()
        discrete = col == "pregnancies"
        sns.histplot(data=d, x=col, hue=TARGET, ax=ax, stat="density", common_norm=False,
                     element="step", fill=True, alpha=0.25, kde=not discrete,
                     discrete=discrete, palette={0: NEG_C, 1: POS_C}, linewidth=1.2, legend=False)
        ax.set_title(f"{PRETTY[col]}\n(observed n = {len(d)}, skew = {d[col].skew():.2f})", fontsize=10)
        ax.set_xlabel(PRETTY[col])
        ax.set_ylabel("Density")
    handles = [plt.Rectangle((0, 0), 1, 1, color=NEG_C, alpha=0.6),
               plt.Rectangle((0, 0), 1, 1, color=POS_C, alpha=0.6)]
    fig.legend(handles, ["Negative (0)", "Positive (1)"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Distribution of each feature by outcome (observed values only)", y=1.07,
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, "03_feature_distributions.png")


def plot_boxplots(df):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), FEATURES):
        d = df[[col, TARGET]].dropna()
        sns.boxplot(data=d, x=TARGET, y=col, hue=TARGET, ax=ax, palette={0: NEG_C, 1: POS_C},
                    width=0.5, fliersize=2.5, linewidth=1, legend=False)
        ax.set_xticks([0, 1], ["Negative", "Positive"])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(PRETTY[col], fontsize=10)
    fig.suptitle("Feature spread and outliers by outcome", fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, "04_feature_boxplots_by_outcome.png")


def plot_correlation(df):
    corr = df[FEATURES + [TARGET]].corr(method="pearson")   # pairwise-complete observations
    labels = [PRETTY[c].split(" (")[0] for c in corr.columns]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=DIVERGING, vmin=-1, vmax=1, center=0,
                square=True, linewidths=2, linecolor="white", cbar_kws={"label": "Pearson r", "shrink": 0.8},
                xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"size": 9})
    ax.set_title("Correlation heatmap (features + outcome)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    savefig(fig, "05_correlation_heatmap.png")
    return corr


def run_eda(df):
    print("\n=== 2. EDA ===")
    counts, pct = plot_class_balance(df)
    print(f"Class balance: Negative {counts[0]} ({pct[0]:.1f}%), Positive {counts[1]} ({pct[1]:.1f}%)")
    plot_missingness(df)
    plot_distributions(df)
    plot_boxplots(df)
    corr = plot_correlation(df)
    print("Correlation with outcome:\n" + corr[TARGET].drop(TARGET).sort_values(ascending=False)
          .round(3).to_string())
    desc = df.groupby(TARGET)[FEATURES].median().T.rename(columns={0: "median_neg", 1: "median_pos"})
    desc["skew"] = df[FEATURES].skew()
    print(desc.round(2).to_string())
    desc.round(3).to_csv(OUT_DIR / "eda_feature_summary.csv")


# =============================================================================
# 3. MODELS  (Random Forest vs XGBoost, 80/20 and 70/30 stratified splits)
# =============================================================================

SPLITS = {"80/20": 0.20, "70/30": 0.30}
N_JOBS = -1


def make_pipeline(model_name):
    """Imputation lives INSIDE the pipeline so it is fitted on training rows only.

    IterativeImputer = MICE-style chained-equation imputation; add_indicator=True appends
    a 0/1 'was missing' column for each feature that had gaps, so the model can also learn
    from the *fact* that e.g. insulin was not measured.
    """
    imputer = IterativeImputer(max_iter=25, random_state=RANDOM_STATE, add_indicator=True)
    if model_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1)
    else:
        clf = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE,
                            eval_metric="logloss", n_jobs=1, tree_method="hist")
    return Pipeline([("impute", imputer), ("model", clf)])


def evaluate(pipe, X_test, y_test):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }, proba, pred


def get_split(X, y, test_size, seed=RANDOM_STATE):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def run_baselines(X, y):
    print("\n=== 3. BASELINE MODELS (default hyperparameters, seed 42) ===")
    rows = []
    for split_name, ts in SPLITS.items():
        X_tr, X_te, y_tr, y_te = get_split(X, y, ts)
        for model_name in ["Random Forest", "XGBoost"]:
            pipe = make_pipeline(model_name).fit(X_tr, y_tr)
            m, _, _ = evaluate(pipe, X_te, y_te)
            train_f1 = f1_score(y_tr, pipe.predict(X_tr))
            rows.append({"split": split_name, "model": model_name, "n_train": len(X_tr),
                         "n_test": len(X_te), "train_f1": train_f1, **m})
    res = pd.DataFrame(rows)
    print(res.drop(columns=["TP", "FP", "FN", "TN"]).round(3).to_string(index=False))
    res.round(4).to_csv(OUT_DIR / "baseline_results.csv", index=False)
    return res


def split_size_stability(X, y, n_repeats=30):
    """Same models, many different random seeds per split size.

    A single seed gives one number; repeating the split shows how much of the
    80/20-vs-70/30 difference is real and how much is luck of the draw.
    """
    print(f"\n--- Split-size stability check ({n_repeats} random stratified splits each) ---")
    rows = []
    for split_name, ts in SPLITS.items():
        for seed in range(n_repeats):
            X_tr, X_te, y_tr, y_te = get_split(X, y, ts, seed=seed)
            for model_name in ["Random Forest", "XGBoost"]:
                pipe = make_pipeline(model_name).fit(X_tr, y_tr)
                m, _, _ = evaluate(pipe, X_te, y_te)
                rows.append({"split": split_name, "model": model_name, "seed": seed,
                             "f1": m["f1"], "roc_auc": m["roc_auc"], "accuracy": m["accuracy"]})
    res = pd.DataFrame(rows)
    agg = res.groupby(["model", "split"])[["f1", "roc_auc", "accuracy"]].agg(["mean", "std"]).round(3)
    print(agg.to_string())
    agg.to_csv(OUT_DIR / "split_stability.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, metric, label in zip(axes, ["f1", "roc_auc"], ["Test F1 (positive class)", "Test ROC-AUC"]):
        sns.boxplot(data=res, x="split", y=metric, hue="model", palette=MODEL_C, ax=ax, width=0.6,
                    linewidth=1, fliersize=2.5)
        sns.stripplot(data=res, x="split", y=metric, hue="model", palette=MODEL_C, ax=ax, dodge=True,
                      size=3, alpha=0.45, legend=False, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Train/test split")
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.legend(title=None, frameon=False, loc="lower right")
    fig.suptitle(f"How split size affects test performance ({n_repeats} random stratified splits each)",
                 fontweight="bold")
    fig.tight_layout()
    savefig(fig, "06_split_size_stability.png")
    return res


# =============================================================================
# 4. HYPERPARAMETER TUNING (5-fold stratified CV, optimising F1 of the positive class)
# =============================================================================
PRIMARY_METRIC = "f1"
N_ITER = 30

SEARCH_SPACES = {
    "Random Forest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 4, 6, 8, 10, 14],
        "model__min_samples_split": randint(2, 21),
        "model__min_samples_leaf": randint(1, 11),
        "model__max_features": ["sqrt", "log2", 0.5, None],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "XGBoost": {
        "model__n_estimators": randint(100, 501),
        "model__max_depth": randint(2, 7),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__min_child_weight": randint(1, 11),
        "model__gamma": uniform(0, 5),
        "model__reg_lambda": loguniform(0.1, 10),
        "model__scale_pos_weight": [1.0, 1.4, 1.87],   # 1.87 = neg/pos ratio
    },
}


def tune_and_evaluate(X, y, baseline):
    print(f"\n=== 4. TUNING (RandomizedSearchCV, {N_ITER} candidates x 5 folds, scoring = F1) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, curves, best_params, fitted = [], {}, {}, {}
    for split_name, ts in SPLITS.items():
        X_tr, X_te, y_tr, y_te = get_split(X, y, ts)
        for model_name in ["Random Forest", "XGBoost"]:
            search = RandomizedSearchCV(make_pipeline(model_name), SEARCH_SPACES[model_name],
                                        n_iter=N_ITER, scoring=PRIMARY_METRIC, cv=cv,
                                        random_state=RANDOM_STATE, n_jobs=N_JOBS, refit=True)
            search.fit(X_tr, y_tr)
            i = search.best_index_
            m, proba, pred = evaluate(search.best_estimator_, X_te, y_te)
            base_f1 = baseline.query("split == @split_name and model == @model_name")["f1"].iloc[0]
            rows.append({"split": split_name, "model": model_name,
                         "cv_f1_mean": search.cv_results_["mean_test_score"][i],
                         "cv_f1_std": search.cv_results_["std_test_score"][i],
                         "baseline_test_f1": base_f1, **m})
            curves[(split_name, model_name)] = (y_te, proba, pred)
            fitted[(split_name, model_name)] = search.best_estimator_
            best_params[f"{model_name} | {split_name}"] = {
                k.replace("model__", ""): (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                for k, v in search.best_params_.items()}
            print(f"  {model_name:13s} {split_name}: CV F1 {rows[-1]['cv_f1_mean']:.3f} "
                  f"± {rows[-1]['cv_f1_std']:.3f} | test F1 {m['f1']:.3f} (baseline {base_f1:.3f})")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT_DIR / "tuned_results.csv", index=False)
    pd.DataFrame(best_params).T.to_csv(OUT_DIR / "best_hyperparameters.csv")
    print("\nTuned results (test set, threshold 0.5):")
    print(res.drop(columns=["TP", "FP", "FN", "TN"]).round(3).to_string(index=False))
    print("\nBest hyperparameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    return res, curves, fitted


def plot_confusion_matrices(curves):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.2))
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#84b9f3", "#1757ac"])
    for ax, ((split_name, model_name), (y_te, _, pred)) in zip(axes.ravel(), curves.items()):
        cm = confusion_matrix(y_te, pred)
        ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(
            ax=ax, cmap=cmap, colorbar=False, values_format="d")
        ax.set_title(f"{model_name} — {split_name} split\n"
                     f"recall {cm[1, 1] / cm[1].sum():.2f} · precision {cm[1, 1] / cm[:, 1].sum():.2f}",
                     fontsize=10)
        ax.spines[:].set_visible(False)
    fig.suptitle("Confusion matrices of tuned models (test sets, threshold 0.5)", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "07_confusion_matrices.png")


def plot_roc_curves(curves):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for ax, split_name in zip(axes, SPLITS):
        for model_name in ["Random Forest", "XGBoost"]:
            y_te, proba, _ = curves[(split_name, model_name)]
            fpr, tpr, _ = roc_curve(y_te, proba)
            ax.plot(fpr, tpr, lw=2, color=MODEL_C[model_name],
                    label=f"{model_name} (AUC = {roc_auc_score(y_te, proba):.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="Chance (AUC = 0.500)")
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_ylabel("True positive rate (recall / sensitivity)")
        ax.set_title(f"ROC curves — {split_name} split (n_test = {len(y_te)})")
        ax.legend(loc="lower right", frameon=False)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_aspect("equal")
    fig.tight_layout()
    savefig(fig, "08_roc_curves.png")


def plot_importance(pipe, model_name, split_name):
    """Built-in importances of the tuned model, including the 'was missing' indicator columns."""
    names = list(FEATURES) + [f"{FEATURES[i]}_missing" for i in pipe["impute"].indicator_.features_]
    imp = pd.Series(pipe["model"].feature_importances_, index=names).sort_values()
    imp.round(4).to_csv(OUT_DIR / "feature_importance.csv")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh([PRETTY.get(n, n.replace("_", " ")) for n in imp.index], imp.values,
            color=MODEL_C[model_name], height=0.6)
    ax.set_xlabel("Importance (share of total)")
    ax.set_title(f"Feature importance — tuned {model_name} ({split_name} split)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    savefig(fig, "09_feature_importance.png")


def choose_best(tuned):
    """Pick on mean CV F1 across both splits (more stable than one small test set),
    with mean test F1 and ROC-AUC as tie-breakers."""
    s = tuned.groupby("model")[["cv_f1_mean", "f1", "roc_auc", "recall", "pr_auc"]].mean()
    s["score"] = s["cv_f1_mean"] + s["f1"]
    best = s["score"].idxmax()
    print("\nModel comparison (averaged over both splits):")
    print(s.round(3).to_string())
    print(f"\n>>> Recommended model: {best}")
    return best


# =============================================================================
# MAIN
# =============================================================================
def main():
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    print("=== 1. LOAD & CLEAN ===")
    raw = load_raw()
    before = summary(raw)
    print(f"RAW shape: {raw.shape}\n" + before.to_string(index=False))
    df, log = clean(raw)
    after = summary(df)
    print(f"\nCLEAN shape: {df.shape}\n" + after.to_string(index=False))
    imputed = impute_mice(df)
    print("Missing values after MICE (reference file):", int(imputed[FEATURES].isna().sum().sum()))
    df.to_csv("data/diabetes_clean.csv", index=False)
    imputed.to_csv("data/diabetes_clean_imputed.csv", index=False)
    log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)
    before.to_csv(OUT_DIR / "summary_before.csv", index=False)
    after.to_csv(OUT_DIR / "summary_after.csv", index=False)

    run_eda(df)

    X, y = df[FEATURES], df[TARGET]          # NaNs kept: each pipeline imputes on its own training rows
    baseline = run_baselines(X, y)
    split_size_stability(X, y)

    tuned, curves, fitted = tune_and_evaluate(X, y, baseline)
    plot_confusion_matrices(curves)
    plot_roc_curves(curves)
    best = choose_best(tuned)
    plot_importance(fitted[("80/20", best)], best, "80/20")
    print("\nDone. Figures in figures/, tables in outputs/, cleaned data in data/.")


if __name__ == "__main__":
    main()
