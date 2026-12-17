"""
clean_data.py  -  Step 1: load and clean the MLNN diabetes dataset.

Run from the repo root:
    python clean_data.py

Reads : data/MLNN_assignment_data_2026A.xlsx  (sheet "Data", header on row 2)
Writes: data/diabetes_clean.csv            cleaned, real missing values kept as NaN
        data/diabetes_clean_imputed.csv    same rows, NaNs filled by MICE (EDA/reference only)
        outputs/cleaning_log.csv           what was converted / flagged, per column
        outputs/summary_before.csv, outputs/summary_after.csv

Philosophy: never drop a row because a value is badly formatted. Convert it.
Only values that are genuinely unknown (blank, "?", "missing", or physiologically
impossible) become NaN, and those are imputed rather than deleted.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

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


def main():
    OUT_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    before = summary(raw)
    print(f"RAW shape: {raw.shape}")
    print(before.to_string(index=False))

    clean_df, log = clean(raw)
    imputed = impute_mice(clean_df)
    after = summary(clean_df)
    print(f"\nCLEAN shape: {clean_df.shape}  (rows lost only to exact duplicates)")
    print(after.to_string(index=False))
    print("\nAfter MICE imputation - remaining missing:", int(imputed[FEATURES].isna().sum().sum()))

    clean_df.to_csv("data/diabetes_clean.csv", index=False)
    imputed.to_csv("data/diabetes_clean_imputed.csv", index=False)
    log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)
    before.to_csv(OUT_DIR / "summary_before.csv", index=False)
    after.to_csv(OUT_DIR / "summary_after.csv", index=False)


if __name__ == "__main__":
    main()
