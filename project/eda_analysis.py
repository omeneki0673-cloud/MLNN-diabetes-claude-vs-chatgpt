"""
eda_analysis.py  -  data-quality audit and exploratory data analysis (report Section 1).

Run from the repository root, after installing requirements.txt:
    python eda_analysis.py

It reuses the cleaning rules in clean_data.py (one source of truth), then answers
the questions the report's data section has to answer:

    1. What was wrong with each column, and how many cells were saved vs imputed?
    2. How much is genuinely missing, how is it structured, and is it related to
       the outcome (MCAR / MAR / MNAR evidence)?
    3. How imbalanced are the classes?
    4. How well does each feature separate the classes on its own (effect sizes)?
    5. How are the features related to each other (rank correlation)?
    6. Does the MICE imputation produce plausible values?

Writes (never overwrites the main pipeline's files):
    figures/eda/E1_data_quality_audit.png
    figures/eda/E2_missingness_structure.png
    figures/eda/E3_class_balance_separability.png
    figures/eda/E4_distributions_by_outcome.png
    figures/eda/E5_spearman_correlation.png
    figures/eda/E6_imputation_check.png
    outputs/eda/*.csv   (every number quoted in the report)

Figures are drawn at their printed size (6.3 in = A4 text width) so that the
8-9 pt labels stay readable next to 12 pt body text.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")  # write PNGs only, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*")
from clean_data import (FEATURES, TARGET, TARGET_MAP, RANDOM_STATE, clean,  # noqa: E402
                        impute_mice, load_raw, to_number)

FIG_DIR = Path("figures/eda")
TAB_DIR = Path("outputs/eda")
N_BOOT = 2000                      # bootstrap resamples for AUC confidence intervals
rng = np.random.default_rng(RANDOM_STATE)

# ---- Visual system (same class colours as diabetes_pipeline.py) -------------------------------
NEG_C, POS_C = "#257de0", "#f47230"            # negative = blue, positive = orange
AUDIT_C = {"Format repaired, value kept": "#257de0",
           "Disguised missing (0, -999, impossible) -> imputed": "#f47230",
           "Blank or missing token -> imputed": "#00b894"}
TEXT_1, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#c0282a"])
FULL_W = 6.3                                    # inches, A4 text width with 2.5 cm margins

PRETTY = {"pregnancies": "Pregnancies", "glucose": "Glucose (mg/dL)",
          "blood_pressure": "Diastolic BP (mmHg)", "skin_thickness": "Skin thickness (mm)",
          "insulin": "Insulin (µU/ml)", "bmi": "BMI (kg/m²)",
          "diabetes_pedigree": "Pedigree function", "age": "Age (years)", "outcome": "Outcome"}
SHORT = {k: v.split(" (")[0] for k, v in PRETTY.items()}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": TEXT_1, "axes.titleweight": "bold",
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "grid.color": GRID, "grid.linewidth": 0.6,
})


def savefig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"  saved {FIG_DIR / name}")


def save_table(df, name, **kw):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / name, **kw)


# =============================================================================
# 1. Cell-level audit: what happened to every cell of the raw table
# =============================================================================
def cell_audit(raw, clean_df):
    """Classify every feature cell of the de-duplicated table into one fate.

    clean() drops exact duplicates with keep="first", so the surviving raw rows are the
    first occurrences; we reproduce that to align raw cells with cleaned cells.
    """
    parsed = raw.copy()
    kinds = pd.DataFrame(index=raw.index)
    for col in FEATURES:
        out = raw[col].map(to_number)
        parsed[col] = out.map(lambda t: t[0])
        kinds[col] = out.map(lambda t: t[1])
    # Duplicates are identified on the normalised table, exactly as clean() does
    parsed[TARGET] = raw[TARGET].astype(str).str.strip().str.lower().map(TARGET_MAP)
    keep = ~parsed[FEATURES + [TARGET]].duplicated()
    kinds = kinds[keep].reset_index(drop=True)
    assert len(kinds) == len(clean_df), "row alignment with clean() failed"

    repaired_kinds = {"text_number", "unit_stripped", "decimal_comma", "word_number"}
    rows = []
    for col in FEATURES:
        k, final_nan = kinds[col], clean_df[col].isna()
        rows.append({
            "column": col,
            "Format repaired, value kept": int((k.isin(repaired_kinds) & ~final_nan).sum()),
            "Disguised missing (0, -999, impossible) -> imputed":
                int((~k.isin({"blank", "missing_token"}) & final_nan).sum()),
            "Blank or missing token -> imputed": int(k.isin({"blank", "missing_token"}).sum()),
        })
    raw_t = raw.loc[keep.values, TARGET].astype(str).str.strip().str.lower()
    rows.append({"column": TARGET, "Format repaired, value kept": int((~raw_t.isin(["0", "1"])).sum()),
                 "Disguised missing (0, -999, impossible) -> imputed": 0,
                 "Blank or missing token -> imputed": 0})
    audit = pd.DataFrame(rows).set_index("column")
    audit["valid as given"] = len(clean_df) - audit.sum(axis=1)
    save_table(audit, "cell_audit.csv")
    return audit


def plot_audit(audit, n_raw, n_clean):
    cats = list(AUDIT_C)
    a = audit[cats].copy()
    a = a.loc[a.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.9))
    left = np.zeros(len(a))
    ylabels = [SHORT[c] for c in a.index]
    for cat in cats:
        vals = a[cat].values
        ax.barh(ylabels, vals, left=left, color=AUDIT_C[cat], height=0.62,
                edgecolor="white", linewidth=1.2, label=cat)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v >= 28:                     # label only segments wide enough to hold text
                ax.text(l + v / 2, i, f"{v}", ha="center", va="center", color="white", fontsize=7.5)
        left += vals
    for i, tot in enumerate(left):
        ax.text(tot + 6, i, f"{int(tot)}", va="center", color=TEXT_1, fontsize=8)
    ax.set_xlabel(f"Number of cells affected (out of {n_clean} rows per column)")
    ax.set_xlim(0, left.max() * 1.1)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    kept = int(audit["Format repaired, value kept"].sum())
    ax.set_title(f"Cell-level audit: {kept} mis-formatted cells recovered, "
                 f"{n_raw - n_clean} duplicate rows removed", loc="left")
    savefig(fig, "E1_data_quality_audit.png")


# =============================================================================
# 2. Missingness: amount, structure, and relationship to the outcome
# =============================================================================
def missingness_tables(df):
    M = df[FEATURES].isna()
    rows = []
    for f in FEATURES:
        n = int(M[f].sum())
        if n == 0:
            rows.append({"feature": f, "n_missing": 0, "pct_missing": 0.0})
            continue
        tab = pd.crosstab(M[f], df[TARGET])
        chi_p = stats.chi2_contingency(tab)[1]
        rows.append({"feature": f, "n_missing": n, "pct_missing": 100 * n / len(df),
                     "pos_rate_when_missing": df.loc[M[f], TARGET].mean(),
                     "pos_rate_when_observed": df.loc[~M[f], TARGET].mean(),
                     "chi2_p_missing_vs_outcome": chi_p})
    miss = pd.DataFrame(rows).set_index("feature")
    save_table(miss.round(4), "missingness_vs_outcome.csv")

    # MAR check: does the probability that insulin / skin thickness is missing depend on
    # the OTHER observed features? (Mann-Whitney U, observed vs missing group)
    mar = []
    for target_col in ["insulin", "skin_thickness"]:
        for f in FEATURES:
            if f == target_col:
                continue
            a = df.loc[M[target_col], f].dropna()
            b = df.loc[~M[target_col], f].dropna()
            if len(a) == 0 or len(b) == 0:   # e.g. insulin is never observed when skin is missing
                continue
            p = stats.mannwhitneyu(a, b).pvalue
            mar.append({"missing_column": target_col, "compared_feature": f,
                        "median_when_missing": a.median(), "median_when_observed": b.median(),
                        "mannwhitney_p": p})
    mar = pd.DataFrame(mar)
    save_table(mar.round(4), "missingness_mechanism_MAR_check.csv", index=False)

    patterns = (M.apply(lambda r: " + ".join(SHORT[c] for c in FEATURES if r[c]) or "(complete)", axis=1)
                .value_counts().rename("n_rows"))
    save_table(patterns, "missingness_patterns.csv")
    nested = int((M.skin_thickness & ~M.insulin).sum())
    summary = {
        "rows": len(df), "complete_cases": int((~M.any(axis=1)).sum()),
        "rows_with_any_missing": int(M.any(axis=1).sum()),
        "missing_cells": int(M.values.sum()), "total_feature_cells": int(M.size),
        "skin_missing_but_insulin_observed": nested,
        "phi_insulin_skin_missing": float(np.corrcoef(M.insulin, M.skin_thickness)[0, 1]),
        "complete_case_positive_rate": float(df.loc[~M.any(axis=1), TARGET].mean()),
    }
    save_table(pd.Series(summary, name="value"), "missingness_summary.csv")
    return miss, mar, summary


def plot_missingness(df, miss, summary):
    M = df[FEATURES].isna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.2), gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) % missing, with the positive rate in missing vs observed rows
    m = miss["pct_missing"].sort_values()
    ax1.barh([SHORT[c] for c in m.index], m.values, color="#1b64be", height=0.6)
    for i, f in enumerate(m.index):
        if miss.loc[f, "n_missing"] == 0:
            ax1.text(1, i, "0%", va="center", color=TEXT_2, fontsize=7.5)
            continue
        ax1.text(m[f] + 1.2, i, f"{m[f]:.1f}%  (p={miss.loc[f, 'chi2_p_missing_vs_outcome']:.2f})",
                 va="center", color=TEXT_1, fontsize=7.5)
    ax1.set_xlim(0, 85)
    ax1.set_xlabel("% of rows missing after cleaning\n(p = χ² test: missingness vs outcome)")
    ax1.set_title("(a) Missing values per feature", loc="left")
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)

    # (b) missingness matrix, rows sorted by pattern: shows insulin-skin nesting
    order = M.assign(_n=M.sum(axis=1)).sort_values(["insulin", "skin_thickness", "_n"]).index
    mat = M.loc[order, FEATURES].astype(int).values
    ax2.imshow(mat, aspect="auto", interpolation="nearest",
               cmap=ListedColormap(["#efefef", "#1b64be"]))
    abbrev = {"pregnancies": "Preg", "glucose": "Gluc", "blood_pressure": "BP", "skin_thickness": "Skin", "insulin": "Ins", "bmi": "BMI", "diabetes_pedigree": "Ped", "age": "Age"}
    ax2.set_xticks(range(len(FEATURES)), [abbrev[c] for c in FEATURES], rotation=90)
    ax2.set_yticks([0, len(df) - 1], ["1", str(len(df))])
    ax2.set_ylabel("Patients (sorted)")
    ax2.spines[:].set_visible(False)
    ax2.set_title("(b) Pattern (blue = missing)", loc="left")
    ax2.text(1.02, 0.0, f"Complete:\n{summary['complete_cases']} of {summary['rows']}\n"
             f"({100 * summary['complete_cases'] / summary['rows']:.0f}%)\n\n"
             f"Skin missing ⇒\ninsulin missing\n({summary['skin_missing_but_insulin_observed']} exceptions)",
             transform=ax2.transAxes, fontsize=7.5, color=TEXT_1, va="bottom")
    fig.tight_layout(w_pad=2)
    savefig(fig, "E2_missingness_structure.png")


# =============================================================================
# 3-4. Class balance and univariate separability (effect sizes)
# =============================================================================
def bootstrap_auc(y, x, n=N_BOOT):
    y, x = np.asarray(y), np.asarray(x)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], x[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def separability_table(df, imputed):
    rows = []
    mi = mutual_info_classif(imputed[FEATURES], imputed[TARGET], random_state=RANDOM_STATE,
                             discrete_features=[f == "pregnancies" for f in FEATURES])
    for f, mi_f in zip(FEATURES, mi):
        d = df[[f, TARGET]].dropna()
        pos, neg = d.loc[d[TARGET] == 1, f], d.loc[d[TARGET] == 0, f]
        pooled_sd = np.sqrt(((len(pos) - 1) * pos.var() + (len(neg) - 1) * neg.var())
                            / (len(pos) + len(neg) - 2))
        lo, hi = bootstrap_auc(d[TARGET], d[f])
        rows.append({
            "feature": f, "n_observed": len(d),
            "median_negative": neg.median(), "median_positive": pos.median(),
            "cohens_d": (pos.mean() - neg.mean()) / pooled_sd,
            "univariate_auc": roc_auc_score(d[TARGET], d[f]), "auc_ci_low": lo, "auc_ci_high": hi,
            "mannwhitney_p": stats.mannwhitneyu(pos, neg).pvalue,
            "spearman_rho_with_outcome": stats.spearmanr(d[f], d[TARGET])[0],
            "mutual_information_imputed": mi_f,
            "skewness": df[f].skew(), "excess_kurtosis": df[f].kurt(),
        })
    sep = pd.DataFrame(rows).set_index("feature").sort_values("univariate_auc", ascending=False)
    save_table(sep.round(4), "feature_separability.csv")
    return sep


def plot_balance_separability(df, sep):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.0), gridspec_kw={"width_ratios": [0.7, 1.3]})
    counts = df[TARGET].value_counts().sort_index()
    pct = 100 * counts / counts.sum()
    bars = ax1.bar(["Negative (0)", "Positive (1)"], counts.values, color=[NEG_C, POS_C], width=0.6)
    for b, n, p in zip(bars, counts.values, pct.values):
        ax1.text(b.get_x() + b.get_width() / 2, n + 10, f"{n}\n({p:.1f}%)", ha="center",
                 color=TEXT_1, fontsize=8)
    ax1.set_ylim(0, counts.max() * 1.25)
    ax1.set_ylabel("Number of patients")
    ax1.set_title(f"(a) Class balance ({counts[0] / counts[1]:.2f} : 1)", loc="left")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    s = sep.sort_values("univariate_auc")
    y = np.arange(len(s))
    ax2.axvline(0.5, ls="--", color="#999999", lw=1)
    ax2.text(0.505, -0.45, "chance", color=TEXT_2, fontsize=7)
    ax2.errorbar(s["univariate_auc"], y, xerr=[s["univariate_auc"] - s["auc_ci_low"],
                                               s["auc_ci_high"] - s["univariate_auc"]],
                 fmt="o", color="#1b64be", ms=5, capsize=2.5, lw=1.2)
    for yi, (f, r) in zip(y, s.iterrows()):
        ax2.text(r["auc_ci_high"] + 0.008, yi, f"d = {r['cohens_d']:.2f}", va="center",
                 fontsize=7, color=TEXT_2)
    ax2.set_yticks(y, [SHORT[f] for f in s.index])
    ax2.set_xlim(0.45, 0.9)
    ax2.set_xlabel("Single-feature ROC-AUC (95% bootstrap CI)")
    ax2.set_title("(b) Single-feature separability", loc="left")
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)
    fig.tight_layout(w_pad=2)
    savefig(fig, "E3_class_balance_separability.png")


def plot_distributions(df, sep):
    order = list(sep.index)                     # strongest separator first
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 2.75))
    for ax, f in zip(axes.ravel(), order):
        d = df[[f, TARGET]].dropna()
        discrete = f == "pregnancies"
        sns.histplot(data=d, x=f, hue=TARGET, ax=ax, stat="density", common_norm=False,
                     element="step", fill=True, alpha=0.22, kde=not discrete, discrete=discrete,
                     palette={0: NEG_C, 1: POS_C}, linewidth=0.9, legend=False,
                     bins=None if discrete else 22)
        for cls, c in [(0, NEG_C), (1, POS_C)]:
            ax.axvline(d.loc[d[TARGET] == cls, f].median(), color=c, lw=1, ls=":")
        r = sep.loc[f]
        ax.set_title(f"{SHORT[f]}\nAUC {r.univariate_auc:.2f} · d {r.cohens_d:.2f} · "
                     f"n {int(r.n_observed)}", fontsize=7.5)
        ax.set_xlabel(PRETTY[f], fontsize=7.5)
        ax.set_ylabel("")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=NEG_C, alpha=0.6),
               plt.Rectangle((0, 0), 1, 1, color=POS_C, alpha=0.6),
               plt.Line2D([], [], color=TEXT_2, ls=":", lw=1)]
    fig.legend(handles, ["Negative (0)", "Positive (1)", "Class median"], loc="upper center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=1.2)
    savefig(fig, "E4_distributions_by_outcome.png")


# =============================================================================
# 5. Rank correlation
# =============================================================================
def plot_correlation(df):
    # Spearman: robust to the skew (insulin 2.1, pedigree 1.9) and outliers seen in E4;
    # computed on pairwise-complete observations so no imputed value influences it.
    corr = df[FEATURES + [TARGET]].corr(method="spearman")
    save_table(corr.round(3), "spearman_correlation.csv")
    save_table(df[FEATURES + [TARGET]].corr(method="pearson").round(3), "pearson_correlation.csv")
    labels = [SHORT[c] for c in corr.columns]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=DIVERGING, vmin=-1, vmax=1, center=0,
                square=True, linewidths=1.5, linecolor="white", xticklabels=labels,
                yticklabels=labels, ax=ax, annot_kws={"size": 7},
                cbar_kws={"label": "Spearman ρ", "shrink": 0.75})
    ax.set_title("Spearman rank correlation (pairwise-complete)", loc="left")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, "E5_spearman_correlation.png")
    return corr


# =============================================================================
# 6. Imputation sanity check
# =============================================================================
def plot_imputation_check(df, imputed):
    cols = ["insulin", "skin_thickness", "blood_pressure", "glucose"]
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 1.9))
    rows = []
    for ax, f in zip(axes, cols):
        miss = df[f].isna()
        obs, imp = df.loc[~miss, f], imputed.loc[miss, f]
        clip = (obs.min(), obs.max())       # no density outside the physiological range seen
        sns.kdeplot(obs, ax=ax, color="#999999", fill=True, alpha=0.35, lw=1, label="Observed", clip=clip)
        sns.kdeplot(imp, ax=ax, color="#00a888", lw=1.6, label="MICE-imputed", clip=clip)
        ax.set_title(f"{SHORT[f]} (n={miss.sum()})\nSD {obs.std():.0f} → {imp.std():.0f}",
                     fontsize=7.5)
        ax.set_xlabel(PRETTY[f], fontsize=7.5)
        ax.set_ylabel("")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=7)
        rows.append({"feature": f, "n_imputed": int(miss.sum()), "observed_median": obs.median(),
                     "imputed_median": imp.median(), "observed_sd": obs.std(), "imputed_sd": imp.std()})
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    savefig(fig, "E6_imputation_check.png")
    save_table(pd.DataFrame(rows).set_index("feature").round(2), "imputation_check.csv")


def plot_correlation_and_imputation(df, imputed):
    """Report Figure 4: Spearman matrix (left) next to the imputation check (right, 2x2)."""
    fig = plt.figure(figsize=(FULL_W, 2.75))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.75, 0.62, 0.62], wspace=0.3, hspace=0.9,
                          left=0.1, right=0.99, top=0.86, bottom=0.2)
    ax = fig.add_subplot(gs[:, 0])
    corr = df[FEATURES + [TARGET]].corr(method="spearman")
    short = {"pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Diastolic BP",
             "skin_thickness": "Skin", "insulin": "Insulin", "bmi": "BMI",
             "diabetes_pedigree": "Pedigree", "age": "Age", "outcome": "Outcome"}
    # strictly-lower triangle: the diagonal (all 1.00) carries no information
    sub = corr.iloc[1:, :-1]
    mask = np.triu(np.ones_like(sub, dtype=bool), k=1)
    annot = sub.map(lambda v: f"{v:.2f}".replace("0.", ".", 1))
    sns.heatmap(sub, mask=mask, annot=annot, fmt="", cmap=DIVERGING, vmin=-1, vmax=1, center=0,
                linewidths=1, linecolor="white", cbar=False, ax=ax, annot_kws={"size": 6.8},
                xticklabels=[short[c] for c in sub.columns], yticklabels=[short[c] for c in sub.index])
    ax.tick_params(labelsize=7, length=0)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title("(a) Spearman rank correlation (ρ)", loc="left", fontsize=8.5)

    cols = ["insulin", "skin_thickness", "blood_pressure", "glucose"]
    for i, f in enumerate(cols):
        a = fig.add_subplot(gs[i // 2, 1 + i % 2])
        miss = df[f].isna()
        obs, imp = df.loc[~miss, f], imputed.loc[miss, f]
        clip = (obs.min(), obs.max())
        sns.kdeplot(obs, ax=a, color="#999999", fill=True, alpha=0.35, lw=0.9, label="Observed", clip=clip)
        sns.kdeplot(imp, ax=a, color="#00a888", lw=1.4, label="MICE-imputed", clip=clip)
        a.set_title(f"{short[f]} (n={miss.sum()})\nSD {obs.std():.0f} \u2192 {imp.std():.0f}", fontsize=7)
        a.set_xlabel("")
        a.set_ylabel("")
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.tick_params(labelsize=6.5)
        if i == 0:
            h, lab = a.get_legend_handles_labels()
            a.text(-0.05, 1.55, "(b) Observed vs imputed", transform=a.transAxes, fontsize=8.5,
                   fontweight="bold")
    fig.legend(h, lab, loc="lower right", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.99, 0.0))
    savefig(fig, "E7_correlation_and_imputation.png")


# =============================================================================
def main():
    print("=== Data-quality audit & EDA ===")
    raw = load_raw()
    df, _ = clean(raw, verbose=False)
    imputed = impute_mice(df)            # EDA/reference only; models impute inside CV folds

    audit = cell_audit(raw, df)
    print("\nCell audit:\n" + audit.to_string())
    plot_audit(audit, len(raw), len(df))

    miss, mar, summary = missingness_tables(df)
    print("\nMissingness vs outcome:\n" + miss.round(3).to_string())
    print("\nMissingness summary:", summary)
    print("\nMAR check (p < 0.05 means missingness depends on that observed feature):\n"
          + mar.round(4).to_string(index=False))
    plot_missingness(df, miss, summary)

    sep = separability_table(df, imputed)
    print("\nFeature separability:\n" + sep.round(3).to_string())
    plot_balance_separability(df, sep)
    plot_distributions(df, sep)

    corr = plot_correlation(df)
    print("\nSpearman with outcome:\n" + corr[TARGET].drop(TARGET).sort_values(ascending=False)
          .round(3).to_string())

    plot_imputation_check(df, imputed)
    plot_correlation_and_imputation(df, imputed)

    # The two impossible ages: what did MICE estimate for them?
    bad_age_rows = df.index[df["age"].isna()]
    save_table(pd.DataFrame({"pregnancies": df.loc[bad_age_rows, "pregnancies"],
                             "imputed_age": imputed.loc[bad_age_rows, "age"].round(1)}),
               "impossible_age_rows.csv")
    print("\nImputed ages for the two impossible-age rows:\n",
          imputed.loc[bad_age_rows, ["pregnancies", "age"]].round(1).to_string())
    print("\nDone: figures in figures/eda/, tables in outputs/eda/.")


if __name__ == "__main__":
    main()
