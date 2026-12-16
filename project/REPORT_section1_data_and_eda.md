# 1. Dataset and Exploratory Data Analysis

<!-- Target length: ~2 pages at 12 pt, including Table 1 and Figures 1-4.
     Every number below is produced by `python eda_analysis.py` (tables in outputs/eda/). -->

## 1.1 Dataset

The workbook holds 776 records of adult female patients with eight numeric clinical predictors (pregnancies, plasma
glucose, diastolic blood pressure, triceps skin-fold thickness, 2-h serum insulin, BMI, diabetes pedigree function,
age) and a binary diabetes outcome. Its structure matches the widely used Pima Indians Diabetes dataset. That
population is narrow (one ethnic group, women aged 21 or over), so any model trained here should not be assumed to
generalise to other populations without revalidation. This limitation is ethical as well as statistical.

## 1.2 Data cleaning: convert, don't discard

The guiding rule was that **a badly formatted value is still information**. Formatting problems were repaired.
Only values that were genuinely unknown became `NaN`, and those were imputed rather than deleted. All rules live in
one function (`clean_data.py`), are applied identically by both pipelines, and every repair is counted in a log.
Table 1 summarises the audit.

**Table 1.** Data-quality issues found and how each was resolved (cell counts after de-duplication).

| Issue (columns affected) | Example | Action | Cells |
|---|---|---|---:|
| Units embedded in text (glucose, BP, BMI) | `116 mg/dL`, `74 mmHg`, `28.1 kg/m2` | Unit stripped, number kept | 189 |
| European decimal comma (BMI, pedigree) | `0,351`, `43,1` | `,` → `.` | 107 |
| Numbers stored as quoted text (pregnancies, pedigree) | `"2"`, `"0.627"` | Quotes removed, cast to float | 77 |
| Number written as a word (insulin) | `zero` | → 0, then treated as below | 16 |
| Inconsistent target labels | `Yes/No`, `Pos/Neg`, `true/false`, `Positive/Negative` | Mapped to 1/0; script stops on any unmapped label | 217 |
| Missing tokens and blanks (5 columns) | `?`, `missing`, empty | → `NaN` | 147 |
| Physiologically impossible zeros (glucose, BP, skin, insulin, BMI) | BMI = 0 | → `NaN` (a zero pregnancy count is valid and kept) | 638 |
| Sentinel code (BP) | `-999` | → `NaN` | 9 |
| Impossible ages | `-25`, `500` | → `NaN`, row kept | 2 |
| Exact duplicate records | last 8 records repeat earlier patients | Removed | 8 rows |

Three decisions need justifying:

- **No row was dropped for a formatting reason.** 587 cells (including the target labels) were recovered, and the
  only rows removed are 8 appended exact duplicates (776 → 768). Duplicates were removed *before* splitting.
  Otherwise the same patient could land in both the training and test sets and inflate test scores (leakage).
- **The impossible ages were not "fixed" by guessing.** Flipping −25 to 25 is tempting, but that record has 15
  pregnancies, which makes age 25 implausible. Reading 500 as 50 is equally unverifiable. Both were set to `NaN`
  and imputed from the patient's other attributes: MICE estimated 48.9 and 47.6 years. This shows that an
  "obvious" manual fix can be badly wrong.
- **Zeros were treated as missing, not as measurements.** A living patient cannot have a glucose, BMI or blood
  pressure of 0. Leaving 363 insulin zeros in place would have told the models that half the cohort secretes no
  insulin.

## 1.3 How much is missing, and why it matters

After cleaning, 796 of 6,144 feature cells (13%) are missing. They are concentrated in insulin (53.4%) and skin
thickness (29.6%) (Figure 1a). **Complete-case analysis would keep only 300 of 768 patients (39%)**, throwing away
61% of the data, so imputation is essential.

The missingness is structured, not random. Every patient missing skin thickness is also missing insulin (227 of 227;
Figure 1b), which points to a measurement-protocol cause. Two tests characterise the mechanism:

- **Missingness is not significantly related to the outcome** (χ² test, all p ≥ 0.17).
- **It is strongly related to other observed features.** Patients without an insulin measurement are older (median
  32 vs 27 years), have more pregnancies (4 vs 2) and a lower pedigree score (0.31 vs 0.45); Mann-Whitney U,
  p < 0.001 for each.

The data are therefore **Missing At Random (MAR)**, not completely at random. This has two consequences:

1. Complete-case analysis would be **biased** as well as wasteful, because it would over-represent younger,
   low-parity patients.
2. Mean or median filling would ignore the dependence on other features. The appropriate method is
   **multivariate imputation by chained equations** (MICE; scikit-learn `IterativeImputer`), which predicts each
   incomplete feature from all the others.

A binary "was-missing" indicator is also appended for each incomplete feature, so the models can use the
measurement pattern itself.

The imputer is placed **inside** the model pipeline, so it is fitted on training folds only and never sees the test
data. Figure 4 (right) checks its output. The imputed values fall in the observed physiological range, but their
spread is narrower: insulin SD falls from 120 to 67 µU/ml. This is the known variance-shrinkage of single
deterministic imputation. It makes insulin look more predictable than it is, so later conclusions about insulin's
importance are stated with that caveat.

## 1.4 Exploratory analysis

**Class balance (Figure 2a).** There are 500 negatives and 268 positives (65.1% vs 34.9%, a ratio of 1.87 : 1). This
is moderate imbalance: a classifier that always predicts "no diabetes" scores 65.1% accuracy while detecting nobody.
Accuracy is therefore unsuitable as the main metric. All splits are **stratified**, and class weighting
(`class_weight`, `scale_pos_weight` = 1.87) is included in tuning.

**Feature separability (Figures 2b and 3).** Each feature was scored on its own using the ROC-AUC it achieves as a
single predictor (with a 2,000-sample bootstrap 95% CI) and Cohen's d.

- **Glucose dominates:** AUC 0.80 [0.76, 0.83], d = 1.22, a very large effect. The diabetic median is 140.5 mg/dL
  against 107.
- **Insulin, BMI and age** form a second tier (AUC 0.69-0.73).
- **Pregnancies, blood pressure and pedigree** are weak alone (AUC ≈ 0.61; the CIs still exclude 0.5).
- Every feature differs between the classes (Mann-Whitney p < 10⁻⁶).
- **No single feature separates the classes cleanly:** the class distributions overlap heavily in Figure 3. The
  signal therefore lies in *combinations* of features, which motivates ensemble models that learn interactions.

**Distribution shape (Figure 3).** Insulin (skew 2.1, kurtosis 6.2), pedigree (1.9) and age (1.1) are strongly
right-skewed, with long upper tails (the IQR rule flags 22 insulin and 29 pedigree values). These values are extreme
but clinically possible, so they were **kept**: removing them would discard the high-risk patients the model most
needs to recognise.

**Correlation (Figure 4, left).** Spearman rank correlation is used because it is robust to the skew and outliers
above, and it is computed on pairwise-complete data so that no imputed value affects it.

- **Three redundant pairs:** BMI-skin thickness (ρ = 0.68), glucose-insulin (0.65) and age-pregnancies (0.60).
  These are physiologically expected, and they are also what makes MICE effective: the missing insulin and skin
  values are predicted largely from glucose and BMI.
- **No pair is so strongly correlated (|ρ| > 0.8) that a feature had to be removed.** Tree ensembles are
  insensitive to this level of collinearity.
- **All eight features correlate positively with the outcome,** glucose most strongly (ρ = 0.49).

## 1.5 Implications for modelling

The EDA fixes several downstream design choices:

| EDA finding | Modelling decision |
|---|---|
| Class imbalance (1.87 : 1) | Stratified splits; F1 and PR-AUC rather than accuracy; class weighting |
| Missing values are MAR, 61% of rows incomplete | MICE imputation fitted inside each CV fold, plus missing-value indicators |
| Duplicate records | Removed before any split |
| Skewed features, plausible outliers | Kept untransformed: Random Forest and XGBoost split on rank order, so they are invariant to monotonic transforms and need no scaling |
| Signal spread across several weak features | Ensembles that model feature interactions |

The cleaned table is model-agnostic. A gradient-trained neural network such as a multilayer perceptron, by
contrast, would need standardised inputs and a log transform of insulin and pedigree, because unscaled, heavy-tailed
inputs slow and destabilise gradient descent. Tree ensembles avoid this requirement, which is one reason they are
well suited to small tabular clinical datasets like this one.

---

### Figures (files in `figures/eda/`, generated by `python eda_analysis.py`)

- **Figure 1** – `E2_missingness_structure.png`: (a) % missing per feature after cleaning, with the χ² p-value for
  missingness against outcome; (b) missingness matrix (rows sorted by pattern), showing that skin-thickness
  missingness is nested inside insulin missingness and that only 300 rows are complete.
- **Figure 2** – `E3_class_balance_separability.png`: (a) class counts; (b) single-feature ROC-AUC with 95%
  bootstrap CIs and Cohen's d.
- **Figure 3** – `E4_distributions_by_outcome.png`: class-conditional distributions of every feature (observed values
  only), ordered by separability; dotted lines show class medians.
- **Figure 4** – left: `E5_spearman_correlation.png`, Spearman correlation matrix; right: `E6_imputation_check.png`,
  observed vs MICE-imputed distributions.
- *Optional, replacing Table 1 if space allows:* `E1_data_quality_audit.png`, the cell-level audit as a stacked bar
  per column.
