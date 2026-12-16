# Diabetes classification: cleaning, EDA, Random Forest vs XGBoost

All numbers below come from running `python diabetes_pipeline.py` from the repository root (seed 42).
Every figure is in `figures/` and every table is in `outputs/`.

---

## 1. Data cleaning

**Principle:** a badly formatted value is still a value, so it gets **converted**, not dropped.
A value becomes `NaN` only when it is genuinely unknown, and those values are **imputed**, not deleted.
The only rows removed are 8 exact duplicates (copies of existing patients).

### Cleaning steps

| # | Step | What was found | What was done | Cells |
|---|------|----------------|---------------|------:|
| 1 | Header | Row 1 blank; names had stray spaces (`' Age '`, `'Pregnancies '`) | Read with `header=1`, stripped names, renamed to snake_case | – |
| 2 | Units in text | `116 mg/dL`, `74 mmHg`, `28.1 kg/m2` | Removed the unit, kept the number | 191 |
| 3 | Decimal commas | `0,351`, `43,1` (European format) | `,` → `.` | 109 |
| 4 | Quoted / text numbers | `"2"`, `"0.627"`, numbers stored as text | Removed the quotes and cast to float | 89 |
| 5 | Number words | Insulin `zero` | → 0 (then handled in step 8) | 16 |
| 6 | Missing tokens | `?`, `missing`, blank cells | → `NaN` | 69 tokens + 79 blanks |
| 7 | Target labels | 10 spellings: `0/1`, `Yes/No`, `true/false`, `Pos/Neg`, `Positive/Negative` | Mapped to 1/0 (script fails if a label can't be mapped) | 220 |
| 8 | Duplicates | 8 identical rows, found **after** normalisation (`'0,258'` = `0.258`) | Removed | 8 rows |
| 9 | Disguised missing zeros | Glucose, BP, skin thickness, insulin and BMI cannot be 0 in a living patient | 0 → `NaN` (pregnancies = 0 is valid, kept) | 638 |
| 10 | Sentinel code | Blood pressure `-999` | → `NaN` | 9 |
| 11 | Impossible ages | `-25` and `500` | → `NaN` (row kept) | 2 |

Full per-column log: `outputs/cleaning_log.csv`.

### Before / after summary

| Column | Before: dtype | Before: non-numeric text | Before: min / max | After: missing (NaN) | After: min / median / max |
|---|---|---:|---|---:|---|
| pregnancies | object | 68 | 0 / 17 | 25 (3.3%) | 0 / 3 / 17 |
| glucose | object | 85 | 0 / 199 | 39 (5.1%) | 44 / 117 / 199 |
| blood_pressure | object | 71 | **-999** / 122 | 63 (8.2%) | 24 / 72 / 122 |
| skin_thickness | int64 | 0 | 0 / 99 | 227 (29.6%) | 7 / 29 / 99 |
| insulin | object | 16 | 0 / 846 | 410 (53.4%) | 14 / 126 / 846 |
| bmi | object | 106 | 0 / 67.1 | 30 (3.9%) | 18.2 / 32.25 / 67.1 |
| diabetes_pedigree | object | 119 | 0.078 / 2.42 | 0 | 0.078 / 0.37 / 2.42 |
| age | int64 | 0 | **-25 / 500** | 2 (0.3%) | 21 / 29 / 81 |
| outcome | object | 220 | – | 0 | 0/1 |
| **Shape** | 776 × 9 | | | **768 × 9** | |

(Full tables: `outputs/summary_before.csv`, `outputs/summary_after.csv`.)

### How the missing values are handled

- **Method: MICE-style iterative imputation** (`sklearn.impute.IterativeImputer`). Each feature with gaps is predicted
  from all the other features, and the process repeats until the estimates settle. This is better than filling with
  the mean or median because it keeps the relationships between features. For example, insulin is strongly related to
  glucose (r = 0.56) and skin thickness to BMI (r = 0.65).
- **Missing-indicator columns** (`add_indicator=True`). Insulin (53% missing) and skin thickness (30%) are probably
  *not* missing at random: they were most likely not measured for some patients. A 0/1 "was missing" flag lets the
  model use that information.
- **No leakage.** The imputer sits **inside the model pipeline**, so it is fitted only on the training rows of each
  split and CV fold. If it were fitted on the whole dataset first, information from the test set would leak into
  training.
- `data/diabetes_clean.csv` keeps the NaNs (this is what the models use). `data/diabetes_clean_imputed.csv` is a
  fully imputed copy for reference.

---

## 2. Exploratory data analysis

| Figure | What it shows |
|---|---|
| `01_class_balance.png` | **500 negative (65.1%) vs 268 positive (34.9%)**, about 1.9 : 1. This is moderately imbalanced. A model that always predicts "negative" would still be 65% accurate, so accuracy is a misleading score here. |
| `02_missing_values.png` | Insulin (53%) and skin thickness (30%) have most of the gaps; all other features have under 10%. This is why imputation and missing indicators matter more than simply dropping rows. Dropping incomplete rows would have left only 300 of 768 patients (61% of the data lost). |
| `03_feature_distributions.png` | **Glucose separates the classes best**: positives sit about 35 mg/dL higher (median 140 vs 107). BMI, age and pregnancies are also shifted upward for positives. Blood pressure overlaps almost completely, so it is a weak predictor. Insulin (skew 2.1), pedigree (1.9) and age (1.1) are right-skewed. Tree models don't need these transformed. |
| `04_feature_boxplots_by_outcome.png` | Gives the same message as medians and outliers. The long upper tails in insulin, pedigree and skin thickness (99 mm) are extreme but physiologically possible, so they were kept rather than clipped. |
| `05_correlation_heatmap.png` | Correlation with outcome: **glucose 0.50**, BMI 0.32, insulin 0.31, skin thickness 0.26, age 0.24, pregnancies 0.21, BP 0.18, pedigree 0.17. Between features: age–pregnancies 0.53, BMI–skin thickness 0.65, glucose–insulin 0.56. This is moderate redundancy, which tree ensembles handle well. No feature correlates negatively with the outcome. |

---

## 3. Models and the effect of split size

Both models run in `Pipeline([IterativeImputer(add_indicator=True), classifier])`. The splits are stratified (same
35% positive rate in train and test) with `random_state=42`. Default hyperparameters are used here and tuning comes in
§4. The threshold is 0.5.

| Split | Model | n train / test | Train F1 | Test accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 80/20 | Random Forest | 614 / 154 | 1.00 | 0.727 | 0.615 | 0.593 | 0.604 | 0.803 | 0.674 |
| 80/20 | XGBoost | 614 / 154 | 1.00 | 0.734 | 0.623 | 0.611 | 0.617 | 0.809 | 0.673 |
| 70/30 | Random Forest | 537 / 231 | 1.00 | 0.740 | 0.652 | 0.556 | 0.600 | 0.820 | 0.696 |
| 70/30 | XGBoost | 537 / 231 | 1.00 | 0.727 | 0.629 | 0.543 | 0.583 | 0.799 | 0.641 |

**Plain-language reading.** Both models are right about 3 times out of 4. With default settings, however, they find
only **55–61% of the diabetic patients**: roughly 4 in 10 positive cases are missed. A training F1 of 1.00 against a
test F1 of about 0.60 means the default models have **memorised** the training data (overfitting). Tuning addresses
this.

### How split size affects performance

There are two opposing effects:

1. **More training data (80/20)** → the model sees about 77 more patients → usually slightly better learning.
2. **Bigger test set (70/30)** → the score is measured on 231 instead of 154 patients → **more reliable**, less noisy
   estimate.

With one seed, the 70/30 split looks *better* for Random Forest on ROC-AUC (0.820 vs 0.803). That is mostly
**luck of the draw**, not a real effect. To check, the script repeats each split with 30 different random seeds
(`06_split_size_stability.png`, `outputs/split_stability.csv`):

| Model | Split | Test F1 mean ± sd | ROC-AUC mean ± sd |
|---|---|---|---|
| Random Forest | 80/20 | 0.631 ± 0.043 | 0.826 ± 0.028 |
| Random Forest | 70/30 | 0.635 ± 0.039 | 0.827 ± 0.021 |
| XGBoost | 80/20 | 0.607 ± 0.044 | 0.789 ± 0.030 |
| XGBoost | 70/30 | 0.610 ± 0.034 | 0.793 ± 0.021 |

- **Average performance is essentially the same** for both split sizes (differences of 0.001–0.004). With 768
  patients, the extra 10% of training data barely changes what the model learns.
- **The 70/30 scores vary less** (sd 0.021 vs 0.028–0.030 for AUC), because a larger test set gives a steadier
  measurement.
- **The variation between seeds (±0.04 F1) is about 10× larger than the difference between split sizes.** Two
  people using different seeds could see F1 anywhere from about 0.55 to 0.70 for the *same* model.

*For a non-technical reader:* think of the test set as an exam. A longer exam (70/30) gives a fairer grade, even if
the student studied slightly less (less training data). On a dataset this small, the length of the exam matters more
than the extra study time. Which questions happen to land on the exam (the random seed) matters most of all. That is
why the final model is chosen with cross-validation, not with one split.

---

## 4. Evaluation metric and tuning

### Which metric matters most: F1 of the positive (diabetic) class

- **Accuracy is ruled out.** With 65% negatives, predicting "no diabetes" for everyone scores 65% accuracy and helps
  no one.
- **Recall matters most clinically.** A missed diabetic (false negative) goes untreated, which costs more than a
  false alarm that leads to a cheap follow-up test. But **recall alone cannot be the tuning target**: a model that
  labels everyone positive gets 100% recall.
- **F1 = harmonic mean of precision and recall for the positive class.** It focuses on the minority class, ignores
  the large pool of easy true negatives that inflates accuracy, and only rewards a model that catches diabetics
  *without* flooding the clinic with false alarms. It is used as the **CV optimisation target**.
- ROC-AUC and PR-AUC are also reported, as threshold-free checks of how well each model ranks patients.

### Tuning setup

`RandomizedSearchCV`, 30 candidates × **5-fold stratified CV** on the training set of each split, `scoring="f1"`.
Imbalance is handled inside the search: `class_weight` for RF and `scale_pos_weight` (up to 500/268 = 1.87) for
XGBoost. Search spaces cover tree depth, leaf size, feature subsampling and the number of trees. XGBoost also
searches learning rate, row/column subsampling, `gamma`, `min_child_weight` and L2 regularisation.

### Results (test sets, threshold 0.5)

| Split | Model | CV F1 (mean ± sd) | Baseline test F1 | **Tuned test F1** | Recall | Precision | Specificity | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 80/20 | Random Forest | 0.687 ± 0.029 | 0.604 | **0.656** | 0.759 | 0.577 | 0.700 | 0.721 | 0.814 | 0.695 |
| 80/20 | XGBoost | 0.688 ± 0.025 | 0.617 | 0.645 | 0.741 | 0.571 | 0.700 | 0.714 | 0.813 | 0.698 |
| 70/30 | Random Forest | 0.663 ± 0.063 | 0.600 | **0.674** | 0.765 | 0.602 | 0.727 | 0.740 | 0.836 | 0.727 |
| 70/30 | XGBoost | 0.659 ± 0.059 | 0.583 | 0.625 | 0.679 | 0.579 | 0.733 | 0.714 | 0.822 | 0.713 |

Best hyperparameters (`outputs/best_hyperparameters.csv`):
- **Random Forest:** `class_weight="balanced"`, `max_features="log2"`, `min_samples_leaf` 8–10, `max_depth` 10–14,
  300 trees. The larger leaves and the depth cap stop the memorisation seen in the baseline.
- **XGBoost (80/20):** very shallow trees (`max_depth=2`), slow learning (`learning_rate≈0.015`, 367 trees),
  `scale_pos_weight=1.87`, `gamma≈1.8`, and row/column subsampling. All of these regularise the model heavily.

**What tuning achieved.** Recall rose from about 0.55–0.61 to **0.68–0.77**. The tuned Random Forest now catches
**41 of 54** diabetics in the 80/20 test set (62 of 81 in the 70/30 set), against about 32 of 54 before. The cost is
a small drop in accuracy (about 0.73 → 0.72) and more false alarms (30 of 100 healthy patients flagged). For a
screening tool, that is the right trade.

Figures: `07_confusion_matrices.png` (all four tuned models) and `08_roc_curves.png` (both models on each split).
The two ROC curves almost overlap on the 80/20 split (AUC 0.814 vs 0.813). On the 70/30 split, RF is slightly better
(0.836 vs 0.822).

### Recommended model: **tuned Random Forest**

- It gives the **best test F1 on both splits** (0.656 and 0.674) and the highest recall (0.76–0.77), which is the
  error type that matters most here.
- CV F1 is a tie with XGBoost (0.675 vs 0.673 averaged), so the models are close. RF wins on held-out data and also
  ranked patients better across all 30 random seeds in §3 (mean ROC-AUC 0.83 vs 0.79 with default settings).
- It is simpler to tune and less sensitive to its hyperparameters, which is valuable for a 768-row dataset.
- Feature importance (`09_feature_importance.png`) ranks glucose first, then insulin, BMI and age, which matches the
  EDA. *Caveat:* insulin is about 53% imputed, largely from glucose, so part of its importance is borrowed from
  glucose.

**Honest caveat:** the RF–XGBoost gap (about 0.01–0.05 F1) is within the ±0.04 seed-to-seed noise measured in §3.
On this data the two are practically equivalent. RF is the safer and simpler choice, not a dramatically better one.

### Possible next steps
- Tune the **decision threshold** (e.g. pick the threshold that gives 85% recall on CV predictions) instead of using
  0.5.
- Use repeated stratified k-fold (e.g. 5×10) for a tighter model comparison.
- Try `sample_posterior=True` multiple imputation to reflect the uncertainty in imputed insulin values.

---

## Files

```
diabetes_pipeline.py   complete end-to-end script (cleaning → EDA → models → tuning)
clean_data.py          cleaning step on its own
requirements.txt
data/MLNN_assignment_data_2026A.xlsx      input (not modified)
data/diabetes_clean.csv                   cleaned, NaNs kept
data/diabetes_clean_imputed.csv           cleaned + MICE-imputed (reference)
figures/01 … 09 *.png
outputs/*.csv                             cleaning log, before/after summaries, all result tables
```
