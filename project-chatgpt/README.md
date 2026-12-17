# Diabetes Classification (ChatGPT)

Single-script diabetes classification workflow, as produced by ChatGPT during
the conversation recorded in `../chatgpt_chat.pdf`
(https://chatgpt.com/share/6b1ed040-4f20-83e9-9bae-763bef5d5f50). Extracted
here from the chat transcript so it can be run directly, alongside the
separate Claude-produced codebase in `../project-claude/`.

## Setup

```bash
pip install -r requirements.txt
```

Input data must be present at `data/MLNN_assignment_data_2026A.xlsx`
(sheet `Data`, header on row 2, as in the original assignment file).

## Run

```bash
python diabetes_classification.py
```

The script cleans the raw Excel file, runs EDA, trains a Random Forest and
an XGBoost classifier on stratified 80/20 and 70/30 splits (seed 42), tunes
both with `GridSearchCV` (5-fold stratified CV, optimising recall on the
positive class), and writes everything below in one run.

## Outputs

- `outputs/cleaning_summary.csv` — missing/zero-coded value counts per feature, before and after cleaning
- `outputs/cleaned_diabetes_data.csv` — cleaned (not imputed) dataset
- `outputs/model_results.csv` — baseline + tuned metrics for both models and both splits
- `figures/class_balance.png` — outcome class balance
- `figures/distribution_*.png` — one distribution plot per feature, split by outcome
- `figures/correlation_heatmap.png` — Pearson correlation heatmap
- `figures/confusion_<model>_<split>.png`, `figures/roc_<model>_<split>.png` — confusion matrix and ROC curve per tuned model/split

Models are not pickled to disk — the script fits them in-memory per run.
`figures/` and `outputs/` are created automatically if missing.

## Note on reproducing this script

This script is text extracted from the ChatGPT transcript, not an artifact
ChatGPT itself finished running — the transcript shows its own sandbox
execution being interrupted mid-`GridSearchCV` (`KeyboardInterrupt`), so the
figures/metrics in the report were not necessarily verified end-to-end by
ChatGPT before being summarised. Run it yourself to confirm the numbers.
