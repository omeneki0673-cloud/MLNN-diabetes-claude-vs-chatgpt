# Prompts used to draft the report (Claude)

1. I've run both the Claude and ChatGPT pipelines on the same diabetes
   dataset and have the cleaning logs, EDA figures, and tuned model results
   from each. Help me draft a report comparing them for my MLNN assignment.
   It needs five sections: dataset and dataset exploration, model
   architecture and implementation, performance of the models, performance
   of the genAI tools, and insights/challenges. Max 6 pages, 12pt font. I'll
   give you the numbers for each section as we go.

2. Here's what each tool did differently when cleaning the data: Claude
   caught a -999 sentinel in blood pressure, ages of -25 and 500, and 8 exact
   duplicate rows, and used iterative imputation; ChatGPT fixed formats and
   impossible zeros but left the -999, the bad ages, and the duplicates in
   its cleaned file, using median imputation instead. Write the "Dataset and
   dataset exploration" section covering the problems found, how each tool
   cleaned them, and the EDA findings (class balance 65/35, glucose as the
   strongest correlate at 0.50, right-skewed insulin and pedigree, blood
   pressure barely separating the classes).

3. For the model section: both pipelines use a Random Forest and XGBoost in
   a scikit-learn pipeline with imputation refit per CV fold, split 80/20 and
   70/30 with seed 42. Claude tuned with randomised search over 5-fold CV;
   ChatGPT used a small grid search (16 RF combinations, 4 XGBoost
   combinations with learning rate fixed at 0.05). I also repeated each
   split over 30 random seeds to see whether 80/20 vs 70/30 actually matters
   — the split means differ by at most 0.004 F1, versus about ±0.04 from
   seed alone. Write that up, and explain why F1 on the positive class is
   the right metric here rather than accuracy or recall alone.

4. Here are the tuned test-set numbers from both pipelines [pasted the two
   results tables]. Write the "performance of the models" section: which
   model won on each split, how much tuning improved recall, and what the
   confusion matrices and feature importances show.

5. I compared the two tools task by task: dataset modification, model
   implementation, final performance, reproducibility (I reran both scripts
   on a clean install), and how each explained its results. Build a
   comparison table with a "better" column per task and a short paragraph
   on why Claude edged ahead on the cleaning step specifically, since that's
   the step that most affects whether the results are trustworthy at all.

6. Write the insights section: cover that neither tool was told about the
   -999 code or the impossible ages, that ChatGPT's first run was
   interrupted and it quietly narrowed its XGBoost grid without flagging
   this in its summary, that single train/test splits aren't reliable
   evidence with under 800 rows, and that one structured five-task prompt
   worked without needing any repeated or fix-up prompts.

7. Tighten the whole report to fit 6 pages at 12pt, add a short references
   list for Random Forest, XGBoost, scikit-learn, the original dataset
   source, and iterative imputation, and put my name, student ID, and the
   GitHub repo link on the first page.
