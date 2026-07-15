# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

This is a data science coursework repository, not a software application. It currently contains only the
assignment brief, the raw dataset, a variable dictionary, and a report template — no code has been written
yet. The eventual deliverable is a notebook/script implementing a regression analysis, plus a filled-in
report based on the provided template.

## Files in this repository

- `ames_housing_regression_assignment.pdf` — the assignment brief. This is the authoritative source for
  requirements; read it before doing any modeling work (summary below).
- `AmesHousing-1.csv` — the dataset. 2,925 rows × 82 columns. Target column is `SalePrice`. Includes an
  `Order` (row index) and `PID` (parcel ID) column that are identifiers, not predictors, and should be
  dropped before modeling. Mix of numeric and categorical (mostly ordinal quality/condition ratings and
  nominal type/style fields) columns, several with missing values encoded as the literal string `NA`
  (e.g. `Alley`, `Bsmt Qual`, `Fireplace Qu`, `Pool QC`, `Fence`, `Misc Feature`, `Garage Type`) — for most
  of these, `NA` means "feature not present" rather than a truly missing value, so treat imputation
  decisions carefully per-column.
- `AmesHousing variables.pdf` — data dictionary describing every column and its allowed values.
- `ames_housing_report_template-1.docx` — required report template (see structure below). The final
  report must follow these sections in order.

## Assignment requirements

Build and compare regression models predicting `SalePrice` on the Ames Housing data. Required steps, in
order:

1. Identify the response, numeric predictors, categorical predictors, and variables with missing values.
2. Split into train/test sets.
3. Build a preprocessing pipeline: median imputation (numeric), most-frequent imputation (categorical),
   one-hot encoding (categorical), scaling where appropriate.
4. Engineer 2–4 new features with a justification for each (examples given in the brief: `HouseAge`,
   `RemodAge`, `TotalBaths`, `TotalSF`, `HasGarage`, `HasBasement`).
5. Fit/evaluate a baseline linear regression with 5-fold cross-validation.
6. Fit and tune ridge regression and lasso via cross-validation.
7. Fit and tune principal components regression (PCR) and partial least squares (PLS) via cross-validation.
8. Compare all models on RMSE (primary), MAE, and R².
9. Select a final model using either lowest mean CV RMSE or the one-standard-error (1-SE) rule — the
   choice must be justified in the report.
10. Refit the selected model on the full training set and evaluate on the test set.
11. Interpret the final model and summarize key findings.

Submission = one notebook or script containing all code, a model comparison table, tuning results for
ridge/lasso/PCR/PLS, a final train/test performance summary, and the completed report.

## Report template structure

`ames_housing_report_template-1.docx` expects these sections, in this order — when writing the report,
match this structure exactly rather than inventing a different layout:

1. Data and Objective
2. Variable Identification (numeric vars, categorical vars, dropped vars + why)
3. Preprocessing Summary
4. Engineered Features (table: feature, formula, justification)
5. Model Comparison Table (both min-CV-MSE and 1-SE selections, per model)
6. Tuning Results — one subsection each for Ridge, Lasso, PCR, PLS (tuning grid, tuning plot, min-CV
   selection, 1-SE selection, corresponding CV MSE, short interpretation)
7. Final Train and Test Performance (MSE/RMSE/MAE/R² for train and test)
8. Short Model Summary
9. Final Model Card (name, target, intended use, variables used, preprocessing, engineered features,
   strengths, limitations/risks)
10. Reflection (surprises, cross-model comparison, effect of 1-SE rule, accuracy vs. interpretability)

## Working conventions

- No build/lint/test tooling exists yet in this repo. When code is added (expected: a Python notebook or
  script using pandas/scikit-learn), prefer `scikit-learn` `Pipeline`/`ColumnTransformer` for the
  preprocessing steps described above, since the assignment is structured around a single reusable
  preprocessing pipeline shared across all five models (linear, ridge, lasso, PCR, PLS).
- Keep `Order` and `PID` out of the feature set — they are identifiers only.
- When reporting CV results, always compute and carry forward both the "best" (min CV RMSE/MSE) and "1-SE
  rule" tuning selections for ridge, lasso, PCR, and PLS — the comparison table and report both require
  both numbers side by side, not just the best one.
