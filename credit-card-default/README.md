# Credit Card Default Prediction

Predicts whether a credit card client will default on next month's payment, then compares six classification models and selects one with cross-validation before a single, honest test on held-out data.

Final project for a graduate Data Science and Machine Learning course at Texas Tech University (Spring 2026).

**Notebook:** [`credit_card_default_classification.ipynb`](credit_card_default_classification.ipynb) (Python, scikit-learn; all outputs and charts are saved in the notebook)

## Problem

Banks score credit risk to decide limits and collections. About 22% of clients in this dataset default, so accuracy alone is misleading. ROC AUC is the main metric because it does not depend on a probability cutoff; precision, recall, F1 and average precision are reported too.

## Data

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 clients in Taiwan (2005), 23 predictors, binary target `default payment next month`.

- Credit limit, sex, education, marital status, age
- Repayment status for the last six months (`PAY_0` to `PAY_6`)
- Bill amounts and payment amounts for the last six months

The dataset is not stored in this repository. Download it from UCI.

## Method

1. **Cleaning:** dropped `ID`, merged undocumented codes in `EDUCATION` (0, 5, 6 into "others") and `MARRIAGE` (0 into "others"), checked missing values, duplicates and outliers (3×IQR, flagged but kept as real behavior).
2. **Exploration:** correlation heatmap, target balance, distributions and default rate by group. Recent repayment status (`PAY_0`) has the strongest link to default.
3. **Split:** stratified 80/20 train/test split (24,000 / 6,000), fixed seed.
4. **Leak-free preprocessing:** a `ColumnTransformer` pipeline (median imputation and scaling for numeric columns, one-hot encoding for categories) fit only inside each training fold.
5. **Models, all tuned with 5-fold stratified cross-validation:**
   - Logistic regression (baseline)
   - Ridge (L2) and Lasso (L1) logistic regression over an 11-point grid of `C`
   - Logistic regression refit on the Lasso-selected features
   - Linear SVM with calibrated probabilities
   - Random forest with grid search over trees, depth and leaf size
6. **Selection:** highest mean CV ROC AUC, checked with the one-standard-error rule.
7. **Final test:** the selected model scored once on the held-out test set.

## Results

5-fold cross-validated ROC AUC on the training set:

| Model | CV ROC AUC (mean ± sd) |
|---|---|
| **Random forest** (200 trees, max depth 10, min leaf 5) | **0.7826 ± 0.0033** |
| Logistic regression, Lasso-selected features | 0.7274 ± 0.0116 |
| Logistic regression, L1 (Lasso) | 0.7272 ± 0.0116 |
| Logistic regression, L2 (Ridge) | 0.7272 ± 0.0115 |
| Logistic regression, baseline | 0.7272 ± 0.0115 |
| Linear SVM | 0.7241 ± 0.0116 |

No simpler model fell within one standard error of the random forest, so it was selected.

Random forest on the held-out test set (6,000 clients, 0.5 cutoff):

| ROC AUC | Accuracy | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|
| 0.7745 | 0.8157 | 0.6576 | 0.3474 | 0.4546 | 0.5524 |

## Key findings

- **Recent repayment behavior drives default.** `PAY_0` is the top random forest feature (importance 0.28), followed by `PAY_2` to `PAY_5`.
- **Demographics are weak predictors.** Sex, education, marital status and age rank low.
- **Regularization changes little here.** With 24,000 training rows and 26 encoded features, the four logistic models perform almost the same; Lasso kept 25 of 26 features.
- **The 0.5 cutoff misses many defaulters** (recall 0.35). A lender that wants to catch more of them would lower the cutoff and accept more false alarms.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook credit_card_default_classification.ipynb
```

Download the dataset from UCI, save the sheet as a CSV file in this folder (keep the two header rows; the notebook reads it with `header=1`), then run all cells. In Google Colab, the first data cell asks you to upload the CSV instead.

## Tools

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter / Google Colab
