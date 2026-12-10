# Financial Stress Prediction (Mobile Money)

Use 6 months of mobile money history to predict whether a customer will have **money (liquidity) stress in the next 30 days**. The answer is a probability from 0 to 1.

## How it is scored

- **Log Loss: 60%.** Checks that the probabilities are honest.
- **ROC-AUC: 40%.** Checks that stressed customers rank above non-stressed ones.
- In the notebook the score is `0.6 x LogLoss + 0.4 x (1 - AUC)`, lower is better. This formula is my assumption, so please confirm it on the competition page.

## What is inside

|File                                            |What it is                                           |
|------------------------------------------------|-----------------------------------------------------|
|`Financial_Stress_Prediction_SIMPLE.ipynb`      |The notebook (simple code, comments on every step)   |
|`Financial_Stress_Prediction_Project_Report.txt`|Full write-up: problem, data, method, limits         |
|`requirements.txt`                              |Libraries to install                                 |
|`Train (1).csv`, `Test.csv`                 
|`submission.csv`                                
|`financial_stress_model.joblib`                   

## The data

- Each row is one customer snapshot with about 184 columns
- Profile: `arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`, plus `x_90_d_activity_rate`
- 6 months of behaviour (`m1` is the newest month, `m6` the oldest) for 7 transaction types: `paybill`, `merchantpay`, `transfer_from_bank`, `mm_send`, `received`, `deposit`, `withdraw`. Each has volume, total value, highest amount and a count of unique people or companies.
- 6 monthly balance columns
- Target: `liquidity_stress_next_30d` (1 = stress)

## Requirements

- Python 3.9 or newer
- Libraries (see `requirements.txt`): pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, notebook
- Enough memory for a 36 MB CSV. Colab’s free tier is fine.

## How to run

**Option A: Google Colab**

1. Upload the notebook to Colab.
1. Upload `Train (1).csv` and `Test.csv` using the folder icon on the left.
1. Run all cells. Tuning can take a while. If it is slow, lower `SAMPLE_SIZE` in Step 7 (for example to 15000).

**Option B: on your computer**

```
pip install -r requirements.txt
jupyter notebook
```

Set `TRAIN_PATH` and `TEST_PATH` in Step 1, then run all cells.

## What the notebook does

1. Load the data
1. Clean it (remove duplicates, missing transactions become 0)
1. Look at it with charts (EDA)
1. Make new columns: monthly averages, trends, money in vs money out, net flow, cash ratio, balance change and balance cushion
1. Split into 80% train and 20% validation
1. Build pipelines (fill empty values, scale numbers for Logistic Regression only, one-hot encode text)
1. Compare 3 algorithms with 5-fold cross-validation on a sample of 30,000 rows, plus a dummy baseline
1. Tune each algorithm with `GridSearchCV` (scored on Log Loss)
1. Train on all training rows and score on the validation set
1. Calibrate the probabilities if it improves the score
1. Check which columns matter (Random Forest feature importance)
1. Train on all labelled rows, predict `Test.csv`, save `submission.csv` and the model

Algorithms compared: **Logistic Regression**, **Random Forest**, **Gradient Boosting** (`HistGradientBoostingClassifier`).

## Results (from my Colab run)

Lower is better for Log Loss and the challenge score. Higher is better for ROC-AUC.

**Step 7: cross-validation on a 30,000-row sample, before tuning**

|Model              |Log Loss|ROC-AUC|Challenge score|
|-------------------|--------|-------|---------------|
|Baseline (Dummy)   |0.4236  |0.5000 |0.4541         |
|Logistic Regression|0.3481  |0.7947 |0.2910         |
|Random Forest      |0.3159  |0.8765 |0.2389         |
|Gradient Boosting  |0.2551  |0.9020 |0.1923         |

**Step 9: validation set, after tuning and training on all training rows**

|Model              |Log Loss|ROC-AUC|Challenge score|
|-------------------|--------|-------|---------------|
|Gradient Boosting  |0.2607  |0.8989 |0.1969         |
|Random Forest      |0.3164  |0.8684 |0.2425         |
|Logistic Regression|0.3510  |0.7899 |0.2946         |

**Best settings from tuning:** Logistic Regression `C=0.1`. Random Forest `max_depth=None`, `min_samples_leaf=20`. Gradient Boosting `learning_rate=0.05`, `max_iter=300`, `min_samples_leaf=50`.

**Overfitting check (train vs validation Log Loss):** Logistic Regression 0.338 vs 0.351. Random Forest 0.252 vs 0.316. Gradient Boosting 0.193 vs 0.261.

**Calibration (Step 10):** the Gradient Boosting score improved from 0.1969 to 0.1937, so the calibrated model was used.

**Predictions (Step 12):** 30,000 test predictions. Smallest 0.0015, average 0.1527, largest 0.9936.

**Most important columns (Step 11, Random Forest):** `balance_change`, `withdraw_trend`, `deposit_trend`, `received_trend`, `out_in_ratio`, `balance_cushion`. The top 6 are all new columns made in Step 4.

**In short:** Gradient Boosting is the best model, and its final validation score of 0.1937 is less than half the dummy baseline’s 0.4541.

## Important checks

- Confirm the scoring formula on the competition page.
- Check the missing-values table. The notebook assumes a missing transaction means “no activity” (0).
- Check the competition’s sample submission and rename the columns in `submission.csv` if needed.
- If the same customer appears in more than one row, the validation score can look better than it really is.

## Next steps

Try LightGBM or XGBoost, blend the three models, add more trend columns, and use SHAP to explain single predictions.
