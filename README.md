# Credit Card Fraud Detection — ML Pipeline

**Task 4 — Credit Card Fraud Detection**

An end-to-end pipeline for detecting fraudulent credit-card transactions:
handling severe class imbalance, feature engineering, model training with
cross-validation, and evaluation using the metrics that actually matter for
rare-event detection (AUC-PR, threshold tuning, cost-sensitive scoring).

## Dataset

Built around the schema of the public
[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
(`Time`, `V1`-`V28`, `Amount`, `Class`). Kaggle requires authentication to
download, so this notebook **generates a synthetic dataset with the same
schema and a realistic ~0.4% fraud rate** so every cell runs end-to-end with
real output, with no external download needed.

**To use the real dataset:** download `creditcard.csv` from the Kaggle link
above, place it in this folder, and replace the data-generation cell with
`dataset = pd.read_csv('creditcard.csv')`. Every other cell works unchanged.

## Pipeline

1. EDA — class imbalance, amount/time distributions, correlation heatmap
2. Feature engineering — scaling `Time`/`Amount`, derived `Hour` feature
3. Stratified train/test split (before any resampling, to avoid leakage)
4. Imbalance handling — compares **no resampling**, **SMOTE**, and **random
   undersampling**
5. Model training — Logistic Regression, Random Forest, Gradient Boosting,
   cross-validated (Stratified 3-fold) on **AUC-PR**
6. Evaluation — confusion matrix, classification report, ROC vs.
   Precision-Recall curves
7. Threshold tuning — precision/recall/F1 vs. decision threshold
8. Cost-sensitive evaluation — custom false-negative vs. false-positive cost
   matrix, cost-optimal threshold
9. Model + scaler saved with `joblib`
10. Model card / monitoring checklist

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

## Tech
Python, scikit-learn, imbalanced-learn (SMOTE / RandomUnderSampler), pandas,
numpy, matplotlib, seaborn

## Real-world application
Real-time transaction risk scoring in payments systems; the cost-optimal
threshold logic generalizes to any rare-event classification problem with
asymmetric error costs (insurance claims fraud, churn, network intrusion, etc.)
