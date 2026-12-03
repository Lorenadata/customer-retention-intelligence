# Customer Retention Intelligence — Telecom

End-to-end customer churn classification project built as a business-oriented Data Science case study.

The objective is to identify customers at risk of leaving a telecom provider, compare complementary machine-learning approaches, and translate probability estimates into an operational retention rule.

## Executive summary

The analysis uses the **IBM Telco Customer Churn** sample dataset with **7,043 customers and 21 original variables**.

Three model families were developed and compared under the same stratified train/test split and cross-validation framework:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Lasso Logistic Regression | 0.740 | 0.507 | 0.789 | 0.617 | 0.842 | 0.636 |
| Random Forest | 0.798 | 0.688 | 0.436 | 0.534 | 0.843 | 0.652 |
| **XGBoost** | **0.799** | 0.653 | 0.519 | 0.578 | **0.848** | **0.668** |

**XGBoost is the champion model.** It achieved the highest cross-validated ROC-AUC on the training data (0.851, versus 0.845 for both Lasso and Random Forest). The margin is small, but the held-out test set confirms XGBoost as the strongest model on both ROC-AUC and PR-AUC.

The default classification threshold of 0.50 was not retained automatically. Using out-of-fold predictions on the training data, an operational threshold of **0.34** was selected by maximizing F1-score.

At the final operating point:

- **Recall:** 0.735
- **Precision:** 0.558
- **F1-score:** 0.634
- **ROC-AUC:** 0.848
- **PR-AUC:** 0.668
- **True positives:** 275
- **False negatives:** 99

This increases the proportion of actual churners detected while accepting additional false-positive retention alerts.

## Business question

> Can we identify customers who are likely to churn early enough to prioritize retention actions?

The project focuses on two separate decisions:

1. **Risk ranking** — which model best ranks customers from lower to higher churn risk?
2. **Operational action** — at what probability threshold should the business flag a customer for retention?

This distinction is important because the best predictive model and the best business decision threshold are not the same problem.

## Dataset

The project uses the public **IBM Telco Customer Churn** sample dataset.

- Customers: **7,043**
- Original columns: **21**
- Target: `Churn` (`Yes` / `No`)
- Churn prevalence: approximately **26.5%**
- One row represents one customer

The source repository is IBM's public sample-data repository:

https://github.com/IBM/telco-customer-churn-on-icp4d

See [`data/README.md`](data/README.md) for reproduction instructions.

## Workflow

### 1. Data audit

The first notebook validates whether the data can be trusted before modeling.

Main checks include:

- schema and data types;
- duplicated observations and identifier uniqueness;
- missing-value inspection;
- target distribution;
- categorical-level inspection;
- numerical distributions and plausibility;
- relationships between numerical predictors.

A key data-quality issue is `TotalCharges`, originally stored as text. Converting it to numeric reveals **11 structurally missing values**, all associated with customers with `tenure = 0`. These values are treated as zero rather than using mean/median imputation.

`customerID` is excluded from predictive modeling.

### 2. Exploratory Data Analysis

EDA focuses on customer, service and contractual patterns associated with churn.

Main descriptive findings include:

- churn is substantially higher among customers with **short tenure**;
- **month-to-month contracts** show much higher churn than one- or two-year contracts;
- **fiber-optic customers** show higher churn rates than DSL/no-internet customers;
- customers without **technical support / online security** show higher churn rates;
- **electronic check** customers show higher churn than customers using automatic payment methods;
- several relationships remain visible when variables are cross-analyzed.

These findings are treated as **associations rather than causal effects**.

### 3. Predictive modeling

All models use the same stratified 80/20 split:

- Training set: **5,634 customers**
- Test set: **1,409 customers**

The test set is held out during model and hyperparameter selection.

#### Lasso Logistic Regression

Logistic Regression is used as an interpretable linear benchmark.

- L1 and L2 regularization are compared through cross-validation.
- L1 achieves virtually identical ROC-AUC while producing a sparser model.
- A near-optimal Lasso solution is selected instead of the numerical maximum.
- Final near-optimal `C` is approximately **0.115**.
- The model retains **21 of 45 encoded coefficients**.

#### Random Forest

Random Forest is used to capture non-linear relationships and interactions.

Final configuration:

- `n_estimators = 300`
- `max_depth = 8`
- `min_samples_leaf = 75`
- `min_samples_split = 2`
- `max_features = "sqrt"`
- `class_weight = None`

#### XGBoost

XGBoost provides the strongest validation and test performance.

Final configuration:

- `n_estimators = 200`
- `learning_rate = 0.20`
- `max_depth = 1`
- `min_child_weight = 10`
- `gamma = 1`
- `subsample = 1.0`
- `colsample_bytree = 0.6`
- `reg_alpha = 0`
- `reg_lambda = 10`

## Model comparison

![ROC model comparison](figures/roc_model_comparison.png)

The three models achieve similar ROC-AUC, but XGBoost provides the strongest held-out discrimination.

![Precision-Recall model comparison](figures/pr_model_comparison.png)

The advantage of XGBoost is clearer in Precision-Recall performance, which is particularly relevant because churn is the minority class.

## Decision threshold

A predictive model outputs a risk score. The threshold determines when that score becomes an operational churn alert.

The threshold is selected from **out-of-fold training predictions**, not from the held-out test set.

![Threshold selection](figures/threshold_selection.png)

The F1-optimal training threshold is:

`threshold = 0.34`

This threshold increases churn recall compared with the default 0.50 threshold.

![Final confusion matrix](figures/final_confusion_matrix.png)

Final test-set confusion matrix:

| | Predicted retained | Predicted churn |
|---|---:|---:|
| **Actual retained** | 817 | 218 |
| **Actual churn** | 99 | 275 |

The final system detects approximately **73.5% of actual churners**.

## Repository structure

```text
customer-retention-intelligence/
├── data/
│   ├── README.md
│   └── raw/
│       └── telco_churn.csv        # not committed
├── figures/
│   ├── roc_model_comparison.png
│   ├── pr_model_comparison.png
│   ├── threshold_selection.png
│   └── final_confusion_matrix.png
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   └── 03_modeling.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/Lorenadata/customer-retention-intelligence.git
cd customer-retention-intelligence
python -m venv .venv
```

Activate the environment.

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the IBM dataset and save it as:

```text
data/raw/telco_churn.csv
```

Then:

```bash
jupyter lab
```

Run the notebooks in order:

1. `01_data_audit.ipynb`
2. `02_eda.ipynb`
3. `03_modeling.ipynb`

## Key technical decisions

- Stratified train/test split to preserve churn prevalence.
- Preprocessing performed inside scikit-learn pipelines to reduce leakage risk.
- Cross-validation used for model and hyperparameter selection.
- Held-out test set used only after final model specifications were fixed.
- ROC-AUC and PR-AUC prioritized for model comparison.
- Threshold selected from out-of-fold training predictions rather than tuned on test data.
- Near-optimal / parsimonious configurations preferred when additional complexity produced negligible validation gains.

## Production extensions

A production implementation should go beyond the neutral F1-based threshold used here.

Useful extensions include:

- cost-sensitive threshold optimization using campaign cost and customer lifetime value;
- probability calibration;
- model-drift and data-drift monitoring;
- scheduled retraining;
- batch or API-based customer scoring;
- experiment design to measure whether retention interventions actually reduce churn.

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `matplotlib` · `Jupyter`

## Author

**Lorena Marcos**  
BSc Applied Data Science — Universidad Complutense de Madrid

GitHub: https://github.com/Lorenadata
