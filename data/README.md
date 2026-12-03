# Dataset

This project uses the **IBM Telco Customer Churn** sample dataset.

## Source

IBM public sample-data repository:

https://github.com/IBM/telco-customer-churn-on-icp4d

Direct CSV:

https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

The dataset contains **7,043 customer records and 21 original columns**. The target variable is `Churn`.

## Local setup

Download the CSV and save it as:

```text
data/raw/telco_churn.csv
```

The raw dataset is intentionally excluded from Git through `.gitignore`.

The modeling notebook expects the relative path:

```python
../data/raw/telco_churn.csv
```

## Data-quality note

`TotalCharges` is stored as text in the raw file. Numeric conversion reveals 11 blank values. In this analysis all 11 correspond to customers with `tenure = 0`, so they are treated as structural missing values and set to zero.
