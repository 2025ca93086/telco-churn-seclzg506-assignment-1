# Dataset: Telco Customer Churn

| Field | Value |
|---|---|
| Name | Telco Customer Churn |
| File | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Source URL | https://www.kaggle.com/datasets/blastchar/telco-customer-churn|
| Download date | 2026-12-12 |
| SHA256 | 88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a |
| Rows x columns | 7,043 x 21 |
| Target | `Churn` (Yes/No), about 26.5% Yes |
| Known data issue | `TotalCharges` is text; 11 blank values, all with `tenure = 0` |

## Verification

Run from the project root:

    sha256sum data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

The output must match the SHA256 above.

## Handling rules

- The raw file is never modified or committed to Git.
- All cleaning happens in the pipeline and writes to `data/processed/`.