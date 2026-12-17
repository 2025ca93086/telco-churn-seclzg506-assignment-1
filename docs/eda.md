# 1.4 Exploratory Data Analysis

The EDA runs as the `1.4-eda` step of the Prefect data pipeline, after ingestion (`src/ingest.py`) and pre-processing (`src/preprocess.py`). From the project root, with the virtual environment active:

    python -m flows.data_pipeline --once    # whole pipeline, once
    python -m src.eda                       # EDA on its own

It writes charts to `reports/figures/` and the numbers behind them to `reports/tables/`.

## Data quality

| Check | Result | Action |
|---|---|---|
| Size | 7,043 rows x 21 columns, one row per customer | None |
| Duplicate customer IDs | 0 | None |
| Blank `TotalCharges` | 11, all with tenure 0 | Set to 0, as these customers have not been billed yet |
| `SeniorCitizen` stored as 0/1 | Other categories use Yes/No | Labelled Yes/No in the EDA charts and tables only |
| Outliers (1.5 x IQR rule) | 0 in all three numeric columns | None |
| Class balance | 26.5% churned, 73.5% retained | Stratify the 70/30 split and do not rely on accuracy |

## Findings

### 1. Contract type has the strongest link with churn

Chart: `01_churn_by_category.png`, `04_association_with_churn.png`

| Contract | Churn rate |
|---|---|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

Contract has the highest Cramer's V of all the categories (0.41).

### 2. Churn happens early

Chart: `02_numeric_distributions.png`

The median tenure is 10 months for churned customers and 38 months for retained customers. Churned customers also pay more per month (median $79.65 vs $64.43).

### 3. New month-to-month customers are the main risk group

Chart: `03_contract_by_tenure.png`

Month-to-month customers in their first 12 months churn at 51.4%. They are 28% of customers but 55% of all churn. Within month-to-month contracts, churn falls to 26.0% after 48 months. Tenure makes little difference on one-year and two-year contracts.

### 4. Fiber optic and electronic check customers churn more

Fiber optic customers churn at 41.9%, compared with 19.0% for DSL. Customers paying by electronic check churn at 45.3%, compared with 15% to 19% for other methods.

These groups contain many month-to-month customers, so contract type could be the real cause. The gap remains when only month-to-month customers are compared: 54.6% for fiber vs 32.2% for DSL, and 53.7% for electronic check vs 32% to 34% for other methods.

### 5. Security and support go with lower churn

Among customers with internet, churn is 14.6% with online security and 41.8% without it. Tech support shows a similar gap (15.2% vs 41.6%). Streaming services make little difference (30.1% with streaming TV vs 33.5% without).

### 6. Gender and phone service show no link with churn

Their differences are not statistically significant (p = 0.47 and p = 0.32).

## What this means for the model

| Finding | Decision for the ML pipeline |
|---|---|
| Classes are imbalanced | Use a stratified split, and judge models on recall, precision and F2 |
| `TotalCharges` is almost exactly tenure x monthly charges (correlation 0.9996) | Consider dropping it for logistic regression, where duplicated information makes coefficients unreliable |
| "No internet service" repeats the same 1,526 customers across six service columns | Encode it once, through `InternetService` |
| Gender and phone service show no link | Candidates to drop |
| The effect of tenure depends on the contract | Include a model that can learn interactions, such as a random forest |

## Limits

- These are links, not proven causes. For example, customers who choose online security may already be more loyal.
- The dataset is a single snapshot, so it cannot show trends or seasonal effects.
- EDA uses all 7,043 customers. Final decisions about features should be checked with cross-validation on the training split only.

## Method

- **Categories:** chi-square test for significance and Cramer's V for strength (0 = no link, 1 = perfect link). With 7,043 customers even small differences are significant, so strength matters more than the p-value.
- **Numeric columns:** Mann-Whitney U test, because the columns are not normally distributed.
- **Correlation:** Spearman, for the same reason (`05_correlations.png`). The 0.9996 above is a Pearson correlation.
