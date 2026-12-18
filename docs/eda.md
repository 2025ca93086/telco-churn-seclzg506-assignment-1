# 1.4 Exploratory Data Analysis

The EDA runs as the `1.4-eda` step of the Prefect data pipeline, after ingestion (`src/ingest.py`) and pre-processing (`src/preprocess.py`). From the project root, with the virtual environment active:

    python -m flows.data_pipeline --once    # whole pipeline, once
    python -m src.eda                       # EDA on its own

It writes charts to `reports/figures/` and the numbers behind them to `reports/tables/`.
`07_categorical_counts.png` shows customer counts for every categorical feature.
`08_target_distribution.png` shows the churn target counts and percentages.
`09_numeric_scatter.png` shows all pairwise numeric feature relationships, colored by churn status.
`05_correlations.png` and `10_pearson_correlations.png` show Spearman and Pearson correlations, respectively; both include churn encoded as 0/1.
`11_categorical_associations.png` visualizes bias-corrected Cramér's V for every categorical-feature pair; `categorical_pair_tests.csv` also includes chi-square statistics and p-values.
`12_numeric_categorical_associations.png` and `numeric_categorical_tests.csv` report correlation ratio (η) for every numeric/categorical pair, including `Churn`.
`13_tenure_churn_rates.png` and `tenure_churn_rates.csv` show overall churn rates for tenure groups (0–12, 13–24, 25–48, and 49–72 months).

## One-line chart insights

These are concise, report-ready takeaways for the generated charts:

| Chart | Insight |
|---|---|
| `01_churn_by_category.png` | Churn varies most by contract: 42.7% for month-to-month customers versus 2.8% for two-year customers. |
| `02_numeric_distributions.png` | Churned customers skew toward shorter tenures and higher monthly charges than retained customers. |
| `03_contract_by_tenure.png` | Early-tenure month-to-month customers are a particularly high-risk group, with 51.4% churn in their first 12 months. |
| `04_association_with_churn.png` | Contract has the strongest categorical association with churn (bias-corrected Cramér’s V = 0.41). |
| `05_correlations.png` | Spearman correlation shows churn is most strongly associated with lower tenure (ρ = −0.37). |
| `06_numeric_boxplots.png` | Median tenure is 10 months among churned customers versus 38 months among retained customers; churned customers also have higher median monthly charges ($79.65 vs. $64.43). |
| `07_categorical_counts.png` | The customer base is concentrated in month-to-month contracts (3,875 customers), while gender counts are nearly balanced. |
| `08_target_distribution.png` | Churn is the minority class: 1,869 customers (26.5%) churned, compared with 5,174 (73.5%) retained. |
| `09_numeric_scatter.png` | Total charges rise with tenure, while churned customers are more concentrated at shorter tenures. |
| `10_pearson_correlations.png` | Pearson correlation also identifies tenure as the numeric feature most linearly associated with churn (r = −0.35). |
| `11_categorical_associations.png` | Streaming TV and streaming movies have the strongest pairwise categorical association (bias-corrected Cramér’s V = 0.53). |
| `12_numeric_categorical_associations.png` | Internet service type has the strongest numeric-categorical association, with monthly charges (η = 0.91). |
| `13_tenure_churn_rates.png` | Overall churn rate falls from 47.4% in the first 12 months to 9.5% for customers with 49–72 months of tenure. |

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

Charts: `02_numeric_distributions.png`, `06_numeric_boxplots.png`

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

- **Categories:** chi-square tests and bias-corrected Cramér's V (0 = no association, 1 = perfect association) are computed for categorical features against churn and for every pair of categorical features. With 7,043 customers even small differences are significant, so strength matters more than the p-value.
- **Numeric columns:** Mann-Whitney U test, because the columns are not normally distributed.
- **Numeric vs. categorical:** Correlation ratio (η) measures the share of numeric variation associated with categorical groups; it ranges from 0 (no association) to 1 (all values are explained by group membership).
- **Correlation:** Both Spearman (`05_correlations.png`) and Pearson (`10_pearson_correlations.png`) heatmaps include `Churn` encoded as 0/1. Spearman captures monotonic relationships and is less sensitive to skew and outliers; Pearson measures linear relationships. The 0.9996 above is the Pearson correlation between `TotalCharges` and `tenure` x `MonthlyCharges`.
