"""1.5 DataOps: run ingestion, pre-processing and EDA on Prefect every 3 minutes.

Run from the project root:
    python -m flows.data_pipeline --once    # single run, for testing
    python -m flows.data_pipeline           # schedule every 3 minutes (Ctrl+C to stop)
"""
import sys

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact

from src.eda import is_churn, run_eda
from src.ingest import ingest
from src.preprocess import clean, encode, save


@task(name="1.2-ingest", retries=2, retry_delay_seconds=10)
def ingest_task():
    df = ingest()
    get_run_logger().info("Ingested %d rows x %d columns, SHA256 verified", *df.shape)
    return df


@task(name="1.3-preprocess")
def preprocess_task(raw):
    clean_df, report = clean(raw)
    model_df = encode(clean_df)
    save(clean_df, model_df)
    get_run_logger().info("Cleaning report: %s", report)
    get_run_logger().info("Dropped customerID from cleaned data")
    get_run_logger().info(
        "Missing values per column before imputation:\n%s",
        report["missing_before_imputation"],
    )
    get_run_logger().info("Model-ready data: %d rows x %d columns", *model_df.shape)
    return clean_df


@task(name="1.4-eda")
def eda_task(clean_df):
    tables, figures = run_eda(clean_df)
    logger = get_run_logger()
    churn_rate = is_churn(clean_df).mean()
    logger.info("Churn rate: %.1f%%", 100 * churn_rate)
    logger.info("Data types:\n%s", tables["data_types"].to_string(index=False))
    top = tables["categorical_tests"].iloc[0]
    logger.info("Strongest categorical link with churn: %s (Cramer's V %.2f)",
                top["feature"], top["cramers_v"])
    logger.info("Saved %d charts and %d tables under reports/", len(figures), len(tables))

    tenure_rows = "\n".join(
        f"| {row.tenure_band} | {row.customers:,} | {row.churn_rate:.1%} |"
        for row in tables["tenure_churn_rates"].itertuples(index=False)
    )
    artifact_markdown = f"""# Telco churn EDA summary

| Metric | Result |
|---|---:|
| Clean customers | {len(clean_df):,} |
| Features | {clean_df.shape[1]} |
| Missing values after cleaning | {int(clean_df.isna().sum().sum())} |
| Overall churn rate | {churn_rate:.1%} |

## Strongest categorical association with churn

**{top['feature']}** (bias-corrected Cramér's V = {top['cramers_v']:.3f};
p = {top['p_value']:.3g}).

## Churn by tenure group

| Tenure (months) | Customers | Churn rate |
|---|---:|---:|
{tenure_rows}

## Generated charts

{chr(10).join(f"- `reports/figures/{path.name}`" for path in figures)}

Detailed tables are saved under `reports/tables/`.
"""
    create_markdown_artifact(
        markdown=artifact_markdown,
        key="telco-eda-summary",
        description="Headline data-quality, churn, association, and tenure results from EDA.",
    )
    logger.info("Published Prefect artifact: telco-eda-summary")


@flow(name="telco-data-pipeline")
def data_pipeline():
    eda_task(preprocess_task(ingest_task()))


if __name__ == "__main__":
    if "--once" in sys.argv:
        data_pipeline()
    else:
        data_pipeline.serve(name="data-pipeline-every-3-min", cron="*/3 * * * *", limit=1)
