"""1.5 DataOps: run ingestion and pre-processing on Prefect every 3 minutes.

Run from the project root:
    python -m flows.data_pipeline --once    # single run, for testing
    python -m flows.data_pipeline           # schedule every 3 minutes (Ctrl+C to stop)
"""
import sys

from prefect import flow, get_run_logger, task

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
    get_run_logger().info("Model-ready data: %d rows x %d columns", *model_df.shape)
    return clean_df


@flow(name="telco-data-pipeline")
def data_pipeline():
    preprocess_task(ingest_task())
    # EDA (1.4): teammate adds their task here, using the cleaned data returned above


if __name__ == "__main__":
    if "--once" in sys.argv:
        data_pipeline()
    else:
        data_pipeline.serve(name="data-pipeline-every-3-min", interval=180, limit=1)
