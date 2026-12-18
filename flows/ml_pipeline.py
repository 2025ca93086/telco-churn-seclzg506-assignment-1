"""Train and evaluate the Logistic Regression and Random Forest churn models."""

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact

from src.ingest import ingest
from src.model import FIGURES_DIR, MIN_PRECISION, RESULTS_FILE, ROC_CURVE_FILE, train_and_evaluate
from src.preprocess import clean


@task(name="2.1-prepare-data")
def prepare_data_task():
    clean_df, report = clean(ingest())
    get_run_logger().info("Prepared %d clean rows; missing after cleaning: %d",
                          len(clean_df), report["missing_after_cleaning"])
    return clean_df


@task(name="2.2-train-and-evaluate")
def train_evaluate_task(clean_df):
    results, selected_model = train_and_evaluate(clean_df)
    logger = get_run_logger()
    winner = results.loc[results["selected_by_cv"]].iloc[0]
    logger.info(
        "Winner: %s — highest training CV F2 (%.3f) among models meeting "
        "the precision floor, with recall %.3f toward the recall goal",
        selected_model,
        winner["cv_f2"],
        winner["cv_recall"],
    )
    logger.info("Test-set comparison:\n%s", results.to_string(index=False))
    logger.info("Saved model comparison to %s", RESULTS_FILE)
    logger.info("Saved test-set plots under %s", FIGURES_DIR)

    artifact_columns = [
        "model", "selected_by_cv", "selection_reason", "threshold", "cv_precision",
        "cv_recall", "cv_f2", "cv_precision_target_met", "test_accuracy",
        "test_precision", "test_recall", "test_f1", "test_f2",
        "test_roc_auc", "test_pr_auc",
    ]
    artifact_table = (
        "| " + " | ".join(artifact_columns) + " |\n"
        + "| " + " | ".join("---" for _ in artifact_columns) + " |\n"
        + "\n".join(
            "| " + " | ".join(
                "" if value is None or (isinstance(value, float) and value != value)
                else f"{value:.3f}" if isinstance(value, float)
                else str(value)
                for value in row
            ) + " |"
            for row in results[artifact_columns].itertuples(index=False, name=None)
        )
    )
    artifact = f"""# Churn model comparison

Models: class-weighted Logistic Regression (scaled numeric features) and
class-weighted Random Forest (nonlinear interactions; numeric scaling not required).
Operating thresholds were selected from five-fold out-of-fold predictions on
the stratified training set, maximizing F2 subject to training precision
>= {MIN_PRECISION:.2f} where achievable. The held-out 30% test set was used
only for the final metrics below.

{artifact_table}

**Winner: {selected_model}.** Its training CV precision was {winner['cv_precision']:.3f}
and recall was {winner['cv_recall']:.3f}. It met the {MIN_PRECISION:.2f} precision
floor and had the highest eligible CV F2; F2 gives recall greater weight, matching
the goal of finding churners. Test metrics are reported for comparison only and
were not used to select the winner.

## Leakage checks

- `Churn` is separated as the target and excluded from all model features before splitting.
- Imputation, scaling, and one-hot encoding are inside each model pipeline. Cross-validation fits them separately on training folds; the final fit uses only the 70% training partition.
- The held-out 30% test partition is only transformed for final evaluation and does not influence preprocessing, threshold selection, or model selection.

## Test-set plots

- `reports/figures/14_confusion_matrix_logistic_regression.png`
- `reports/figures/14_confusion_matrix_random_forest.png`
- `reports/figures/{ROC_CURVE_FILE.name}`
"""
    create_markdown_artifact(
        markdown=artifact,
        key="telco-model-comparison",
        description="Training-selected thresholds and final held-out test metrics.",
    )
    logger.info("Published Prefect artifact: telco-model-comparison")
    return results


@flow(name="telco-ml-pipeline")
def ml_pipeline():
    train_evaluate_task(prepare_data_task())


if __name__ == "__main__":
    ml_pipeline()
