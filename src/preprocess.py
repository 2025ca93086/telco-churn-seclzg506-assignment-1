"""1.3 Data pre-processing: clean the data and encode it for modelling."""
import pandas as pd

from src.ingest import ROOT

PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "churn_clean.csv"
MODEL_FILE = PROCESSED_DIR / "churn_model_ready.csv"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()

    text_cols = df.select_dtypes(include="object").columns
    df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())

    # Treat unavailable service options as the same negative response as "No".
    service_labels = {"No internet service": "No", "No phone service": "No"}
    service_values_collapsed = int(df.isin(service_labels).sum().sum())
    df = df.replace(service_labels)

    # TotalCharges is read as text; blanks belong to brand-new customers (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    missing_before_imputation = df.isna().sum().astype(int).to_dict()
    if not (df.loc[blank, "tenure"] == 0).all():
        raise ValueError("Found missing TotalCharges for a customer with tenure > 0")
    df.loc[blank, "TotalCharges"] = 0.0

    duplicates = int(df["customerID"].duplicated().sum())
    df = df.drop_duplicates(subset="customerID").drop(columns="customerID")

    report = {
        "rows": len(df),
        "total_charges_filled": int(blank.sum()),
        "duplicate_ids_removed": duplicates,
        "service_values_collapsed": service_values_collapsed,
        "missing_before_imputation": missing_before_imputation,
        "missing_after_cleaning": int(df.isna().sum().sum()),
    }
    return df, report


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the target and categorical features for modelling.

    Churn is mapped to 0/1. One-hot encoding avoids imposing an artificial order
    on categories; dropping the first level provides a reference and avoids
    redundant dummy columns. Binary categories therefore become one 0/1 column.
    Scaling is left to the ML pipeline, fitted on the training split only.
    """
    df = df.copy()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return pd.get_dummies(df, drop_first=True, dtype=int)


def save(clean_df: pd.DataFrame, model_df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_FILE, index=False)
    model_df.to_csv(MODEL_FILE, index=False)
