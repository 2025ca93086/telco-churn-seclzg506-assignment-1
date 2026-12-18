"""Train and compare churn classifiers using training-only threshold selection."""

from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ingest import ROOT

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.30
MIN_PRECISION = 0.45
MODEL_VERSION = "v1"
MODEL_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "reports" / "tables" / "model_comparison.csv"
FIGURES_DIR = ROOT / "reports" / "figures"
ROC_CURVE_FILE = FIGURES_DIR / "15_roc_curves.png"


def _save_confusion_matrix(y_true, y_pred, model_name: str) -> Path:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    path = FIGURES_DIR / f"14_confusion_matrix_{model_name}.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    for (row, column), count in np.ndenumerate(matrix):
        ax.text(
            column,
            row,
            f"{count:,}",
            ha="center",
            va="center",
            color="white" if count > matrix.max() / 2 else "black",
            fontsize=13,
        )
    ax.set_xticks([0, 1], ["Retained", "Churned"])
    ax.set_yticks([0, 1], ["Retained", "Churned"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name.replace('_', ' ').title()} confusion matrix")
    fig.colorbar(image, ax=ax, label="Customers")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def _save_roc_curve(y_true, test_probabilities: dict[str, np.ndarray]) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    for model_name, probabilities in test_probabilities.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probabilities)
        auc = roc_auc_score(y_true, probabilities)
        ax.plot(false_positive_rate, true_positive_rate, linewidth=2,
                label=f"{model_name.replace('_', ' ').title()} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on held-out test set")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, alpha=0.25)
    fig.savefig(ROC_CURVE_FILE, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return ROC_CURVE_FILE


def _build_pipeline(model, scale_numeric: bool, categorical_features: list[str]) -> Pipeline:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
                ]),
                categorical_features,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def build_models(categorical_features: list[str]) -> dict[str, Pipeline]:
    """Create a scaled linear baseline and an unscaled, nonlinear tree ensemble."""
    return {
        "logistic_regression": _build_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            scale_numeric=True,
            categorical_features=categorical_features,
        ),
        "random_forest": _build_pipeline(
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            scale_numeric=False,
            categorical_features=categorical_features,
        ),
    }


def _select_threshold(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    """Select the best F2 threshold subject to the training precision constraint."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Cannot select a classification threshold from empty predictions")

    precision = precision[:-1]
    recall = recall[:-1]
    f2 = (5 * precision * recall) / (4 * precision + recall + 1e-15)
    eligible = np.flatnonzero(precision >= MIN_PRECISION)
    precision_constraint_met = bool(len(eligible))
    candidates = eligible if precision_constraint_met else np.arange(len(thresholds))
    best = max(
        candidates,
        key=lambda index: (f2[index], recall[index], thresholds[index]),
    )
    return {
        "threshold": float(thresholds[best]),
        "cv_precision": float(precision[best]),
        "cv_recall": float(recall[best]),
        "cv_f2": float(f2[best]),
        "cv_precision_target_met": precision_constraint_met,
    }


def train_and_evaluate(
    clean_df: pd.DataFrame,
    model_dir: Path = MODEL_DIR,
    results_file: Path = RESULTS_FILE,
) -> tuple[pd.DataFrame, str]:
    """Fit both models, select operating thresholds without test leakage, and persist outputs."""
    if TARGET not in clean_df:
        raise ValueError(f"Expected target column {TARGET!r}")
    missing_features = set(NUMERIC_FEATURES) - set(clean_df.columns)
    if missing_features:
        raise ValueError(f"Missing numeric feature columns: {sorted(missing_features)}")
    if clean_df[TARGET].isna().any() or not set(clean_df[TARGET].unique()) <= {"Yes", "No"}:
        raise ValueError("Churn target must contain only non-null 'Yes' and 'No' values")

    y = clean_df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    if y.nunique() != 2:
        raise ValueError("Both churn classes ('Yes' and 'No') must be present")
    X = clean_df.drop(columns=TARGET)
    if TARGET in X.columns:
        raise ValueError(f"Target leakage: {TARGET!r} must not be included in model features")
    categorical_features = [column for column in X.columns if column not in NUMERIC_FEATURES]
    if not categorical_features:
        raise ValueError("Expected at least one categorical feature")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted_models = {}
    test_probabilities_by_model = {}

    for model_name, pipeline in build_models(categorical_features).items():
        oof_probabilities = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        threshold_stats = _select_threshold(y_train, oof_probabilities)
        pipeline.fit(X_train, y_train)

        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        test_predictions = (test_probabilities >= threshold_stats["threshold"]).astype(int)
        test_probabilities_by_model[model_name] = test_probabilities
        _save_confusion_matrix(y_test, test_predictions, model_name)
        rows.append({
            "model": model_name,
            **threshold_stats,
            "test_accuracy": accuracy_score(y_test, test_predictions),
            "test_precision": precision_score(y_test, test_predictions, zero_division=0),
            "test_recall": recall_score(y_test, test_predictions, zero_division=0),
            "test_f1": f1_score(y_test, test_predictions, zero_division=0),
            "test_f2": fbeta_score(y_test, test_predictions, beta=2, zero_division=0),
            "test_roc_auc": roc_auc_score(y_test, test_probabilities),
            "test_pr_auc": average_precision_score(y_test, test_probabilities),
            "test_precision_target_met": (
                precision_score(y_test, test_predictions, zero_division=0) >= MIN_PRECISION
            ),
        })
        fitted_models[model_name] = pipeline

    _save_roc_curve(y_test, test_probabilities_by_model)
    results = pd.DataFrame(rows).sort_values(
        ["cv_precision_target_met", "cv_f2"],
        ascending=[False, False],
        ignore_index=True,
    )
    selected_model = str(results.iloc[0]["model"])
    results.insert(1, "selected_by_cv", results["model"].eq(selected_model))
    results["selection_reason"] = ""
    winner = results["model"].eq(selected_model)
    results.loc[winner, "selection_reason"] = (
        "Highest training CV F2 among models meeting the precision floor; "
        "F2 weights recall more heavily"
    )
    baseline_predictions = np.zeros(len(y_test), dtype=int)
    baseline_probabilities = np.zeros(len(y_test), dtype=float)
    baseline = {
        "model": "always_predict_no",
        "selected_by_cv": False,
        "selection_reason": "Naive baseline: predicts every customer will stay",
        "threshold": np.nan,
        "cv_precision": np.nan,
        "cv_recall": np.nan,
        "cv_f2": np.nan,
        "cv_precision_target_met": False,
        "test_accuracy": accuracy_score(y_test, baseline_predictions),
        "test_precision": precision_score(y_test, baseline_predictions, zero_division=0),
        "test_recall": recall_score(y_test, baseline_predictions, zero_division=0),
        "test_f1": f1_score(y_test, baseline_predictions, zero_division=0),
        "test_f2": fbeta_score(y_test, baseline_predictions, beta=2, zero_division=0),
        "test_roc_auc": roc_auc_score(y_test, baseline_probabilities),
        "test_pr_auc": average_precision_score(y_test, baseline_probabilities),
        "test_precision_target_met": False,
    }
    results = pd.concat([results, pd.DataFrame([baseline])], ignore_index=True)

    model_dir.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    for model_name, pipeline in fitted_models.items():
        joblib.dump(pipeline, model_dir / f"{model_name}_{MODEL_VERSION}.joblib")
    results.to_csv(results_file, index=False)
    return results, selected_model
