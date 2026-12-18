# Churn modelling

Run the ML pipeline from the project root with the virtual environment active:

```bash
python -m flows.ml_pipeline
```

The flow cleans the source data, creates a stratified 70/30 train/test split, and compares two models:

| Model | Role | Preprocessing |
|---|---|---|
| Logistic Regression | Interpretable linear baseline; coefficients provide directional effects | Numeric features standardized; categories one-hot encoded |
| Random Forest | Captures nonlinear effects and feature interactions with less scaling sensitivity | Numeric features left unscaled; categories one-hot encoded |

**Logistic Regression — justification:** It provides a transparent baseline whose coefficients help explain how customer features relate to churn risk. Standardizing numeric inputs puts their scales on a comparable footing, while class weighting helps address the imbalanced target.

**Random Forest — justification:** Churn may depend on nonlinear effects and feature combinations, such as tenure interacting with contract type; trees can learn these without manually specifying interactions. It complements the linear baseline and does not require numeric feature scaling.

Both models use `class_weight="balanced"` to account for the minority churn class (26.5% of customers). Scikit-learn inversely weights classes by their frequency in the training data, increasing the cost of misclassifying churners without resampling the dataset. Preprocessing is fitted within each training fold, preventing information from the validation or test rows from influencing imputers, scaling, or category encoding.

**Leakage checks:** `Churn` is separated before feature construction and is never passed to a transformer or classifier as an input. Imputers, scaler, and encoder live inside each pipeline, so cross-validation fits them independently on each training fold and the final pipeline fits on `X_train` only; `X_test` is only transformed to calculate final metrics.

Five-fold stratified out-of-fold predictions on the training partition select each model's decision threshold by maximizing F2 while meeting the business precision floor of 0.45 when possible. F2 weights recall more heavily than precision, aligning threshold selection with the goal of finding churners. The held-out test partition is evaluated after threshold selection and is not used to select the model or threshold. The winner is the model with the highest eligible training CV F2; the comparison table names it and records the reason.

The flow saves fitted pipelines with an explicit version suffix as `models/logistic_regression_v1.joblib` and `models/random_forest_v1.joblib`; increment the version when publishing a new model generation so earlier files remain available. Test metrics are saved to `reports/tables/model_comparison.csv`. The flow publishes the comparison and model-selection rationale as the `telco-model-comparison` Prefect artifact.

The held-out test results include accuracy, precision, recall, F1, F2, ROC-AUC, and average precision (PR-AUC). The comparison also includes a naive baseline that predicts every customer will stay. Accuracy is reported for completeness but is not a selection metric because the churn classes are imbalanced; the baseline can achieve reasonable accuracy while having zero recall and F1 for churn.

The flow saves confusion-matrix plots for each model and an ROC curve comparing both models on the held-out test set under `reports/figures/`. Confusion matrices use each model's threshold chosen from training-only cross-validation; the ROC plot uses test probabilities across all possible thresholds.

## Reference run

With random seed 42, **Logistic Regression is the winner**: its training CV recall was 0.892 (above the 0.80 recall goal), its precision was 0.450 (meeting the 0.45 floor), and its eligible training CV F2 of 0.746 was highest. Since F2 emphasizes recall, this selection supports the business goal without using test results to choose a model. Both models beat the always-predict-"No" baseline on test recall and F1, as well as meeting the held-out targets (recall >= 0.80, precision >= 0.45, F2 >= 0.70, ROC-AUC >= 0.80):

| Model | CV threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (selected by CV) | 0.363 | 0.683 | 0.452 | 0.906 | 0.603 | 0.845 | 0.643 |
| Random Forest | 0.290 | 0.696 | 0.462 | 0.889 | 0.608 | 0.842 | 0.648 |
| Always predict No (baseline) | — | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 | 0.265 |

The linear baseline narrowly led on training CV F2; Random Forest achieved slightly higher test precision and PR-AUC. These small differences are a comparison on one fixed split, not evidence that one model will always outperform the other.
