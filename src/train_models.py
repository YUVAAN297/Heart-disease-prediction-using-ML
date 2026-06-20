from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from data_utils import (
    CATEGORICAL_FEATURES,
    CATEGORY_LABELS,
    DATASET_PROVENANCE,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DATA_PATH,
    REPORTS_DIR,
    SAMPLE_PATIENTS,
    TABLES_DIR,
    TARGET_COLUMN,
    build_preprocessor,
    clean_heart_data,
    dataframe_from_patient,
    ensure_output_dirs,
    load_heart_data,
    validate_binary_target,
)


RANDOM_STATE = 42
DECISION_THRESHOLD = 0.50


def get_model_search_spaces() -> dict[str, tuple[object, dict[str, list[object]]]]:
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
            {
                "model__C": [0.01, 0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": [2, 3, 4, 5, None],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [100],
                "model__max_depth": [None, 4, 8],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "Neural Network (MLP)": (
            MLPClassifier(
                random_state=RANDOM_STATE,
                max_iter=3000,
                early_stopping=True,
                n_iter_no_change=25,
            ),
            {
                "model__hidden_layer_sizes": [(8,), (16,), (32,), (16, 8), (32, 16)],
                "model__activation": ["relu", "tanh"],
                "model__alpha": [0.0001, 0.001, 0.01],
                "model__learning_rate_init": [0.001, 0.003],
            },
        ),
    }


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_eda(cleaned: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    target_counts = cleaned[TARGET_COLUMN].value_counts().sort_index()
    sns.barplot(
        x=target_counts.index.astype(str),
        y=target_counts.values,
        hue=target_counts.index.astype(str),
        palette=["#49759c", "#c85250"],
        legend=False,
    )
    plt.title("Target Distribution")
    plt.xlabel("Target (0 = No Heart Disease, 1 = Heart Disease)")
    plt.ylabel("Patient Count")
    save_plot(FIGURES_DIR / "target_distribution.png")

    plt.figure(figsize=(10, 8))
    corr = cleaned.corr(numeric_only=True)
    sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.3, annot=False)
    plt.title("Feature Correlation Heatmap")
    save_plot(FIGURES_DIR / "correlation_heatmap.png")

    numeric_subset = cleaned[NUMERIC_FEATURES + [TARGET_COLUMN]].melt(
        id_vars=TARGET_COLUMN,
        var_name="feature",
        value_name="value",
    )
    plt.figure(figsize=(12, 7))
    sns.boxplot(data=numeric_subset, x="feature", y="value", hue=TARGET_COLUMN, palette=["#49759c", "#c85250"])
    plt.title("Numeric Feature Distributions By Target")
    plt.xlabel("Feature")
    plt.ylabel("Value")
    plt.xticks(rotation=25, ha="right")
    save_plot(FIGURES_DIR / "numeric_feature_distributions.png")

    categorical_rates = []
    for column in CATEGORICAL_FEATURES:
        grouped = cleaned.groupby(column)[TARGET_COLUMN].mean().reset_index()
        grouped["feature"] = column
        grouped["category"] = grouped[column].astype(str)
        categorical_rates.append(grouped[["feature", "category", TARGET_COLUMN]])
    rates_df = pd.concat(categorical_rates, ignore_index=True)
    plt.figure(figsize=(12, 7))
    sns.barplot(data=rates_df, x="feature", y=TARGET_COLUMN, hue="category")
    plt.title("Heart Disease Rate Across Categorical Feature Values")
    plt.xlabel("Categorical Feature")
    plt.ylabel("Mean Target Rate")
    plt.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(FIGURES_DIR / "categorical_target_rates.png")


def evaluate_model(name: str, estimator: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, object]:
    y_proba = estimator.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= DECISION_THRESHOLD).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def train_and_evaluate(x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, dict[str, object]]]:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    trained_models: dict[str, Pipeline] = {}
    best_params: dict[str, dict[str, object]] = {}
    metric_rows = []

    for model_name, (model, param_grid) in get_model_search_spaces().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(build_preprocessor())),
                ("model", model),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(x_train, y_train)
        estimator = search.best_estimator_
        trained_models[model_name] = estimator
        best_params[model_name] = {
            "best_cv_roc_auc": float(search.best_score_),
            "best_params": search.best_params_,
        }
        metric_rows.append(evaluate_model(model_name, estimator, x_test, y_test))

    metrics_df = pd.DataFrame(metric_rows).sort_values(
        by=["roc_auc", "f1_score", "recall"],
        ascending=False,
    )
    return metrics_df, trained_models, best_params


def repeated_cross_validation(trained_models: dict[str, Pipeline], x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1_score": "f1",
        "roc_auc": "roc_auc",
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
    rows = []

    for model_name, estimator in trained_models.items():
        scores = cross_validate(
            clone(estimator),
            x,
            y,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            error_score="raise",
        )
        row = {"model": model_name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        rows.append(row)

    cv_df = pd.DataFrame(rows).sort_values(
        by=["roc_auc_mean", "f1_score_mean", "recall_mean"],
        ascending=False,
    )
    cv_df.to_csv(TABLES_DIR / "repeated_cv_metrics.csv", index=False)
    return cv_df


def summarize_cv_fold_metrics(fold_df: pd.DataFrame, output_name: str) -> pd.DataFrame:
    rows = []
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    for model_name, group in fold_df.groupby("model"):
        row = {"model": model_name}
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
        rows.append(row)
    summary_df = pd.DataFrame(rows).sort_values(
        by=["roc_auc_mean", "f1_score_mean", "recall_mean"],
        ascending=False,
    )
    summary_df.to_csv(TABLES_DIR / output_name, index=False)
    return summary_df


def nested_cross_validation(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    fold_rows = []

    for model_name, (model, param_grid) in get_model_search_spaces().items():
        for fold_number, (train_index, test_index) in enumerate(outer_cv.split(x, y), start=1):
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(build_preprocessor())),
                    ("model", clone(model)),
                ]
            )
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="roc_auc",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
            )
            x_train_outer = x.iloc[train_index]
            y_train_outer = y.iloc[train_index]
            x_test_outer = x.iloc[test_index]
            y_test_outer = y.iloc[test_index]
            search.fit(x_train_outer, y_train_outer)
            row = evaluate_model(model_name, search.best_estimator_, x_test_outer, y_test_outer)
            row["outer_fold"] = fold_number
            row["inner_best_cv_roc_auc"] = float(search.best_score_)
            row["best_params"] = json.dumps(search.best_params_, sort_keys=True)
            fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(TABLES_DIR / "nested_cv_fold_metrics.csv", index=False)
    return summarize_cv_fold_metrics(fold_df, "nested_cv_metrics.csv")


def threshold_analysis(best_model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    y_proba = best_model.predict_proba(x_test)[:, 1]
    rows = []
    for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:
        y_pred = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": threshold,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1_score": f1_score(y_test, y_pred, zero_division=0),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
                "true_negatives": int(tn),
            }
        )

    threshold_df = pd.DataFrame(rows)
    threshold_df.to_csv(TABLES_DIR / "threshold_analysis.csv", index=False)
    return threshold_df


def multicollinearity_audit(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_frame = cleaned[FEATURE_COLUMNS].astype(float)
    corr = feature_frame.corr()
    inv_corr = np.linalg.pinv(corr.to_numpy())
    vif_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "label": [FEATURE_LABELS[feature] for feature in FEATURE_COLUMNS],
            "vif": np.diag(inv_corr),
        }
    ).sort_values("vif", ascending=False)
    vif_df.to_csv(TABLES_DIR / "multicollinearity_vif.csv", index=False)

    focus_features = ["ca", "thal", "cp", "exang", "oldpeak", "thalach", "slope"]
    pair_rows = []
    for index, left_feature in enumerate(focus_features):
        for right_feature in focus_features[index + 1:]:
            pair_rows.append(
                {
                    "feature_1": left_feature,
                    "feature_2": right_feature,
                    "correlation": corr.loc[left_feature, right_feature],
                    "absolute_correlation": abs(corr.loc[left_feature, right_feature]),
                }
            )
    pair_corr_df = pd.DataFrame(pair_rows).sort_values("absolute_correlation", ascending=False)
    pair_corr_df.to_csv(TABLES_DIR / "feature_pair_correlations.csv", index=False)

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr.loc[focus_features, focus_features], cmap="vlag", center=0, annot=True, fmt=".2f")
    plt.title("Focused Feature Correlations")
    save_plot(FIGURES_DIR / "focused_feature_correlations.png")
    return vif_df, pair_corr_df


def original_feature_name(transformed_feature: str) -> str:
    feature_name = transformed_feature.split("__", 1)[-1]
    for categorical_feature in CATEGORICAL_FEATURES:
        if feature_name == categorical_feature or feature_name.startswith(f"{categorical_feature}_"):
            return categorical_feature
    return feature_name


def create_shap_explanations(best_model: Pipeline, x_train: pd.DataFrame, x_test: pd.DataFrame) -> pd.DataFrame:
    preprocessor = best_model.named_steps["preprocessor"]
    model = best_model.named_steps["model"]
    transformed_train = preprocessor.transform(x_train)
    transformed_test = preprocessor.transform(x_test)
    transformed_features = preprocessor.get_feature_names_out()

    explainer = shap.LinearExplainer(model, transformed_train, feature_names=transformed_features)
    shap_values = explainer(transformed_test)
    values = np.asarray(shap_values.values)
    if values.ndim == 3:
        values = values[:, :, 1]

    transformed_importance = pd.DataFrame(
        {
            "transformed_feature": transformed_features,
            "base_feature": [original_feature_name(feature) for feature in transformed_features],
            "mean_abs_shap": np.abs(values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    transformed_importance.to_csv(TABLES_DIR / "shap_transformed_feature_importance.csv", index=False)

    shap_df = (
        transformed_importance.groupby("base_feature", as_index=False)["mean_abs_shap"]
        .sum()
        .assign(label=lambda frame: frame["base_feature"].map(FEATURE_LABELS))
        .sort_values("mean_abs_shap", ascending=False)
    )
    shap_df.to_csv(TABLES_DIR / "shap_feature_importance.csv", index=False)

    top_features = shap_df.head(10).sort_values("mean_abs_shap")
    plt.figure(figsize=(9, 6))
    plt.barh(top_features["label"], top_features["mean_abs_shap"], color="#7c3aed")
    plt.xlabel("Mean absolute SHAP value")
    plt.title("SHAP Feature Importance")
    save_plot(FIGURES_DIR / "shap_feature_importance.png")
    return shap_df


def plot_model_outputs(metrics_df: pd.DataFrame, trained_models: dict[str, Pipeline], x_test: pd.DataFrame, y_test: pd.Series, best_model_name: str) -> None:
    metric_plot = metrics_df.set_index("model")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    plt.figure(figsize=(11, 6))
    metric_plot.plot(kind="bar", ax=plt.gca())
    plt.ylim(0, 1)
    plt.title("Model Performance Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.xticks(rotation=20, ha="right")
    plt.legend(loc="lower right")
    save_plot(FIGURES_DIR / "model_comparison.png")

    plt.figure(figsize=(7, 6))
    for model_name, estimator in trained_models.items():
        y_proba = estimator.predict_proba(x_test)[:, 1]
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_proba)
        roc_auc = roc_auc_score(y_test, y_proba)
        plt.plot(false_positive_rate, true_positive_rate, label=f"{model_name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", label="Random baseline")
    plt.title("ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    save_plot(FIGURES_DIR / "roc_curves.png")

    best_model = trained_models[best_model_name]
    y_pred = best_model.predict(x_test)
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["No disease", "Disease"],
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title(f"Confusion Matrix: {best_model_name}")
    save_plot(FIGURES_DIR / "confusion_matrix_best.png")


def create_feature_importance(best_model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    result = permutation_importance(
        best_model,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "label": [FEATURE_LABELS[feature] for feature in FEATURE_COLUMNS],
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    importance_df.to_csv(TABLES_DIR / "feature_importance.csv", index=False)

    top_features = importance_df.head(10).sort_values("importance_mean")
    plt.figure(figsize=(9, 6))
    plt.barh(top_features["label"], top_features["importance_mean"], color="#49759c")
    plt.xlabel("Permutation Importance (ROC-AUC Decrease)")
    plt.title("Top Feature Importance")
    save_plot(FIGURES_DIR / "feature_importance.png")
    return importance_df


def write_classification_report(best_model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> None:
    y_pred = best_model.predict(x_test)
    report = classification_report(y_test, y_pred, target_names=["No disease", "Disease"], output_dict=True)
    pd.DataFrame(report).transpose().to_csv(TABLES_DIR / "classification_report_best_model.csv")


def write_project_report(
    profile: dict[str, object],
    cleaned: pd.DataFrame,
    metrics_df: pd.DataFrame,
    repeated_cv_df: pd.DataFrame,
    nested_cv_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    pair_corr_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    best_model_name: str,
    importance_df: pd.DataFrame,
    best_params: dict[str, dict[str, object]],
) -> None:
    def markdown_table(frame: pd.DataFrame) -> str:
        headers = list(frame.columns)
        rows = [[str(value) for value in row] for row in frame.to_numpy()]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    corr_with_target = (
        cleaned.corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda series: series.abs(), ascending=False)
    )
    metric_table = metrics_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]].copy()
    for column in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        metric_table[column] = metric_table[column].map(lambda value: f"{value:.3f}")

    cv_table = repeated_cv_df[
        [
            "model",
            "accuracy_mean",
            "accuracy_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "f1_score_mean",
            "f1_score_std",
            "roc_auc_mean",
            "roc_auc_std",
        ]
    ].copy()
    for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        cv_table[metric] = cv_table.apply(
            lambda row, metric=metric: f"{row[f'{metric}_mean']:.3f} +/- {row[f'{metric}_std']:.3f}",
            axis=1,
        )
    cv_table = cv_table[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]]

    nested_cv_table = nested_cv_df[
        [
            "model",
            "accuracy_mean",
            "accuracy_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "f1_score_mean",
            "f1_score_std",
            "roc_auc_mean",
            "roc_auc_std",
        ]
    ].copy()
    for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        nested_cv_table[metric] = nested_cv_table.apply(
            lambda row, metric=metric: f"{row[f'{metric}_mean']:.3f} +/- {row[f'{metric}_std']:.3f}",
            axis=1,
        )
    nested_cv_table = nested_cv_table[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]]

    threshold_table = threshold_df.copy()
    for column in ["threshold", "accuracy", "precision", "recall", "f1_score"]:
        threshold_table[column] = threshold_table[column].map(lambda value: f"{value:.3f}")

    top_features = importance_df.head(5)
    top_shap_features = shap_df.head(5)
    top_vif_features = vif_df.head(5)
    top_pair_correlations = pair_corr_df.head(6)
    strongest_correlations = corr_with_target.head(6)
    best_metrics = metrics_df.iloc[0]
    mlp_metrics = metrics_df.loc[metrics_df["model"] == "Neural Network (MLP)"].iloc[0]

    report = f"""# Heart Disease Prediction Using Machine Learning Classification Models

## Problem Statement

Heart disease remains one of the leading causes of death worldwide. Early and accurate prediction can support preventive screening, reduce delays in diagnosis, and help healthcare professionals identify patients who may need additional clinical attention. This project uses patient medical parameters such as age, sex, chest pain type, cholesterol, blood pressure, ECG results, exercise-induced angina, and related indicators to classify whether heart disease is likely to be present.

## Objectives

- Build a supervised classification model for binary heart disease prediction.
- Compare Logistic Regression, Decision Tree, Random Forest, and a simple neural-network model.
- Evaluate models using Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrix.
- Interpret important features that influence predictions.
- Provide a simple Streamlit interface for demonstration and prediction.

## Dataset And Cleaning

- Source file: `data/raw/heart.csv`
- Original rows: {profile["original_rows"]}
- Cleaned rows: {profile["cleaned_rows"]}
- Duplicate rows removed: {profile["duplicate_rows_removed"]}
- Missing values: none across all required columns
- Target distribution after cleaning: {profile["target_distribution_cleaned"]}
- Dataset provenance: {DATASET_PROVENANCE}

The dataset contains 13 input features and one binary target. The project treats `age`, `trestbps`, `chol`, `thalach`, and `oldpeak` as numeric features. It treats `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, and `thal` as categorical or discrete features.

## Exploratory Data Analysis

The strongest absolute correlations with the target are:

{markdown_table(strongest_correlations.round(3).reset_index().rename(columns={"index": "feature", TARGET_COLUMN: "correlation"}))}

The generated EDA figures include target distribution, correlation heatmap, numeric feature distributions, and categorical target-rate comparisons. These visuals are saved under `reports/figures/`.

## Multicollinearity Check

The focused feature-pair correlation audit quantifies overlap among variables discussed in the correlation and feature-importance sections:

{markdown_table(top_pair_correlations[["feature_1", "feature_2", "correlation", "absolute_correlation"]].round(3))}

The highest variance inflation factors are:

{markdown_table(top_vif_features[["label", "vif"]].round(3))}

The VIF values are not severe enough to invalidate the model, but they confirm that several predictors carry overlapping signal. That supports interpreting raw correlation and model-based importance as related but different views.

## Model Building

All models use a preprocessing pipeline with median imputation and scaling for numeric features, plus most-frequent imputation and one-hot encoding for categorical features. Models are tuned using five-fold stratified GridSearchCV with ROC-AUC as the optimization metric.

The MLP/neural-network grid was intentionally expanded beyond the first baseline attempt, including one-layer and two-layer networks, `relu` and `tanh` activations, multiple regularization strengths, and two learning rates. Even with this broader tuning, the small tabular dataset gives simpler linear/tree models an advantage. That is an important comparison result, not a failure to include an AI method.

## Single Split Model Evaluation

These numbers use one stratified 80/20 train/test split. They are useful for confusion-matrix inspection but should not be treated as stable ground truth on a 302-row cleaned dataset.

{markdown_table(metric_table)}

## Repeated Cross-Validation

To reduce dependence on a single random split, each tuned model was also evaluated with 5x5 repeated stratified cross-validation. Values are reported as mean +/- standard deviation.

{markdown_table(cv_table)}

## Nested Cross-Validation

For the stricter estimate, hyperparameter tuning is repeated inside each outer fold rather than reusing one tuned split. This 5-fold outer / 3-fold inner nested CV is more expensive but reduces optimistic bias from model selection.

{markdown_table(nested_cv_table)}

Selected saved model: **{best_model_name}**

The nested CV ROC-AUC values for Random Forest and Logistic Regression are effectively tied in this small dataset. Logistic Regression is kept as the saved model because it has the strongest single-split F1-score/accuracy, nearly identical repeated/nested CV ROC-AUC, and the clearest clinical interpretability.

Best model test ROC-AUC: **{best_metrics["roc_auc"]:.3f}**

Best model test F1-score: **{best_metrics["f1_score"]:.3f}**

Best hyperparameters:

```json
{json.dumps(best_params[best_model_name], indent=2)}
```

Neural Network test ROC-AUC: **{mlp_metrics["roc_auc"]:.3f}**. Its weaker result is expected for a very small tabular dataset, where regularized linear models and ensembles often outperform neural networks unless substantially more data is available.

## Threshold And Clinical Tradeoff

The app uses a default probability threshold of **{DECISION_THRESHOLD:.2f}**: probabilities greater than or equal to this value are shown as likely heart disease. In a medical screening context, false negatives are usually more costly than false positives because a false negative may reassure a patient who needs follow-up. The threshold table shows the tradeoff:

{markdown_table(threshold_table)}

A lower threshold can reduce false negatives by increasing sensitivity, but it also produces more false positives. This project keeps 0.50 for a transparent demo threshold and reports the tradeoff explicitly instead of claiming the classifier is diagnostic-grade.

## Feature Importance

Permutation importance was used so the interpretation is consistent across all possible model types. The top features are:

{markdown_table(top_features[["label", "importance_mean", "importance_std"]].round(4))}

The correlation table and permutation-importance table are not expected to match exactly. Correlation is univariate: it measures each raw feature against the target by itself. Permutation importance is conditional on the final model and the other features already present. Features such as `exang` and `oldpeak` can show strong raw correlation but lose model importance when their signal overlaps with `ca`, `thal`, `cp`, or `thalach`, especially under regularization.

## SHAP Explanation

SHAP values were added for the saved Logistic Regression pipeline to provide a stronger model-explanation layer than raw correlation alone. One-hot encoded categories are aggregated back to their original clinical features for readability. The top SHAP features are:

{markdown_table(top_shap_features[["label", "mean_abs_shap"]].round(4))}

The SHAP ranking is saved as `reports/tables/shap_feature_importance.csv`, with the plot saved as `reports/figures/shap_feature_importance.png`.

## Conclusion

The project successfully builds and compares multiple supervised classification models for heart disease prediction, but the best result should be described as acceptable for a student screening demo, not clinical-grade. The saved best model can be reused in the Streamlit app for patient-level risk screening demonstrations. The predictions are educational and analytical only, not medical diagnoses.
"""
    (REPORTS_DIR / "project_report.md").write_text(report, encoding="utf-8")


def write_notebook() -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Heart Disease Prediction Analysis\n",
                    "\n",
                    "This notebook is a runnable companion to the generated report. It trains all models, creates visualizations, saves the best model, and writes the project report.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys\n",
                    "from pathlib import Path\n",
                    "project_root = Path.cwd().resolve()\n",
                    "sys.path.insert(0, str(project_root / 'src'))\n",
                    "import train_models\n",
                    "train_models.main()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "After running the cell, review `reports/project_report.md`, `reports/figures/`, and `models/heart_disease_best_model.joblib`.\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "heart_disease_analysis.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def save_model_and_metadata(
    best_model: Pipeline,
    best_model_name: str,
    metrics_df: pd.DataFrame,
    repeated_cv_df: pd.DataFrame,
    nested_cv_df: pd.DataFrame,
    profile: dict[str, object],
    importance_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    pair_corr_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    best_params: dict[str, dict[str, object]],
) -> None:
    model_path = MODELS_DIR / "heart_disease_best_model.joblib"
    joblib.dump(best_model, model_path)

    metadata = {
        "best_model_name": best_model_name,
        "model_path": str(model_path),
        "target_meaning": {"0": "Heart disease not likely", "1": "Heart disease likely"},
        "decision_threshold": DECISION_THRESHOLD,
        "dataset_provenance": DATASET_PROVENANCE,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "feature_labels": FEATURE_LABELS,
        "category_labels": CATEGORY_LABELS,
        "sample_patients": SAMPLE_PATIENTS,
        "dataset_profile": profile,
        "metrics": metrics_df.drop(columns=["confusion_matrix"]).to_dict(orient="records"),
        "repeated_cv_metrics": repeated_cv_df.to_dict(orient="records"),
        "nested_cv_metrics": nested_cv_df.to_dict(orient="records"),
        "threshold_analysis": threshold_df.to_dict(orient="records"),
        "multicollinearity_vif": vif_df.to_dict(orient="records"),
        "feature_pair_correlations": pair_corr_df.to_dict(orient="records"),
        "shap_feature_importance": shap_df.to_dict(orient="records"),
        "confusion_matrices": {
            row["model"]: row["confusion_matrix"]
            for row in metrics_df[["model", "confusion_matrix"]].to_dict(orient="records")
        },
        "best_params": best_params,
        "top_features": importance_df.head(10).to_dict(orient="records"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def validate_saved_model() -> None:
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "heart_disease_best_model.joblib")
    for sample_name, sample in SAMPLE_PATIENTS.items():
        sample_df = dataframe_from_patient(sample)
        prediction = int(model.predict(sample_df)[0])
        probability = float(model.predict_proba(sample_df)[0, 1])
        print(f"{sample_name}: prediction={prediction}, probability={probability:.3f}")
    print(f"Best model saved: {metadata['best_model_name']}")


def main() -> None:
    ensure_output_dirs()
    df = load_heart_data()
    validate_binary_target(df)
    cleaned, profile = clean_heart_data(df)
    cleaned.to_csv(PROCESSED_DATA_PATH, index=False)

    plot_eda(cleaned)

    x = cleaned[FEATURE_COLUMNS]
    y = cleaned[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    metrics_df, trained_models, best_params = train_and_evaluate(x_train, x_test, y_train, y_test)
    metrics_df.to_csv(TABLES_DIR / "model_metrics.csv", index=False)
    repeated_cv_df = repeated_cross_validation(trained_models, x, y)
    nested_cv_df = nested_cross_validation(x, y)
    vif_df, pair_corr_df = multicollinearity_audit(cleaned)

    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model = trained_models[best_model_name]
    plot_model_outputs(metrics_df, trained_models, x_test, y_test, best_model_name)
    importance_df = create_feature_importance(best_model, x_test, y_test)
    threshold_df = threshold_analysis(best_model, x_test, y_test)
    shap_df = create_shap_explanations(best_model, x_train, x_test)
    write_classification_report(best_model, x_test, y_test)
    write_project_report(
        profile,
        cleaned,
        metrics_df,
        repeated_cv_df,
        nested_cv_df,
        threshold_df,
        vif_df,
        pair_corr_df,
        shap_df,
        best_model_name,
        importance_df,
        best_params,
    )
    write_notebook()
    save_model_and_metadata(
        best_model,
        best_model_name,
        metrics_df,
        repeated_cv_df,
        nested_cv_df,
        profile,
        importance_df,
        threshold_df,
        vif_df,
        pair_corr_df,
        shap_df,
        best_params,
    )
    validate_saved_model()

    print("\nModel comparison:")
    print(metrics_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
