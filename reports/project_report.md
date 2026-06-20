# Heart Disease Prediction Using Machine Learning Classification Models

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
- Original rows: 303
- Cleaned rows: 302
- Duplicate rows removed: 1
- Missing values: none across all required columns
- Target distribution after cleaning: {'0': 138, '1': 164}
- Dataset provenance: This CSV matches the common Kaggle heart-disease-uci / UCI Cleveland derivative. It uses recoded categorical values, including ca values from 0 to 4 and thal values from 0 to 3, instead of the original UCI thal codes.

The dataset contains 13 input features and one binary target. The project treats `age`, `trestbps`, `chol`, `thalach`, and `oldpeak` as numeric features. It treats `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, and `thal` as categorical or discrete features.

## Exploratory Data Analysis

The strongest absolute correlations with the target are:

| feature | correlation |
| --- | --- |
| exang | -0.436 |
| cp | 0.432 |
| oldpeak | -0.429 |
| thalach | 0.42 |
| ca | -0.409 |
| slope | 0.344 |

The generated EDA figures include target distribution, correlation heatmap, numeric feature distributions, and categorical target-rate comparisons. These visuals are saved under `reports/figures/`.

## Multicollinearity Check

The focused feature-pair correlation audit quantifies overlap among variables discussed in the correlation and feature-importance sections:

| feature_1 | feature_2 | correlation | absolute_correlation |
| --- | --- | --- | --- |
| oldpeak | slope | -0.576 | 0.576 |
| cp | exang | -0.393 | 0.393 |
| thalach | slope | 0.385 | 0.385 |
| exang | thalach | -0.377 | 0.377 |
| oldpeak | thalach | -0.342 | 0.342 |
| cp | thalach | 0.293 | 0.293 |

The highest variance inflation factors are:

| label | vif |
| --- | --- |
| ST depression induced by exercise | 1.706 |
| Slope of peak exercise ST segment | 1.637 |
| Maximum heart rate achieved | 1.608 |
| Age | 1.451 |
| Exercise-induced angina | 1.4 |

The VIF values are not severe enough to invalidate the model, but they confirm that several predictors carry overlapping signal. That supports interpreting raw correlation and model-based importance as related but different views.

## Model Building

All models use a preprocessing pipeline with median imputation and scaling for numeric features, plus most-frequent imputation and one-hot encoding for categorical features. Models are tuned using five-fold stratified GridSearchCV with ROC-AUC as the optimization metric.

The MLP/neural-network grid was intentionally expanded beyond the first baseline attempt, including one-layer and two-layer networks, `relu` and `tanh` activations, multiple regularization strengths, and two learning rates. Even with this broader tuning, the small tabular dataset gives simpler linear/tree models an advantage. That is an important comparison result, not a failure to include an AI method.

## Single Split Model Evaluation

These numbers use one stratified 80/20 train/test split. They are useful for confusion-matrix inspection but should not be treated as stable ground truth on a 302-row cleaned dataset.

| model | accuracy | precision | recall | f1_score | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.852 | 0.833 | 0.909 | 0.870 | 0.894 |
| Random Forest | 0.770 | 0.744 | 0.879 | 0.806 | 0.891 |
| Neural Network (MLP) | 0.770 | 0.788 | 0.788 | 0.788 | 0.865 |
| Decision Tree | 0.705 | 0.692 | 0.818 | 0.750 | 0.743 |

## Repeated Cross-Validation

To reduce dependence on a single random split, each tuned model was also evaluated with 5x5 repeated stratified cross-validation. Values are reported as mean +/- standard deviation.

| model | accuracy | precision | recall | f1_score | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.842 +/- 0.053 | 0.832 +/- 0.055 | 0.893 +/- 0.054 | 0.860 +/- 0.046 | 0.919 +/- 0.035 |
| Logistic Regression | 0.854 +/- 0.048 | 0.849 +/- 0.059 | 0.895 +/- 0.049 | 0.870 +/- 0.041 | 0.919 +/- 0.034 |
| Neural Network (MLP) | 0.825 +/- 0.045 | 0.823 +/- 0.049 | 0.868 +/- 0.060 | 0.844 +/- 0.039 | 0.906 +/- 0.033 |
| Decision Tree | 0.783 +/- 0.049 | 0.788 +/- 0.057 | 0.831 +/- 0.071 | 0.806 +/- 0.045 | 0.829 +/- 0.043 |

## Nested Cross-Validation

For the stricter estimate, hyperparameter tuning is repeated inside each outer fold rather than reusing one tuned split. This 5-fold outer / 3-fold inner nested CV is more expensive but reduces optimistic bias from model selection.

| model | accuracy | precision | recall | f1_score | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.841 +/- 0.057 | 0.840 +/- 0.079 | 0.885 +/- 0.052 | 0.859 +/- 0.045 | 0.915 +/- 0.045 |
| Logistic Regression | 0.854 +/- 0.059 | 0.864 +/- 0.086 | 0.884 +/- 0.044 | 0.870 +/- 0.044 | 0.914 +/- 0.047 |
| Neural Network (MLP) | 0.794 +/- 0.041 | 0.806 +/- 0.072 | 0.836 +/- 0.070 | 0.816 +/- 0.034 | 0.880 +/- 0.044 |
| Decision Tree | 0.798 +/- 0.047 | 0.781 +/- 0.048 | 0.878 +/- 0.071 | 0.825 +/- 0.041 | 0.817 +/- 0.062 |

Selected saved model: **Logistic Regression**

The nested CV ROC-AUC values for Random Forest and Logistic Regression are effectively tied in this small dataset. Logistic Regression is kept as the saved model because it has the strongest single-split F1-score/accuracy, nearly identical repeated/nested CV ROC-AUC, and the clearest clinical interpretability.

Best model test ROC-AUC: **0.894**

Best model test F1-score: **0.870**

Best hyperparameters:

```json
{
  "best_cv_roc_auc": 0.9111370111370112,
  "best_params": {
    "model__C": 0.1,
    "model__class_weight": null
  }
}
```

Neural Network test ROC-AUC: **0.865**. Its weaker result is expected for a very small tabular dataset, where regularized linear models and ensembles often outperform neural networks unless substantially more data is available.

## Threshold And Clinical Tradeoff

The app uses a default probability threshold of **0.50**: probabilities greater than or equal to this value are shown as likely heart disease. In a medical screening context, false negatives are usually more costly than false positives because a false negative may reassure a patient who needs follow-up. The threshold table shows the tradeoff:

| threshold | accuracy | precision | recall | f1_score | false_positives | false_negatives | true_positives | true_negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.300 | 0.738 | 0.689 | 0.939 | 0.795 | 14 | 2 | 31 | 14 |
| 0.400 | 0.787 | 0.750 | 0.909 | 0.822 | 10 | 3 | 30 | 18 |
| 0.500 | 0.852 | 0.833 | 0.909 | 0.870 | 6 | 3 | 30 | 22 |
| 0.600 | 0.820 | 0.867 | 0.788 | 0.825 | 4 | 7 | 26 | 24 |
| 0.700 | 0.705 | 0.826 | 0.576 | 0.679 | 4 | 14 | 19 | 24 |

A lower threshold can reduce false negatives by increasing sensitivity, but it also produces more false positives. This project keeps 0.50 for a transparent demo threshold and reports the tradeoff explicitly instead of claiming the classifier is diagnostic-grade.

## Feature Importance

Permutation importance was used so the interpretation is consistent across all possible model types. The top features are:

| label | importance_mean | importance_std |
| --- | --- | --- |
| Major vessels colored by fluoroscopy | 0.0679 | 0.0142 |
| Sex | 0.0311 | 0.0142 |
| Maximum heart rate achieved | 0.0302 | 0.0169 |
| Thalassemia category | 0.0286 | 0.0256 |
| Chest pain type | 0.028 | 0.0199 |

The correlation table and permutation-importance table are not expected to match exactly. Correlation is univariate: it measures each raw feature against the target by itself. Permutation importance is conditional on the final model and the other features already present. Features such as `exang` and `oldpeak` can show strong raw correlation but lose model importance when their signal overlaps with `ca`, `thal`, `cp`, or `thalach`, especially under regularization.

## SHAP Explanation

SHAP values were added for the saved Logistic Regression pipeline to provide a stronger model-explanation layer than raw correlation alone. One-hot encoded categories are aggregated back to their original clinical features for readability. The top SHAP features are:

| label | mean_abs_shap |
| --- | --- |
| Thalassemia category | 0.5452 |
| Chest pain type | 0.543 |
| Major vessels colored by fluoroscopy | 0.4231 |
| ST depression induced by exercise | 0.3031 |
| Maximum heart rate achieved | 0.2796 |

The SHAP ranking is saved as `reports/tables/shap_feature_importance.csv`, with the plot saved as `reports/figures/shap_feature_importance.png`.

## Conclusion

The project successfully builds and compares multiple supervised classification models for heart disease prediction, but the best result should be described as acceptable for a student screening demo, not clinical-grade. The saved best model can be reused in the Streamlit app for patient-level risk screening demonstrations. The predictions are educational and analytical only, not medical diagnoses.
