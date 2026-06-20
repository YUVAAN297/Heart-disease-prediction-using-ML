from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "heart_disease_best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def select_category(label: str, options: dict[str, str], default: int) -> int:
    normalized = {int(key): value for key, value in options.items()}
    formatted = {f"{key} - {value}": key for key, value in normalized.items()}
    default_label = next(item for item, value in formatted.items() if value == default)
    selected = st.selectbox(label, list(formatted.keys()), index=list(formatted.keys()).index(default_label))
    return formatted[selected]


def risk_band(probability: float) -> tuple[str, str]:
    if probability >= 0.70:
        return "High", "#b42318"
    if probability >= 0.40:
        return "Moderate", "#b54708"
    return "Lower", "#027a48"


def main() -> None:
    st.set_page_config(page_title="Heart Disease Prediction", page_icon="H", layout="wide")
    st.title("Heart Disease Prediction")
    st.caption("Machine learning classification demo using Logistic Regression, Decision Tree, Random Forest, and Neural Network models.")

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Model files were not found. Run `python src/train_models.py` before starting the app.")
        st.stop()

    model = load_model()
    metadata = load_metadata()
    category_labels = metadata["category_labels"]
    decision_threshold = float(metadata.get("decision_threshold", 0.5))

    with st.sidebar:
        st.header("Project Model")
        st.metric("Best model", metadata["best_model_name"])
        best_metrics = metadata["metrics"][0]
        st.metric("ROC-AUC", f"{best_metrics['roc_auc']:.3f}")
        st.metric("F1-score", f"{best_metrics['f1_score']:.3f}")
        if metadata.get("repeated_cv_metrics"):
            best_cv = next(
                row for row in metadata["repeated_cv_metrics"]
                if row["model"] == metadata["best_model_name"]
            )
            st.metric("Repeated CV ROC-AUC", f"{best_cv['roc_auc_mean']:.3f} +/- {best_cv['roc_auc_std']:.3f}")
        if metadata.get("nested_cv_metrics"):
            nested_cv = next(
                row for row in metadata["nested_cv_metrics"]
                if row["model"] == metadata["best_model_name"]
            )
            st.metric("Nested CV ROC-AUC", f"{nested_cv['roc_auc_mean']:.3f} +/- {nested_cv['roc_auc_std']:.3f}")

    st.subheader("Patient Parameters")
    left, middle, right = st.columns(3)

    with left:
        age = st.number_input("Age", min_value=18, max_value=100, value=54, step=1)
        sex = select_category("Sex", category_labels["sex"], default=1)
        cp = select_category("Chest pain type", category_labels["cp"], default=0)
        trestbps = st.number_input("Resting blood pressure", min_value=80, max_value=220, value=130, step=1)

    with middle:
        chol = st.number_input("Serum cholesterol", min_value=100, max_value=650, value=240, step=1)
        fbs = select_category("Fasting blood sugar > 120 mg/dl", category_labels["fbs"], default=0)
        restecg = select_category("Resting ECG result", category_labels["restecg"], default=1)
        thalach = st.number_input("Maximum heart rate achieved", min_value=60, max_value=230, value=150, step=1)

    with right:
        exang = select_category("Exercise-induced angina", category_labels["exang"], default=0)
        oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
        slope = select_category("Slope of peak exercise ST segment", category_labels["slope"], default=1)
        ca = select_category("Major vessels colored by fluoroscopy", category_labels["ca"], default=0)
        thal = select_category("Thalassemia category", category_labels["thal"], default=2)

    patient = pd.DataFrame(
        [
            {
                "age": age,
                "trestbps": trestbps,
                "chol": chol,
                "thalach": thalach,
                "oldpeak": oldpeak,
                "sex": sex,
                "cp": cp,
                "fbs": fbs,
                "restecg": restecg,
                "exang": exang,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }
        ]
    )
    patient = patient[metadata["feature_columns"]]

    probability = float(model.predict_proba(patient)[0, 1])
    prediction = int(probability >= decision_threshold)
    band, color = risk_band(probability)

    st.divider()
    result_left, result_right = st.columns([1, 2])
    with result_left:
        st.metric("Predicted probability", f"{probability:.1%}")
        st.caption(f"Decision threshold: {decision_threshold:.2f}")
        st.markdown(f"<h3 style='color:{color}; margin-top:0'>{band} risk band</h3>", unsafe_allow_html=True)
    with result_right:
        if prediction == 1:
            st.warning("Model prediction: heart disease is likely present.")
        else:
            st.success("Model prediction: heart disease is not likely present.")
        st.info("This is an educational ML demo and must not be used as a medical diagnosis. Lower thresholds may reduce false negatives but increase false positives; consult qualified healthcare professionals for clinical decisions.")

    factor_tab, shap_tab = st.tabs(["Permutation Importance", "SHAP Explanation"])
    with factor_tab:
        st.subheader("Top Model Factors")
        top_features = pd.DataFrame(metadata["top_features"])[["label", "importance_mean"]].rename(
            columns={"label": "Feature", "importance_mean": "Importance"}
        )
        st.bar_chart(top_features.set_index("Feature"))
    with shap_tab:
        st.subheader("SHAP Feature Contributions")
        shap_features = pd.DataFrame(metadata["shap_feature_importance"])[["label", "mean_abs_shap"]].rename(
            columns={"label": "Feature", "mean_abs_shap": "Mean absolute SHAP"}
        )
        st.bar_chart(shap_features.set_index("Feature"))
        st.caption("SHAP values are aggregated back from one-hot encoded model inputs to the original clinical features.")


if __name__ == "__main__":
    main()
