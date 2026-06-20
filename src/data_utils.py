from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "heart.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "heart_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

DATASET_PROVENANCE = (
    "This CSV matches the common Kaggle heart-disease-uci / UCI Cleveland derivative. "
    "It uses recoded categorical values, including ca values from 0 to 4 and thal values "
    "from 0 to 3, instead of the original UCI thal codes."
)

EXPECTED_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

TARGET_COLUMN = "target"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Major vessels colored by fluoroscopy",
    "thal": "Thalassemia category",
}

CATEGORY_LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {
        0: "Typical angina",
        1: "Atypical angina",
        2: "Non-anginal pain",
        3: "Asymptomatic",
    },
    "fbs": {0: "False", 1: "True"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality", 2: "Probable/definite LVH"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "ca": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels", 4: "4 vessels"},
    "thal": {0: "Unknown", 1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
}

SAMPLE_PATIENTS = {
    "lower_risk_example": {
        "age": 57,
        "sex": 1,
        "cp": 0,
        "trestbps": 150,
        "chol": 276,
        "fbs": 0,
        "restecg": 0,
        "thalach": 112,
        "exang": 1,
        "oldpeak": 1.6,
        "slope": 1,
        "ca": 2,
        "thal": 3,
    },
    "high_probability_positive_example": {
        "age": 41,
        "sex": 0,
        "cp": 1,
        "trestbps": 120,
        "chol": 204,
        "fbs": 0,
        "restecg": 1,
        "thalach": 172,
        "exang": 0,
        "oldpeak": 0.0,
        "slope": 2,
        "ca": 0,
        "thal": 2,
    },
    "borderline_positive_example": {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1,
    },
}


def ensure_output_dirs() -> None:
    for path in [PROCESSED_DATA_PATH.parent, MODELS_DIR, FIGURES_DIR, TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_heart_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    extra_columns = [column for column in df.columns if column not in EXPECTED_COLUMNS]

    if missing_columns or extra_columns:
        raise ValueError(
            "Dataset schema mismatch. "
            f"Missing columns: {missing_columns}. Extra columns: {extra_columns}."
        )

    return df[EXPECTED_COLUMNS].copy()


def clean_heart_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    original_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    cleaned = df.drop_duplicates().reset_index(drop=True)

    profile = {
        "original_rows": original_rows,
        "cleaned_rows": len(cleaned),
        "duplicate_rows_removed": duplicate_rows,
        "missing_values": {column: int(value) for column, value in df.isna().sum().items()},
        "target_distribution_original": {
            str(key): int(value)
            for key, value in df[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "target_distribution_cleaned": {
            str(key): int(value)
            for key, value in cleaned[TARGET_COLUMN].value_counts().sort_index().items()
        },
    }
    return cleaned, profile


def validate_binary_target(df: pd.DataFrame) -> None:
    target_values = sorted(df[TARGET_COLUMN].dropna().unique().tolist())
    if target_values != [0, 1]:
        raise ValueError(f"Expected binary target values [0, 1], got {target_values}.")


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def dataframe_from_patient(patient: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{column: patient[column] for column in FEATURE_COLUMNS}])
