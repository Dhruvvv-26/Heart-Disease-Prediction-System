"""
Data ingestion, clinical schema normalization, and leak-free preprocessing for
both cohort-pure screening tiers:
  - 'basic': 70,000-row Kaggle Cardiovascular Disease dataset (cardio_train.csv)
             with 11 home-accessible inputs + engineered BMI & Pulse Pressure.
  - 'full':  920-row multi-site UCI Heart Disease dataset (heart_disease_uci.csv)
             with 13 clinical ECG/stress-test/imaging inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ── Tier 1: Full Clinical Schema (UCI Heart Disease, 13 features) ─────────────
NUMERIC_FEATURES: List[str] = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY_FEATURES: List[str] = ["sex", "fbs", "exang"]
CATEGORICAL_FEATURES: List[str] = ["cp", "restecg", "slope", "thal"]
FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# ── Tier 2: Basic Home Schema (70k Cardio Dataset, 11 raw + 2 engineered) ─────
BASIC_RAW_COLUMNS: List[str] = [
    "age",          # Years (converted from days in cardio_train.csv)
    "sex",          # Canonical: 0 = Female, 1 = Male (mapped from raw gender 1/2)
    "height",       # cm
    "weight",       # kg
    "ap_hi",        # Systolic BP (mm Hg)
    "ap_lo",        # Diastolic BP (mm Hg)
    "cholesterol",  # Ordinal: 1 = Normal, 2 = Above Normal, 3 = Well Above Normal
    "gluc",         # Ordinal: 1 = Normal, 2 = Above Normal, 3 = Well Above Normal
    "smoke",        # 0 = No, 1 = Yes
    "alco",         # 0 = No, 1 = Yes
    "active",       # 0 = No, 1 = Yes
]
BASIC_NUMERIC_FEATURES: List[str] = [
    "age",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "bmi",
    "pulse_pressure",
    "cholesterol",
    "gluc",
]
BASIC_BINARY_FEATURES: List[str] = ["sex", "smoke", "alco", "active"]
BASIC_CATEGORICAL_FEATURES: List[str] = []
BASIC_FEATURE_COLUMNS: List[str] = BASIC_RAW_COLUMNS

TIER_SCHEMAS: Dict[str, Dict[str, List[str]]] = {
    "full": {
        "raw_inputs": FEATURE_COLUMNS,
        "numeric": NUMERIC_FEATURES,
        "binary": BINARY_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
        "all": FEATURE_COLUMNS,
    },
    "basic": {
        "raw_inputs": BASIC_RAW_COLUMNS,
        "numeric": BASIC_NUMERIC_FEATURES,
        "binary": BASIC_BINARY_FEATURES,
        "categorical": BASIC_CATEGORICAL_FEATURES,
        "all": BASIC_RAW_COLUMNS,
    },
}

TARGET_COLUMN: str = "target"

STRING_TO_CODE_MAPS: Dict[str, Dict[str, int]] = {
    "sex": {"male": 1, "m": 1, "1": 1, "female": 0, "f": 0, "0": 0},
    "cp": {
        "typical angina": 0, "0": 0,
        "atypical angina": 1, "1": 1,
        "non-anginal": 2, "non-anginal pain": 2, "2": 2,
        "asymptomatic": 3, "3": 3,
    },
    "fbs": {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0},
    "restecg": {
        "normal": 0, "0": 0,
        "st-t abnormality": 1, "stt abnormality": 1, "1": 1,
        "lv hypertrophy": 2, "2": 2,
    },
    "exang": {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0},
    "slope": {"upsloping": 0, "0": 0, "flat": 1, "1": 1, "downsloping": 2, "2": 2},
    "thal": {
        "normal": 1, "1": 1,
        "fixed defect": 2, "2": 2,
        "reversable defect": 3, "reversible defect": 3, "3": 3,
        "0": 0,
    },
}

UI_LABEL_MAPS: Dict[str, Dict[int, str]] = {
    "sex": {1: "Male", 0: "Female"},
    "cp": {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-Anginal Pain", 3: "Asymptomatic"},
    "fbs": {0: "No (<= 120 mg/dL)", 1: "Yes (> 120 mg/dL)"},
    "restecg": {0: "Normal", 1: "ST-T Wave Abnormality", 2: "Left Ventricular Hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "thal": {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"},
    "cholesterol": {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"},
    "gluc": {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"},
}


class CardioFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless transformer computing BMI and Pulse Pressure inside the Basic
    scikit-learn Pipeline so train and serve transformations are identical.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CardioFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        height_m = np.clip(pd.to_numeric(df["height"], errors="coerce") / 100.0, 0.5, 2.5)
        weight_kg = pd.to_numeric(df["weight"], errors="coerce")
        df["bmi"] = weight_kg / (height_m ** 2)
        df["pulse_pressure"] = (
            pd.to_numeric(df["ap_hi"], errors="coerce")
            - pd.to_numeric(df["ap_lo"], errors="coerce")
        )
        return df


def resolve_dataset_path(data_dir: Path | str = "data/raw") -> Path:
    """Locate the raw UCI Heart Disease CSV file."""
    data_path = Path(data_dir)
    for name in ["heart_disease_uci.csv", "heart.csv"]:
        candidate = data_path / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"UCI Heart Disease CSV not found in '{data_path.resolve()}'. "
        "Place heart_disease_uci.csv or heart.csv into data/raw/."
    )


def resolve_cardio_dataset_path(data_dir: Path | str = "data/raw") -> Path:
    """Locate the raw 70k Cardiovascular Disease CSV file."""
    data_path = Path(data_dir)
    for name in ["cardio_train.csv", "cardio.csv"]:
        candidate = data_path / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Cardiovascular dataset not found in '{data_path.resolve()}'. "
        "Place cardio_train.csv (sulianova/cardiovascular-disease-dataset) into data/raw/."
    )


def _map_column_to_code(series: pd.Series, mapping: Dict[str, int]) -> pd.Series:
    def _convert(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (bool, np.bool_)):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float, np.integer, np.floating)):
            key = str(int(val)) if float(val).is_integer() else str(val)
            return float(mapping.get(key, val))
        cleaned = str(val).strip().lower()
        if cleaned in mapping:
            return float(mapping[cleaned])
        try:
            num = float(cleaned)
            key = str(int(num)) if num.is_integer() else cleaned
            return float(mapping.get(key, num))
        except ValueError:
            return np.nan

    return series.map(_convert)


def load_and_clean_data(csv_path: Path | str | None = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load and normalize the UCI Heart Disease dataset (13 clinical features).
    Physiologically impossible zeros in trestbps/chol become NaN (imputed inside CV folds).
    """
    path = Path(csv_path) if csv_path else resolve_dataset_path()
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "thalch" in df.columns and "thalach" not in df.columns:
        df = df.rename(columns={"thalch": "thalach"})
    df = df.drop(columns=[c for c in ["id", "dataset"] if c in df.columns])

    if "num" in df.columns:
        y = (pd.to_numeric(df["num"], errors="coerce") > 0).astype(int)
        df = df.drop(columns=["num"])
    elif "target" in df.columns:
        y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int)
        df = df.drop(columns=["target"])
    else:
        raise ValueError("UCI dataset must contain either a 'num' or 'target' column.")

    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"UCI dataset is missing required columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    for col, mapping in STRING_TO_CODE_MAPS.items():
        X[col] = _map_column_to_code(X[col], mapping)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in ["trestbps", "chol"]:
        X.loc[X[col] <= 0, col] = np.nan

    valid_mask = y.notna()
    return X.loc[valid_mask].reset_index(drop=True), y.loc[valid_mask].astype(int).reset_index(drop=True)


def load_and_clean_cardio_data(
    csv_path: Path | str | None = None,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """
    Load and clean the 70,000-row Cardiovascular Disease dataset (cardio_train.csv).

    Explicit cleaning rules (stateless, zero data leakage):
      1. Auto-detect ';' vs ',' delimiter.
      2. Convert age from days to years (if median age > 120).
      3. Normalize raw gender (1 = Female, 2 = Male) -> canonical sex (0 = Female, 1 = Male).
      4. Drop exact duplicate records (ignoring 'id') to prevent train/test leakage.
      5. Drop physiologically impossible sensor corruptions:
         - Systolic BP (ap_hi) outside [70, 250] mm Hg
         - Diastolic BP (ap_lo) outside [40, 180] mm Hg
         - Inverted BP readings (ap_hi <= ap_lo)
         - Height outside [120, 220] cm, weight outside [35, 200] kg, or BMI outside [12, 65]
    """
    path = Path(csv_path) if csv_path else resolve_cardio_dataset_path()
    with open(path, "r", encoding="utf-8") as f:
        header_line = f.readline()
    sep = ";" if ";" in header_line else ","

    df = pd.read_csv(path, sep=sep)
    df.columns = [c.strip().lower() for c in df.columns]
    raw_rows = int(len(df))

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Drop exact duplicates BEFORE splitting so identical rows never straddle train & test
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped_duplicates = int(before_dedup - len(df))

    if "gender" in df.columns and "sex" not in df.columns:
        # In sulianova/cardiovascular-disease-dataset: 1 = Female (mean ~161cm), 2 = Male (mean ~170cm)
        df["sex"] = df["gender"].map({1: 0, 2: 1, 0: 0})
        df = df.drop(columns=["gender"])

    if "cardio" not in df.columns:
        raise ValueError("Cardiovascular dataset must contain the 'cardio' target column.")

    missing_cols = [c for c in BASIC_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Cardiovascular dataset missing required columns: {missing_cols}")

    for col in BASIC_RAW_COLUMNS + ["cardio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert age from days -> years if encoded in days
    if df["age"].median() > 120:
        df["age"] = (df["age"] / 365.25).round(2)

    df = df.dropna(subset=BASIC_RAW_COLUMNS + ["cardio"]).reset_index(drop=True)

    # Filter corrupt blood pressure readings
    valid_bp = (
        df["ap_hi"].between(70, 250)
        & df["ap_lo"].between(40, 180)
        & (df["ap_hi"] > df["ap_lo"])
    )
    dropped_invalid_bp = int((~valid_bp).sum())
    df = df.loc[valid_bp].reset_index(drop=True)

    # Filter corrupt anthropometric outliers
    bmi = df["weight"] / ((df["height"] / 100.0) ** 2)
    valid_anthro = (
        df["height"].between(120, 220)
        & df["weight"].between(35, 200)
        & bmi.between(12, 65)
    )
    dropped_invalid_anthro = int((~valid_anthro).sum())
    df = df.loc[valid_anthro].reset_index(drop=True)

    X = df[BASIC_RAW_COLUMNS].copy()
    y = (df["cardio"] > 0).astype(int).reset_index(drop=True)

    cleaning_report = {
        "raw_rows": raw_rows,
        "dropped_duplicates": dropped_duplicates,
        "dropped_invalid_bp": dropped_invalid_bp,
        "dropped_invalid_anthropometrics": dropped_invalid_anthro,
        "clean_rows": int(len(X)),
        "retention_rate": round(len(X) / max(raw_rows, 1), 4),
    }
    return X, y, cleaning_report


def build_preprocessor(mode: str = "full") -> ColumnTransformer:
    """Construct a leak-free ColumnTransformer for 'full' or 'basic' tier."""
    if mode not in TIER_SCHEMAS:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {list(TIER_SCHEMAS.keys())}.")

    schema = TIER_SCHEMAS[mode]
    transformers: List[Tuple[str, Any, List[str]]] = [
        (
            "num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            schema["numeric"],
        ),
        (
            "bin",
            Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]),
            schema["binary"],
        ),
    ]

    if schema["categorical"]:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                schema["categorical"],
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_feature_steps(mode: str) -> List[Tuple[str, Any]]:
    """Return ordered preprocessing pipeline steps for the specified tier."""
    if mode == "basic":
        return [
            ("engineer", CardioFeatureEngineer()),
            ("preprocessor", build_preprocessor(mode="basic")),
        ]
    return [("preprocessor", build_preprocessor(mode="full"))]


def compute_training_stats(X_train: pd.DataFrame, mode: str = "full") -> Dict[str, Any]:
    """Compute reference quantiles strictly on X_train for OOD guardrails and explainers."""
    schema = TIER_SCHEMAS[mode]
    df_ref = CardioFeatureEngineer().transform(X_train) if mode == "basic" else X_train.copy()

    stats: Dict[str, Any] = {"numeric": {}, "categorical_modes": {}, "missing_rates": {}}

    for col in schema["raw_inputs"]:
        stats["missing_rates"][col] = round(float(X_train[col].isna().mean()), 4)

    for col in schema["numeric"]:
        valid = df_ref[col].dropna()
        stats["numeric"][col] = {
            "min": round(float(valid.min()), 2),
            "p01": round(float(valid.quantile(0.01)), 2),
            "p05": round(float(valid.quantile(0.05)), 2),
            "median": round(float(valid.median()), 2),
            "mean": round(float(valid.mean()), 2),
            "std": round(float(valid.std()), 2),
            "p95": round(float(valid.quantile(0.95)), 2),
            "p99": round(float(valid.quantile(0.99)), 2),
            "max": round(float(valid.max()), 2),
        }

    for col in schema["binary"] + schema["categorical"]:
        valid = df_ref[col].dropna()
        stats["categorical_modes"][col] = int(valid.mode().iloc[0]) if not valid.empty else 0

    return stats