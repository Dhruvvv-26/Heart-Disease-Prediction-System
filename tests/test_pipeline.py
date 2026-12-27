"""
Automated pytest suite for the v3 dual-cohort Heart Disease Prediction System.
Covers UCI & 70k Cardio cleaning rules, leak-free pipelines, TreeSHAP explainers,
OOD guardrails, shared inference service, SQLAlchemy logging, and FastAPI endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from src.api import app as fastapi_app
from src.database import fetch_recent_predictions, init_db, log_prediction, reset_db_state
from src.explainer import check_ood_warnings
from src.inference import get_runtime_bundle, reset_runtime_bundle, run_prediction
from src.preprocessing import (
    BASIC_RAW_COLUMNS,
    FEATURE_COLUMNS,
    build_feature_steps,
    load_and_clean_cardio_data,
    load_and_clean_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def test_uci_cleaning_zeros_and_schema(tmp_path: Path):
    """UCI loader converts impossible chol/trestbps zeros to NaN and binarizes num > 0."""
    sample_csv = tmp_path / "mini_uci.csv"
    sample_csv.write_text(
        "id,age,sex,dataset,cp,trestbps,chol,fbs,restecg,thalch,exang,oldpeak,slope,ca,thal,num\n"
        "1,63,Male,Cleveland,typical angina,0,0,TRUE,lv hypertrophy,150,FALSE,2.3,downsloping,0,fixed defect,2\n"
        "2,45,Female,Hungary,atypical angina,120,210,FALSE,normal,170,FALSE,0.0,upsloping,0,reversable defect,0\n",
        encoding="utf-8",
    )

    X, y = load_and_clean_data(sample_csv)
    assert list(X.columns) == FEATURE_COLUMNS
    assert list(y) == [1, 0]
    assert np.isnan(X.loc[0, "trestbps"]) and np.isnan(X.loc[0, "chol"])
    assert X.loc[1, "thal"] == 3.0


def test_cardio_cleaning_dedup_units_and_outliers(tmp_path: Path):
    """Cardio loader strips duplicates, converts days->years, maps gender->sex, and drops corrupt BP/anthro."""
    sample_csv = tmp_path / "mini_cardio.csv"
    sample_csv.write_text(
        "id;age;gender;height;weight;ap_hi;ap_lo;cholesterol;gluc;smoke;alco;active;cardio\n"
        "0;18262;2;170;75.0;120;80;1;1;0;0;1;0\n"       # Valid Male (~50 yrs)
        "1;18262;2;170;75.0;120;80;1;1;0;0;1;0\n"       # Exact duplicate (different id) -> drop
        "2;20000;1;160;65.0;90;140;2;1;0;0;1;1\n"       # Inverted BP (ap_hi < ap_lo) -> drop
        "3;20000;1;55;65.0;120;80;1;1;0;0;1;0\n"        # Impossible height (55 cm) -> drop
        "4;21915;1;162;64.0;135;85;2;1;0;0;1;1\n",      # Valid Female (~60 yrs)
        encoding="utf-8",
    )

    X, y, report = load_and_clean_cardio_data(sample_csv)
    assert list(X.columns) == BASIC_RAW_COLUMNS
    assert len(X) == 2
    assert list(y) == [0, 1]
    assert report["dropped_duplicates"] == 1
    assert report["dropped_invalid_bp"] == 1
    assert report["dropped_invalid_anthropometrics"] == 1
    assert X.loc[0, "sex"] == 1 and X.loc[1, "sex"] == 0
    assert 49.0 <= X.loc[0, "age"] <= 51.0


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "raw" / "cardio_train.csv").exists()
    or not (PROJECT_ROOT / "data" / "raw" / "heart_disease_uci.csv").exists(),
    reason="Raw CSVs not tracked in CI",
)


def test_preprocessors_zero_nans():
    """Both Basic (with BMI/PP feature engineering) and Full preprocessors output finite matrices."""
    X_uci, _ = load_and_clean_data()
    full_pre = Pipeline(build_feature_steps("full"))
    out_full = full_pre.fit_transform(X_uci.iloc[:100])
    assert out_full.shape[0] == 100 and not np.isnan(out_full).any()

    X_cardio, _, _ = load_and_clean_cardio_data()
    basic_pre = Pipeline(build_feature_steps("basic"))
    out_basic = basic_pre.fit_transform(X_cardio.iloc[:200])
    assert out_basic.shape[0] == 200 and not np.isnan(out_basic).any()


def test_trained_dual_cohort_inference_treeshap_and_audits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify both trained models, TreeSHAP explanations, OOD checks, CIs, and subgroup audits."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'inf_test.db'}")
    reset_db_state()
    reset_runtime_bundle()

    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    for mode in ("basic", "full"):
        assert "bootstrap_ci95" in meta["tiers"][mode]
        assert len(meta["tiers"][mode]["subgroup_audit_at_0.50"]) >= 4

    basic_sample = {
        "age": 62.0, "sex": 1, "height": 172.0, "weight": 98.0,
        "ap_hi": 165.0, "ap_lo": 100.0, "cholesterol": 3, "gluc": 2,
        "smoke": 1, "alco": 0, "active": 0,
    }
    res_basic = run_prediction("basic", basic_sample, log_to_db=True)
    assert 0.0 <= res_basic["risk_probability"] <= 1.0
    assert "TreeSHAP" in res_basic["explanation"]["method"]
    assert len(res_basic["what_if_scenarios"]) >= 2

    full_sample = {
        "age": 66.0, "sex": 1, "cp": 3, "trestbps": 162.0, "chol": 294.0,
        "fbs": 1, "restecg": 2, "thalach": 112.0, "exang": 1, "oldpeak": 2.6,
        "slope": 1, "ca": 2.0, "thal": 3,
    }
    res_full = run_prediction("full", full_sample, log_to_db=True)
    assert 0.0 <= res_full["risk_probability"] <= 1.0
    assert "TreeSHAP" in res_full["explanation"]["method"]

    # OOD guardrail flags extreme weight/BP in Basic mode
    extreme = {**basic_sample, "ap_hi": 240.0, "weight": 195.0}
    warnings = check_ood_warnings(
        extreme, mode="basic", training_stats=meta["tiers"]["basic"]["training_stats"]
    )
    assert len(warnings) >= 2

    reset_db_state()
    reset_runtime_bundle()


def test_database_logging_both_modes_isolated(tmp_path: Path):
    """SQLAlchemy ORM stores normalized columns + JSON payload for both cohorts."""
    db_url = f"sqlite:///{tmp_path / 'test_logs.db'}"
    assert "SQLite" in init_db(db_url_override=db_url)

    id1 = log_prediction(
        features={"age": 48, "sex": 0, "ap_hi": 122, "ap_lo": 78},
        model_name="XGBoost", risk_probability=0.24, risk_tier="Low Risk", mode="basic",
    )
    id2 = log_prediction(
        features={"age": 64, "sex": 1, "trestbps": 155, "chol": 270},
        model_name="XGBoost", risk_probability=0.88, risk_tier="High Risk", mode="full",
    )
    assert id1 == 1 and id2 == 2

    rows = fetch_recent_predictions(limit=5)
    assert len(rows) == 2
    assert rows[0]["mode"] == "full" and rows[0]["systolic_bp"] == 155
    assert rows[1]["mode"] == "basic" and rows[1]["systolic_bp"] == 122
    reset_db_state()


def test_fastapi_endpoints_and_bp_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """REST endpoints return valid payloads and reject inverted blood pressure with HTTP 422."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api_test.db'}")
    reset_db_state()
    reset_runtime_bundle()

    with TestClient(fastapi_app) as client:
        assert client.get("/health").status_code == 200
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert metrics_res.json()["basic"]["rows"] > 60000

        basic_ok = client.post(
            "/predict/basic",
            json={
                "age": 55, "sex": 1, "height": 174, "weight": 84,
                "ap_hi": 145, "ap_lo": 92, "cholesterol": 2, "gluc": 1,
                "smoke": 0, "alco": 0, "active": 1,
            },
        )
        assert basic_ok.status_code == 200
        assert "TreeSHAP" in basic_ok.json()["explanation_method"]

        full_ok = client.post(
            "/predict/full",
            json={
                "age": 66, "sex": 1, "cp": 3, "trestbps": 162, "chol": 294, "fbs": 1,
                "restecg": 2, "thalach": 112, "exang": 1, "oldpeak": 2.6, "slope": 1, "ca": 2, "thal": 3,
            },
        )
        assert full_ok.status_code == 200
        assert full_ok.json()["mode"] == "full"

        # Inverted BP (ap_hi <= ap_lo) must be rejected with HTTP 422
        bad_bp = client.post(
            "/predict/basic",
            json={
                "age": 55, "sex": 1, "height": 174, "weight": 84,
                "ap_hi": 80, "ap_lo": 120, "cholesterol": 1, "gluc": 1,
                "smoke": 0, "alco": 0, "active": 1,
            },
        )
        assert bad_bp.status_code == 422

    reset_db_state()
    reset_runtime_bundle()