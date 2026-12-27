"""
Decoupled FastAPI REST service backed by the shared src.inference engine.

Run locally:
    python -m uvicorn src.api:app --reload --port 8000
Swagger Docs:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.inference import get_runtime_bundle, run_prediction

from src.database import fetch_logged_payloads
from src.monitoring import compute_input_drift, verify_artifact_checksums


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_runtime_bundle()
    yield


app = FastAPI(
    title="Heart Disease Prediction API",
    version="3.0.0",
    description=(
        "Dual-cohort cardiovascular risk screening API: Basic Home tier (68,568-row "
        "Cardiovascular cohort) and Full Clinical tier (920-row UCI cohort), with "
        "exact TreeSHAP attributions, OOD guardrails, and What-If sensitivity."
    ),
    lifespan=lifespan,
)


class BasicPatientRequest(BaseModel):
    age: float = Field(..., ge=18, le=100, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="0 = Female, 1 = Male")
    height: float = Field(..., ge=120, le=220, description="Height in cm")
    weight: float = Field(..., ge=35, le=200, description="Weight in kg")
    ap_hi: float = Field(..., ge=70, le=250, description="Systolic BP (top number, mm Hg)")
    ap_lo: float = Field(..., ge=40, le=180, description="Diastolic BP (bottom number, mm Hg)")
    cholesterol: Literal[1, 2, 3] = Field(..., description="1=Normal, 2=Above Normal, 3=Well Above Normal")
    gluc: Literal[1, 2, 3] = Field(..., description="1=Normal, 2=Above Normal, 3=Well Above Normal")
    smoke: Literal[0, 1] = Field(..., description="Current smoker (1=Yes, 0=No)")
    alco: Literal[0, 1] = Field(..., description="Regular alcohol intake (1=Yes, 0=No)")
    active: Literal[0, 1] = Field(..., description="Physically active (1=Yes, 0=No)")

    @model_validator(mode="after")
    def validate_blood_pressure_order(self) -> "BasicPatientRequest":
        if self.ap_hi <= self.ap_lo:
            raise ValueError("Systolic BP (ap_hi) must be strictly greater than Diastolic BP (ap_lo).")
        return self


class FullPatientRequest(BaseModel):
    age: float = Field(..., ge=18, le=100, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="0 = Female, 1 = Male")
    cp: Literal[0, 1, 2, 3] = Field(..., description="0=Typical, 1=Atypical, 2=Non-anginal, 3=Asymptomatic")
    trestbps: float = Field(..., ge=70, le=250, description="Resting systolic BP (mm Hg)")
    chol: float = Field(..., ge=80, le=650, description="Total serum cholesterol (mg/dL)")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dL (1=Yes, 0=No)")
    restecg: Literal[0, 1, 2] = Field(..., description="0=Normal, 1=ST-T Abnormality, 2=LVH")
    thalach: float = Field(..., ge=50, le=230, description="Max heart rate achieved (bpm)")
    exang: Literal[0, 1] = Field(..., description="Exercise-induced angina (1=Yes, 0=No)")
    oldpeak: float = Field(..., ge=-3.0, le=8.0, description="ST depression induced by exercise")
    slope: Literal[0, 1, 2] = Field(..., description="0=Upsloping, 1=Flat, 2=Downsloping")
    ca: Literal[0, 1, 2, 3] = Field(..., description="Major vessels colored by fluoroscopy (0-3)")
    thal: Literal[1, 2, 3] = Field(..., description="1=Normal, 2=Fixed Defect, 3=Reversible Defect")


class FeatureDriver(BaseModel):
    feature: str
    label: str
    contribution: float
    direction: Literal["increases_risk", "decreases_risk"]


class WhatIfScenario(BaseModel):
    scenario: str
    new_probability: float
    delta: float


class PredictionResponse(BaseModel):
    mode: Literal["basic", "full"]
    model_name: str
    calibrated: bool
    risk_probability: float
    risk_tier: Literal["Low Risk", "Moderate Risk", "High Risk"]
    ood_warnings: List[str]
    explanation_method: str
    explanation_unit: str
    top_drivers: List[FeatureDriver]
    what_if_scenarios: List[WhatIfScenario]
    log_id: Optional[int] = None
    disclaimer: str


def _to_response(result: Dict[str, Any]) -> PredictionResponse:
    exp = result["explanation"]
    return PredictionResponse(
        mode=result["mode"],
        model_name=result["model_name"],
        calibrated=result["calibrated"],
        risk_probability=result["risk_probability"],
        risk_tier=result["risk_tier"],
        ood_warnings=result["ood_warnings"],
        explanation_method=exp["method"],
        explanation_unit=exp["unit"],
        top_drivers=[FeatureDriver(**d) for d in exp["drivers"][:6]],
        what_if_scenarios=[WhatIfScenario(**s) for s in result["what_if_scenarios"]],
        log_id=result["log_id"],
        disclaimer=(
            "Educational demonstration only. Not a medical device or substitute for "
            "professional clinical diagnosis."
        ),
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    bundle = get_runtime_bundle()
    return {
        "status": "ok",
        "loaded_tiers": list(bundle["models"].keys()),
        "db_backend": bundle["db_backend"],
        "artifact_integrity": verify_artifact_checksums()["status"],
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    bundle = get_runtime_bundle()
    meta = bundle.get("metadata")
    if not meta:
        raise HTTPException(status_code=503, detail="Model metadata not loaded.")
    tiers = meta["tiers"]
    return {
        "schema_version": meta.get("schema_version"),
        "trained_at_utc": meta.get("trained_at_utc"),
        "runtime_versions": meta.get("runtime_versions"),
        "basic": {
            "dataset": tiers["basic"]["dataset_label"],
            "rows": tiers["basic"]["dataset_rows"],
            "model": tiers["basic"]["best_model_name"],
            "calibrated": tiers["basic"]["calibrated"],
            "test_at_0.50": tiers["basic"]["final_test_at_0.50"],
            "test_at_0.30": tiers["basic"]["final_test_at_0.30"],
            "bootstrap_ci95": tiers["basic"]["bootstrap_ci95"],
            "subgroup_audit_at_0.50": tiers["basic"]["subgroup_audit_at_0.50"],
        },
        "full": {
            "dataset": tiers["full"]["dataset_label"],
            "rows": tiers["full"]["dataset_rows"],
            "model": tiers["full"]["best_model_name"],
            "calibrated": tiers["full"]["calibrated"],
            "test_at_0.50": tiers["full"]["final_test_at_0.50"],
            "test_at_0.30": tiers["full"]["final_test_at_0.30"],
            "bootstrap_ci95": tiers["full"]["bootstrap_ci95"],
            "subgroup_audit_at_0.50": tiers["full"]["subgroup_audit_at_0.50"],
        },
    }


@app.post("/predict/basic", response_model=PredictionResponse)
def predict_basic(request: BasicPatientRequest) -> PredictionResponse:
    return _to_response(run_prediction("basic", request.model_dump()))


@app.post("/predict/full", response_model=PredictionResponse)
def predict_full(request: FullPatientRequest) -> PredictionResponse:
    return _to_response(run_prediction("full", request.model_dump()))

@app.get("/monitoring/drift")
def monitoring_drift(mode: Literal["basic", "full"] = "basic", limit: int = 200) -> Dict[str, Any]:
    bundle = get_runtime_bundle()
    tier_meta = bundle["metadata"]["tiers"][mode]
    payloads = fetch_logged_payloads(mode=mode, limit=min(max(limit, 1), 1000))
    return compute_input_drift(
        mode=mode,
        training_stats=tier_meta.get("training_stats", {}),
        payloads=payloads,
    )