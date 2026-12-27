"""
Shared inference orchestration layer consumed by both FastAPI (src/api.py) and
Streamlit (app.py) to eliminate duplicated business logic and guarantee identical
risk scoring, OOD checks, TreeSHAP attributions, and database logging everywhere.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import joblib
import pandas as pd
import sklearn
import xgboost

from src.database import init_db, log_prediction
from src.explainer import check_ood_warnings, explain_prediction, simulate_what_if
from src.preprocessing import TIER_SCHEMAS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

LOW_RISK_UPPER = 0.30
MODERATE_RISK_UPPER = 0.65

TierMode = Literal["basic", "full"]

_BUNDLE: Dict[str, Any] = {}


def reset_runtime_bundle() -> None:
    """Clear cached models/metadata (primarily for tests)."""
    _BUNDLE.clear()


def get_runtime_bundle(force_reload: bool = False) -> Dict[str, Any]:
    """Load both trained tier models, metadata, runtime version check, and DB handle."""
    if _BUNDLE and not force_reload:
        return _BUNDLE

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata not found at '{METADATA_PATH}'. Run `python -m src.train` first."
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Warn cleanly if serving runtime drifts from training runtime
    saved_versions = metadata.get("runtime_versions", {})
    if saved_versions:
        if saved_versions.get("scikit_learn") and saved_versions["scikit_learn"] != sklearn.__version__:
            warnings.warn(
                f"scikit-learn version mismatch: trained={saved_versions['scikit_learn']}, "
                f"runtime={sklearn.__version__}",
                RuntimeWarning,
            )
        if saved_versions.get("xgboost") and saved_versions["xgboost"] != xgboost.__version__:
            warnings.warn(
                f"xgboost version mismatch: trained={saved_versions['xgboost']}, "
                f"runtime={xgboost.__version__}",
                RuntimeWarning,
            )

    models: Dict[str, Any] = {}
    for mode in ("basic", "full"):
        model_path = MODELS_DIR / f"{mode}_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact missing at '{model_path}'. Run `python -m src.train` first."
            )
        models[mode] = joblib.load(model_path)

    db_backend = init_db()
    _BUNDLE.update({"models": models, "metadata": metadata, "db_backend": db_backend})
    return _BUNDLE


def classify_risk_tier(probability: float) -> Tuple[Literal["Low Risk", "Moderate Risk", "High Risk"], str, str]:
    """Map risk probability into (tier_name, css_class, plain_description)."""
    if probability < LOW_RISK_UPPER:
        return (
            "Low Risk",
            "tier-low",
            f"Estimated score is below the {LOW_RISK_UPPER:.2f} screening cutoff.",
        )
    if probability <= MODERATE_RISK_UPPER:
        return (
            "Moderate Risk",
            "tier-moderate",
            f"Estimated score sits in the middle range ({LOW_RISK_UPPER:.2f}–{MODERATE_RISK_UPPER:.2f}). "
            "Consider mentioning these numbers at your next routine check-up.",
        )
    return (
        "High Risk",
        "tier-high",
        f"Estimated score is above {MODERATE_RISK_UPPER:.2f}. "
        "Booking a proper heart check-up with a doctor soon is strongly recommended.",
    )


def run_prediction(
    mode: TierMode,
    payload: Dict[str, Any],
    log_to_db: bool = True,
) -> Dict[str, Any]:
    """Execute end-to-end prediction, OOD check, TreeSHAP explanation, What-If, and DB logging."""
    bundle = get_runtime_bundle()
    model = bundle["models"][mode]
    tier_meta = bundle["metadata"]["tiers"][mode]
    raw_cols = TIER_SCHEMAS[mode]["raw_inputs"]

    input_df = pd.DataFrame([payload])[raw_cols]
    prob = float(model.predict_proba(input_df)[0, 1])
    risk_tier, tier_css, tier_desc = classify_risk_tier(prob)

    model_name = tier_meta["best_model_name"]
    training_stats = tier_meta.get("training_stats", {})

    ood_warnings = check_ood_warnings(payload, mode=mode, training_stats=training_stats)
    explanation = explain_prediction(
        model=model,
        input_record=payload,
        mode=mode,
        training_stats=training_stats,
    )
    what_if = simulate_what_if(model=model, input_record=payload, mode=mode, base_prob=prob)

    log_id: Optional[int] = None
    log_error: Optional[str] = None
    if log_to_db:
        try:
            log_id = log_prediction(
                features=payload,
                model_name=model_name,
                risk_probability=prob,
                risk_tier=risk_tier,
                mode=mode,
            )
        except Exception as exc:
            log_error = str(exc)

    return {
        "mode": mode,
        "model_name": model_name,
        "calibrated": bool(tier_meta.get("calibrated", False)),
        "risk_probability": round(prob, 4),
        "risk_tier": risk_tier,
        "tier_css": tier_css,
        "tier_desc": tier_desc,
        "ood_warnings": ood_warnings,
        "explanation": explanation,
        "what_if_scenarios": what_if,
        "log_id": log_id,
        "log_error": log_error,
        "db_backend": bundle["db_backend"],
    }