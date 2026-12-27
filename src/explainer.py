"""
Per-patient model explainability (Native XGBoost TreeSHAP, Linear Log-Odds,
or Baseline Perturbation), Out-of-Distribution (OOD) guardrails, and
observational What-If counterfactual sensitivity for both cohort tiers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import CardioFeatureEngineer, TIER_SCHEMAS

PLAIN_FEATURE_NAMES: Dict[str, str] = {
    # Shared
    "age": "Age",
    "sex": "Sex",
    # Basic Home (70k Cardio + engineered)
    "height": "Height",
    "weight": "Weight",
    "bmi": "Body Mass Index (BMI)",
    "ap_hi": "Systolic BP (top number)",
    "ap_lo": "Diastolic BP (bottom number)",
    "pulse_pressure": "Pulse pressure (BP spread)",
    "cholesterol": "Cholesterol level",
    "gluc": "Blood sugar level",
    "smoke": "Smoking",
    "alco": "Alcohol intake",
    "active": "Physical activity",
    # Full Clinical (UCI 13)
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Total cholesterol",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG",
    "thalach": "Max exercise heart rate",
    "exang": "Exercise-induced chest pain",
    "oldpeak": "Stress-test heart strain",
    "slope": "Peak exercise ST slope",
    "ca": "Narrowed heart vessels",
    "thal": "Heart blood flow scan",
}


def _extract_pipelines(model: Any) -> List[Pipeline]:
    if isinstance(model, Pipeline):
        return [model]
    if hasattr(model, "calibrated_classifiers_"):
        pipes: List[Pipeline] = []
        for cc in model.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if isinstance(est, Pipeline):
                pipes.append(est)
        return pipes
    return []


def _parent_feature(transformed_name: str, mode: str) -> str:
    schema = TIER_SCHEMAS[mode]
    if "__" in transformed_name:
        prefix, rest = transformed_name.split("__", 1)
    else:
        prefix, rest = "", transformed_name

    if prefix in ("num", "bin"):
        return rest
    for cat_col in schema["categorical"]:
        if rest == cat_col or rest.startswith(f"{cat_col}_"):
            return cat_col
    return rest


def _model_feature_keys(mode: str) -> List[str]:
    schema = TIER_SCHEMAS[mode]
    return schema["numeric"] + schema["binary"] + schema["categorical"]


def explain_prediction(
    model: Any,
    input_record: Dict[str, Any],
    mode: str,
    training_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute per-patient feature attributions aggregated back to interpretable features:
      - XGBoost: Exact native TreeSHAP (pred_contribs=True) in log-odds space.
      - Logistic Regression: Exact linear log-odds contributions (coef * x).
      - Random Forest / Other: Exact single-feature perturbation delta (probability space).
    """
    raw_cols = TIER_SCHEMAS[mode]["raw_inputs"]
    input_df = pd.DataFrame([input_record])[raw_cols]
    pipes = _extract_pipelines(model)
    feature_keys = _model_feature_keys(mode)

    if pipes:
        first_clf = pipes[0].named_steps["classifier"]

        if isinstance(first_clf, XGBClassifier):
            agg: Dict[str, float] = {c: 0.0 for c in feature_keys}
            for pipe in pipes:
                X_trans = pipe[:-1].transform(input_df)
                out_names = pipe.named_steps["preprocessor"].get_feature_names_out()
                dmat = xgb.DMatrix(X_trans)
                contribs = pipe.named_steps["classifier"].get_booster().predict(
                    dmat, pred_contribs=True
                )[0][:-1]
                for fname, val in zip(out_names, contribs):
                    parent = _parent_feature(str(fname), mode)
                    if parent in agg:
                        agg[parent] += float(val) / len(pipes)

            return _format_attributions(
                agg,
                method="Exact TreeSHAP (XGBoost pred_contribs)",
                unit="log-odds",
            )

        if isinstance(first_clf, LogisticRegression):
            agg = {c: 0.0 for c in feature_keys}
            for pipe in pipes:
                X_trans = pipe[:-1].transform(input_df)
                out_names = pipe.named_steps["preprocessor"].get_feature_names_out()
                contribs = pipe.named_steps["classifier"].coef_[0] * X_trans[0]
                for fname, val in zip(out_names, contribs):
                    parent = _parent_feature(str(fname), mode)
                    if parent in agg:
                        agg[parent] += float(val) / len(pipes)

            return _format_attributions(
                agg,
                method="Exact Linear Log-Odds Contribution",
                unit="log-odds",
            )

    # Model-agnostic reference perturbation on raw inputs (probability space)
    base_prob = float(model.predict_proba(input_df)[0, 1])
    agg = {}
    num_stats = training_stats.get("numeric", {})
    cat_modes = training_stats.get("categorical_modes", {})

    for col in raw_cols:
        ref_row = dict(input_record)
        if col in num_stats:
            ref_row[col] = num_stats[col]["median"]
        elif col in cat_modes:
            ref_row[col] = cat_modes[col]
        ref_df = pd.DataFrame([ref_row])[raw_cols]
        ref_prob = float(model.predict_proba(ref_df)[0, 1])
        agg[col] = base_prob - ref_prob

    return _format_attributions(
        agg,
        method="Baseline Reference Perturbation",
        unit="probability delta",
    )


def _format_attributions(agg: Dict[str, float], method: str, unit: str) -> Dict[str, Any]:
    items = [
        {
            "feature": col,
            "label": PLAIN_FEATURE_NAMES.get(col, col),
            "contribution": round(float(val), 4),
            "direction": "increases_risk" if val > 0 else "decreases_risk",
        }
        for col, val in agg.items()
    ]
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return {"method": method, "unit": unit, "drivers": items}


def check_ood_warnings(
    input_record: Dict[str, Any],
    mode: str,
    training_stats: Dict[str, Any],
) -> List[str]:
    """Flag numeric inputs (including engineered BMI & Pulse Pressure) outside training p01–p99."""
    warnings: List[str] = []
    num_stats = training_stats.get("numeric", {})

    raw_cols = TIER_SCHEMAS[mode]["raw_inputs"]
    eval_df = pd.DataFrame([input_record])[raw_cols]
    if mode == "basic":
        eval_df = CardioFeatureEngineer().transform(eval_df)
    row = eval_df.iloc[0]

    # Skip discrete 1/2/3 ordinal levels from percentile OOD flags
    skip_ood = {"cholesterol", "gluc"}

    for col in TIER_SCHEMAS[mode]["numeric"]:
        if col in skip_ood or col not in num_stats or col not in row:
            continue
        val = float(row[col])
        p01 = float(num_stats[col]["p01"])
        p99 = float(num_stats[col]["p99"])
        label = PLAIN_FEATURE_NAMES.get(col, col)
        if val < p01:
            warnings.append(
                f"{label} ({val:.1f}) is below the 1st percentile of training data ({p01:g}–{p99:g})."
            )
        elif val > p99:
            warnings.append(
                f"{label} ({val:.1f}) is above the 99th percentile of training data ({p01:g}–{p99:g})."
            )
    return warnings


def simulate_what_if(
    model: Any,
    input_record: Dict[str, Any],
    mode: str,
    base_prob: float,
) -> List[Dict[str, Any]]:
    """
    Observational What-If sensitivity on modifiable lifestyle/vital levers.
    Explicitly non-causal: illustrates how this model's score responds to input changes.
    """
    raw_cols = TIER_SCHEMAS[mode]["raw_inputs"]
    scenarios: List[Tuple[str, Dict[str, Any]]] = []
    combined: Dict[str, Any] = {}

    if mode == "basic":
        if float(input_record.get("ap_hi", 0)) > 120 or float(input_record.get("ap_lo", 0)) > 80:
            bp_fix = {
                "ap_hi": min(float(input_record["ap_hi"]), 120.0),
                "ap_lo": min(float(input_record["ap_lo"]), 80.0),
            }
            scenarios.append(("Lower blood pressure to 120/80 mm Hg", bp_fix))
            combined.update(bp_fix)

        h_m = float(input_record.get("height", 170)) / 100.0
        w_kg = float(input_record.get("weight", 70))
        bmi = w_kg / max(h_m ** 2, 0.25)
        if bmi >= 25.0:
            target_w = round(24.0 * (h_m ** 2), 1)
            scenarios.append((f"Reach healthy BMI (~24.0, weight {target_w:.0f} kg)", {"weight": target_w}))
            combined["weight"] = target_w

        if int(input_record.get("cholesterol", 1)) > 1:
            scenarios.append(("Normalize cholesterol level", {"cholesterol": 1}))
            combined["cholesterol"] = 1

        if int(input_record.get("gluc", 1)) > 1:
            scenarios.append(("Normalize blood sugar level", {"gluc": 1}))
            combined["gluc"] = 1

        if int(input_record.get("active", 1)) == 0:
            scenarios.append(("Adopt regular physical activity", {"active": 1}))
            combined["active"] = 1

        if int(input_record.get("smoke", 0)) == 1:
            scenarios.append(("Stop smoking", {"smoke": 0}))
            combined["smoke"] = 0
    else:
        if float(input_record.get("trestbps", 0)) > 120:
            scenarios.append(("Lower resting BP to 120 mm Hg", {"trestbps": 120.0}))
            combined["trestbps"] = 120.0
        if float(input_record.get("chol", 0)) > 190:
            scenarios.append(("Lower total cholesterol to 190 mg/dL", {"chol": 190.0}))
            combined["chol"] = 190.0
        if int(input_record.get("fbs", 0)) == 1:
            scenarios.append(("Normalize fasting blood sugar (<= 120 mg/dL)", {"fbs": 0}))
            combined["fbs"] = 0

    if len(combined) >= 2:
        scenarios.append(("All elevated modifiable factors improved together", combined))

    results: List[Dict[str, Any]] = []
    for desc, changes in scenarios:
        mod = dict(input_record)
        mod.update(changes)
        mod_df = pd.DataFrame([mod])[raw_cols]
        new_prob = float(model.predict_proba(mod_df)[0, 1])
        results.append(
            {
                "scenario": desc,
                "new_probability": round(new_prob, 4),
                "delta": round(new_prob - base_prob, 4),
            }
        )

    results.sort(key=lambda r: r["delta"])
    return results