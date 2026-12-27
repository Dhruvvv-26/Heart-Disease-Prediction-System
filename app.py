"""
Heart Disease Prediction System — Dual-Cohort Screening UI.
- Basic Home Check:     68,568-patient Cardiovascular cohort (11 everyday inputs)
- Full Clinical Report: 920-patient UCI cohort (13 clinical inputs)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd
import streamlit as st

from src.database import fetch_logged_payloads, fetch_recent_predictions
from src.inference import (
    LOW_RISK_UPPER,
    MODERATE_RISK_UPPER,
    classify_risk_tier,
    get_runtime_bundle,
    run_prediction,
)
from src.monitoring import compute_input_drift, verify_artifact_checksums

PROJECT_ROOT = Path(__file__).resolve().parent
CM_FULL_PATH = PROJECT_ROOT / "reports" / "confusion_matrices.png"
CM_BASIC_PATH = PROJECT_ROOT / "reports" / "confusion_matrices_basic.png"
CAL_PLOT_PATH = PROJECT_ROOT / "reports" / "calibration_curve.png"

PLAIN_LABELS: Dict[str, Dict[int, str]] = {
    "sex": {1: "Male", 0: "Female"},
    "yes_no": {0: "No", 1: "Yes"},
    "level3": {1: "Normal", 2: "Slightly high", 3: "Very high"},
    "fbs": {0: "No (Normal, 120 or less)", 1: "Yes (High, over 120)"},
    "cp": {
        0: "Classic heart-related chest pain",
        1: "Unusual / mild chest discomfort",
        2: "Pain not related to the heart",
        3: "No chest pain at all",
    },
    "restecg": {
        0: "Normal",
        1: "Minor heartbeat wave change",
        2: "Thickened heart muscle",
    },
    "slope": {
        0: "Healthy upward trend",
        1: "Flat (watch closely)",
        2: "Downward trend (higher concern)",
    },
    "ca": {0: "0 (None)", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels"},
    "thal": {
        1: "Normal blood flow",
        2: "Permanent reduced flow",
        3: "Reduced flow under stress only",
    },
}

BASIC_PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {
        "age": 52, "sex": 1, "height": 170, "weight": 76.0,
        "ap_hi": 128, "ap_lo": 82, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1,
    },
    "low_risk": {
        "age": 38, "sex": 0, "height": 164, "weight": 60.0,
        "ap_hi": 112, "ap_lo": 72, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1,
    },
    "high_risk": {
        "age": 62, "sex": 1, "height": 172, "weight": 98.0,
        "ap_hi": 165, "ap_lo": 100, "cholesterol": 3, "gluc": 2,
        "smoke": 1, "alco": 0, "active": 0,
    },
}

FULL_PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {
        "age": 54, "sex": 1, "cp": 2, "trestbps": 130, "chol": 230, "fbs": 0,
        "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 1,
    },
    "low_risk": {
        "age": 41, "sex": 0, "cp": 1, "trestbps": 116, "chol": 188, "fbs": 0,
        "restecg": 0, "thalach": 176, "exang": 0, "oldpeak": 0.0, "slope": 0, "ca": 0, "thal": 1,
    },
    "high_risk": {
        "age": 66, "sex": 1, "cp": 3, "trestbps": 162, "chol": 294, "fbs": 1,
        "restecg": 2, "thalach": 112, "exang": 1, "oldpeak": 2.6, "slope": 1, "ca": 2, "thal": 3,
    },
}

st.set_page_config(
    page_title="Heart Disease Prediction System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """<style>
    header[data-testid="stHeader"] {
        background: #09090B !important;
        border-bottom: 1px solid #1F1F23;
    }
    .block-container {
        max-width: 1260px;
        padding-top: 3.4rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, h4 { letter-spacing: -0.02em; }
    .page-title { font-size: 1.6rem; font-weight: 600; color: #FAFAFA; margin: 0; line-height: 1.25; }
    .page-meta { font-size: 0.84rem; color: #A1A1AA; margin-top: 0.35rem; }
    .meta-sep { margin: 0 0.45rem; color: #3F3F46; }
    .group-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #A1A1AA;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0.9rem 0 0.45rem 0;
    }
    .group-label-first { margin-top: 0.1rem; }
    .derived-strip {
        display: flex;
        gap: 1.25rem;
        font-size: 0.8rem;
        color: #A1A1AA;
        padding: 0.45rem 0.7rem;
        background: #141418;
        border: 1px solid #232329;
        border-radius: 6px;
        margin-top: 0.4rem;
    }
    .risk-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 0.9rem 1.05rem;
        border-radius: 8px;
        border: 1px solid;
        margin-bottom: 0.9rem;
    }
    .tier-low { background: rgba(16, 185, 129, 0.08); border-color: rgba(16, 185, 129, 0.35); color: #34D399; }
    .tier-moderate { background: rgba(245, 158, 11, 0.09); border-color: rgba(245, 158, 11, 0.35); color: #FBBF24; }
    .tier-high { background: rgba(239, 68, 68, 0.09); border-color: rgba(239, 68, 68, 0.35); color: #F87171; }
    .tier-name { font-size: 1.15rem; font-weight: 600; }
    .prob-readout { font-size: 1.65rem; font-weight: 700; font-variant-numeric: tabular-nums; color: #FAFAFA; }
    .prob-caption { font-size: 0.74rem; color: #A1A1AA; text-align: right; }
    .scale-wrap { margin: 0.35rem 0 1rem 0; }
    .scale-track {
        position: relative;
        height: 8px;
        border-radius: 999px;
        background: linear-gradient(90deg, #10B981 0%, #10B981 30%, #F59E0B 30%, #F59E0B 65%, #EF4444 65%, #EF4444 100%);
        opacity: 0.85;
    }
    .scale-pin {
        position: absolute;
        top: -5px;
        width: 4px;
        height: 18px;
        background: #FAFAFA;
        border-radius: 2px;
        transform: translateX(-50%);
        box-shadow: 0 0 0 2px #09090B;
    }
    .scale-ticks {
        display: flex;
        justify-content: space-between;
        font-size: 0.73rem;
        color: #71717A;
        margin-top: 0.45rem;
        font-variant-numeric: tabular-nums;
    }
    .driver-row {
        display: grid;
        grid-template-columns: 1.35fr 1fr 0.55fr;
        align-items: center;
        gap: 0.5rem;
        padding: 0.32rem 0;
        border-bottom: 1px solid #1C1C21;
        font-size: 0.82rem;
    }
    .driver-name { color: #E4E4E7; }
    .driver-bar-bg { height: 6px; background: #1C1C21; border-radius: 4px; overflow: hidden; }
    .driver-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; font-size: 0.78rem; }
    .whatif-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.45rem 0.65rem;
        margin-bottom: 0.38rem;
        border-radius: 6px;
        background: #141418;
        border: 1px solid #232329;
        font-size: 0.81rem;
        color: #E4E4E7;
    }
    .ood-box {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 6px;
        padding: 0.6rem 0.8rem;
        margin: 0.65rem 0;
        font-size: 0.8rem;
        color: #FDE68A;
        line-height: 1.45;
    }
    .disclaimer-text {
        font-size: 0.79rem;
        color: #71717A;
        line-height: 1.5;
        border-top: 1px solid #1F1F23;
        padding-top: 0.8rem;
        margin-top: 1.15rem;
    }
    </style>""",
    unsafe_allow_html=True,
)


def init_form_state() -> None:
    for field, val in BASIC_PRESETS["default"].items():
        st.session_state.setdefault(f"b_{field}", val)
    for field, val in FULL_PRESETS["default"].items():
        st.session_state.setdefault(f"f_{field}", val)
    st.session_state.setdefault("tier_results", {})


def apply_preset(mode: str, preset_name: str) -> None:
    if mode == "basic":
        for field, val in BASIC_PRESETS[preset_name].items():
            st.session_state[f"b_{field}"] = val
    else:
        for field, val in FULL_PRESETS[preset_name].items():
            st.session_state[f"f_{field}"] = val


@st.cache_resource
def load_shared_bundle() -> Dict[str, Any]:
    return get_runtime_bundle()


def execute_screening(mode: str, payload: Dict[str, Any], db_backend: str) -> Dict[str, Any]:
    """Route via FastAPI if API_URL is configured; otherwise run shared local inference."""
    api_url = os.getenv("API_URL", "").strip().rstrip("/")
    if api_url:
        try:
            resp = httpx.post(f"{api_url}/predict/{mode}", json=payload, timeout=15.0)
            resp.raise_for_status()
            body = resp.json()
            risk_tier, tier_css, tier_desc = classify_risk_tier(body["risk_probability"])
            return {
                "mode": body["mode"],
                "model_name": body["model_name"],
                "calibrated": body["calibrated"],
                "risk_probability": body["risk_probability"],
                "risk_tier": risk_tier,
                "tier_css": tier_css,
                "tier_desc": tier_desc,
                "ood_warnings": body["ood_warnings"],
                "explanation": {
                    "method": body["explanation_method"],
                    "unit": body["explanation_unit"],
                    "drivers": body["top_drivers"],
                },
                "what_if_scenarios": body["what_if_scenarios"],
                "log_id": body["log_id"],
                "log_error": None,
                "db_backend": f"FastAPI -> {db_backend}",
            }
        except Exception:
            pass  # Graceful fallback to local inference if API container is restarting
    return run_prediction(mode=mode, payload=payload, log_to_db=True)


def build_risk_header_html(risk_tier: str, tier_css: str, probability: float) -> str:
    return (
        f'<div class="risk-header {tier_css}">'
        f'<div><div class="tier-name">{risk_tier}</div></div>'
        f'<div><div class="prob-readout">{probability:.3f}</div>'
        f'<div class="prob-caption">Estimated Risk Probability</div></div>'
        f"</div>"
    )


def build_risk_scale_html(probability: float) -> str:
    pct = min(max(probability * 100.0, 1.0), 99.0)
    return (
        '<div class="scale-wrap">'
        f'<div class="scale-track"><div class="scale-pin" style="left:{pct:.1f}%;"></div></div>'
        '<div class="scale-ticks">'
        "<span>0.00 (Low)</span>"
        f"<span>{LOW_RISK_UPPER:.2f}</span>"
        f"<span>{MODERATE_RISK_UPPER:.2f}</span>"
        "<span>1.00 (High)</span>"
        "</div>"
        "</div>"
    )


def build_drivers_html(drivers: List[Dict[str, Any]], max_items: int = 5) -> str:
    top = drivers[:max_items]
    if not top:
        return ""
    max_abs = max(abs(d["contribution"]) for d in top) or 1.0
    rows: List[str] = []
    for d in top:
        val = float(d["contribution"])
        width = max(min((abs(val) / max_abs) * 100.0, 100.0), 6.0)
        color = "#F87171" if val > 0 else "#34D399"
        sign = "+" if val > 0 else ""
        rows.append(
            '<div class="driver-row">'
            f'<div class="driver-name">{d["label"]}</div>'
            f'<div class="driver-bar-bg"><div style="width:{width:.1f}%;height:100%;background:{color};border-radius:4px;"></div></div>'
            f'<div class="driver-val" style="color:{color};">{sign}{val:.3f}</div>'
            "</div>"
        )
    return "".join(rows)


def build_what_if_html(scenarios: List[Dict[str, Any]]) -> str:
    rows: List[str] = []
    for s in scenarios:
        delta = float(s["delta"])
        new_p = float(s["new_probability"])
        color = "#34D399" if delta < 0 else "#F87171"
        sign = "+" if delta > 0 else ""
        rows.append(
            '<div class="whatif-row">'
            f'<span>{s["scenario"]}</span>'
            f'<span style="font-variant-numeric:tabular-nums;font-weight:600;color:{color};">'
            f'{new_p:.3f} ({sign}{delta:.3f})</span>'
            "</div>"
        )
    return "".join(rows)


def generate_suggestions(mode: str, features: Dict[str, Any], risk_tier: str) -> List[str]:
    tips: List[str] = []
    if risk_tier == "High Risk":
        tips.append("**Book a doctor's check-up:** Share these numbers with a doctor for formal cardiovascular testing.")
    elif risk_tier == "Moderate Risk":
        tips.append("**Plan a routine check-up:** Discuss blood pressure, cholesterol, and family history at your next visit.")

    if mode == "basic":
        if features["ap_hi"] >= 130 or features["ap_lo"] >= 85:
            tips.append(f"**Blood pressure ({int(features['ap_hi'])}/{int(features['ap_lo'])}):** Reducing salty foods, staying active, and tracking home BP readings are practical first steps.")
        bmi = features["weight"] / ((features["height"] / 100.0) ** 2)
        if bmi >= 25.0:
            tips.append(f"**Body weight (BMI {bmi:.1f}):** Even modest, gradual weight reduction tends to ease strain on blood pressure and cholesterol.")
        if features["cholesterol"] > 1:
            tips.append("**Cholesterol:** Adding soluble fiber (oats, beans, vegetables) and cutting saturated fats helps support healthier lipids.")
        if features["gluc"] > 1:
            tips.append("**Blood sugar:** Prioritize whole grains over sugary drinks/snacks and ask a doctor about an HbA1c test.")
        if features["smoke"] == 1:
            tips.append("**Smoking:** Stopping smoking is one of the single highest-impact steps for lowering heart risk.")
        if features["active"] == 0:
            tips.append("**Physical activity:** Aiming for steady daily walking (e.g., 30 minutes most days) supports heart health.")
    else:
        if features["trestbps"] >= 130:
            tips.append(f"**Blood pressure ({int(features['trestbps'])}):** Cutting back on salty/packaged foods and tracking home BP readings are practical first steps.")
        if features["chol"] >= 200:
            tips.append(f"**Cholesterol ({int(features['chol'])}):** Eating more fiber and limiting saturated fats helps support healthier lipids.")
        if features["fbs"] == 1:
            tips.append("**Blood sugar (> 120):** Ask a doctor whether a follow-up HbA1c test makes sense.")
        if features["exang"] == 1 or float(features.get("oldpeak", 0.0)) >= 1.5:
            tips.append("**Exercise precautions:** Because exercise-linked warning signs were entered, consult a doctor before intense workouts.")

    if not tips:
        tips.append("**Maintain baseline habits:** Regular moderate activity, balanced meals, quality sleep, and annual check-ups.")
    return tips


def main() -> None:
    init_form_state()

    try:
        bundle = load_shared_bundle()
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()

    metadata = bundle["metadata"]
    db_backend = bundle["db_backend"]
    tiers_meta = metadata["tiers"]

    # Screening Mode Toggle
    mode_choice = st.radio(
        "Screening Mode",
        options=["basic", "full"],
        format_func=lambda m: (
            f"Basic Home Check ({tiers_meta['basic']['dataset_rows']:,} patients — everyday health inputs)"
            if m == "basic"
            else f"Full Clinical Report ({tiers_meta['full']['dataset_rows']:,} patients — ECG, stress test & scans)"
        ),
        horizontal=True,
        label_visibility="collapsed",
    )

    active_tier = tiers_meta[mode_choice]
    model_name = active_tier["best_model_name"]
    cal_tag = "Platt Calibrated" if active_tier.get("calibrated") else "Raw (Verified)"
    m50 = active_tier["final_test_at_0.50"]
    m30 = active_tier["final_test_at_0.30"]
    db_short = "PostgreSQL" if db_backend.startswith("PostgreSQL") else "SQLite"

    # Minimal monochrome header
    header_html = (
        "<div>"
        '<div class="page-title">Heart Disease Prediction System</div>'
        '<div class="page-meta">'
        f'Cohort: <strong style="color:#E4E4E7;">{active_tier["dataset_rows"]:,} patients</strong>'
        '<span class="meta-sep">|</span>'
        f'Model: <strong style="color:#E4E4E7;">{model_name} ({cal_tag})</strong>'
        '<span class="meta-sep">|</span>'
        f'Recall @0.30: <strong style="color:#E4E4E7;">{m30["recall"]:.1%}</strong>'
        '<span class="meta-sep">|</span>'
        f'ROC-AUC: <strong style="color:#E4E4E7;">{m50["roc_auc"]:.3f}</strong>'
        '<span class="meta-sep">|</span>'
        f'Brier: <strong style="color:#E4E4E7;">{m50["brier_score"]:.3f}</strong>'
        '<span class="meta-sep">|</span>'
        f'Storage: <strong style="color:#E4E4E7;">{db_short}</strong>'
        "</div>"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)
    st.divider()

    form_col, result_col = st.columns([1.32, 1.0], gap="large")

    with form_col:
        h_title, h_b1, h_b2, h_b3 = st.columns([2.1, 0.9, 0.9, 0.75], vertical_alignment="center")
        with h_title:
            st.subheader("Patient Information")
        with h_b1:
            st.button("Low risk", on_click=apply_preset, args=(mode_choice, "low_risk"), use_container_width=True)
        with h_b2:
            st.button("High risk", on_click=apply_preset, args=(mode_choice, "high_risk"), use_container_width=True)
        with h_b3:
            st.button("Reset", on_click=apply_preset, args=(mode_choice, "default"), use_container_width=True)

        submitted = False
        input_record: Dict[str, Any] = {}
        validation_error = ""

        with st.form("patient_form"):
            if mode_choice == "basic":
                st.markdown('<div class="group-label group-label-first">Basic Details &amp; Body Measurements</div>', unsafe_allow_html=True)
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    age = st.number_input("Age (years)", min_value=18, max_value=100, step=1, key="b_age")
                with c2:
                    sex = st.selectbox(
                        "Sex",
                        options=list(PLAIN_LABELS["sex"].keys()),
                        format_func=lambda k: PLAIN_LABELS["sex"][k],
                        key="b_sex",
                    )
                with c3:
                    height = st.number_input("Height (cm)", min_value=120, max_value=220, step=1, key="b_height")
                with c4:
                    weight = st.number_input("Weight (kg)", min_value=35.0, max_value=200.0, step=0.5, format="%.1f", key="b_weight")

                st.markdown('<div class="group-label">Blood Pressure &amp; Routine Lab Levels</div>', unsafe_allow_html=True)
                c5, c6 = st.columns(2)
                with c5:
                    ap_hi = st.number_input(
                        "Top Blood Pressure (Systolic)",
                        min_value=70, max_value=250, step=1,
                        help="Upper blood pressure number (mm Hg). Normal is around 120.",
                        key="b_ap_hi",
                    )
                with c6:
                    ap_lo = st.number_input(
                        "Bottom Blood Pressure (Diastolic)",
                        min_value=40, max_value=180, step=1,
                        help="Lower blood pressure number (mm Hg). Normal is around 80.",
                        key="b_ap_lo",
                    )

                c7, c8 = st.columns(2)
                with c7:
                    cholesterol = st.selectbox(
                        "Cholesterol Level",
                        options=list(PLAIN_LABELS["level3"].keys()),
                        format_func=lambda k: PLAIN_LABELS["level3"][k],
                        help="General result from a routine cholesterol check.",
                        key="b_cholesterol",
                    )
                with c8:
                    gluc = st.selectbox(
                        "Blood Sugar Level",
                        options=list(PLAIN_LABELS["level3"].keys()),
                        format_func=lambda k: PLAIN_LABELS["level3"][k],
                        help="General result from a routine glucose / blood sugar test.",
                        key="b_gluc",
                    )

                st.markdown('<div class="group-label">Daily Habits</div>', unsafe_allow_html=True)
                c9, c10, c11 = st.columns(3)
                with c9:
                    smoke = st.selectbox(
                        "Do You Smoke?",
                        options=list(PLAIN_LABELS["yes_no"].keys()),
                        format_func=lambda k: PLAIN_LABELS["yes_no"][k],
                        key="b_smoke",
                    )
                with c10:
                    alco = st.selectbox(
                        "Regular Alcohol Use?",
                        options=list(PLAIN_LABELS["yes_no"].keys()),
                        format_func=lambda k: PLAIN_LABELS["yes_no"][k],
                        key="b_alco",
                    )
                with c11:
                    active = st.selectbox(
                        "Physically Active?",
                        options=list(PLAIN_LABELS["yes_no"].keys()),
                        format_func=lambda k: PLAIN_LABELS["yes_no"][k],
                        key="b_active",
                    )

                live_bmi = float(weight) / ((float(height) / 100.0) ** 2)
                live_pp = int(ap_hi) - int(ap_lo)
                st.markdown(
                    f'<div class="derived-strip">'
                    f'<span>Computed BMI: <strong style="color:#FAFAFA;">{live_bmi:.1f}</strong></span>'
                    f'<span>Pulse Pressure: <strong style="color:#FAFAFA;">{live_pp} mm Hg</strong></span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

                submitted = st.form_submit_button("Predict Heart Disease Risk", type="primary", use_container_width=True)
                if submitted:
                    if ap_hi <= ap_lo:
                        validation_error = "Top blood pressure (Systolic) must be higher than bottom blood pressure (Diastolic)."
                    else:
                        input_record = {
                            "age": float(age), "sex": int(sex), "height": float(height),
                            "weight": float(weight), "ap_hi": float(ap_hi), "ap_lo": float(ap_lo),
                            "cholesterol": int(cholesterol), "gluc": int(gluc),
                            "smoke": int(smoke), "alco": int(alco), "active": int(active),
                        }
            else:
                st.markdown('<div class="group-label group-label-first">Basic Details &amp; Health Numbers</div>', unsafe_allow_html=True)
                c1, c2, c3 = st.columns(3)
                with c1:
                    age = st.number_input("Age (years)", min_value=18, max_value=100, step=1, key="f_age")
                with c2:
                    sex = st.selectbox("Sex", options=list(PLAIN_LABELS["sex"].keys()), format_func=lambda k: PLAIN_LABELS["sex"][k], key="f_sex")
                with c3:
                    fbs = st.selectbox("High Fasting Blood Sugar?", options=list(PLAIN_LABELS["fbs"].keys()), format_func=lambda k: PLAIN_LABELS["fbs"][k], key="f_fbs")

                c4, c5 = st.columns(2)
                with c4:
                    trestbps = st.number_input("Resting Blood Pressure (top number)", min_value=80, max_value=240, step=1, key="f_trestbps")
                with c5:
                    chol = st.number_input("Total Cholesterol (mg/dL)", min_value=100, max_value=600, step=1, key="f_chol")

                st.markdown('<div class="group-label">Symptoms</div>', unsafe_allow_html=True)
                c6, c7 = st.columns(2)
                with c6:
                    cp = st.selectbox("Type of Chest Pain", options=list(PLAIN_LABELS["cp"].keys()), format_func=lambda k: PLAIN_LABELS["cp"][k], key="f_cp")
                with c7:
                    exang = st.selectbox("Chest Pain During Exercise?", options=list(PLAIN_LABELS["yes_no"].keys()), format_func=lambda k: PLAIN_LABELS["yes_no"][k], key="f_exang")

                st.markdown('<div class="group-label">Hospital ECG, Stress Test &amp; Scans</div>', unsafe_allow_html=True)
                c8, c9, c10 = st.columns(3)
                with c8:
                    restecg = st.selectbox("Resting Heart Scan (ECG)", options=list(PLAIN_LABELS["restecg"].keys()), format_func=lambda k: PLAIN_LABELS["restecg"][k], key="f_restecg")
                with c9:
                    thalach = st.number_input("Highest Exercise Heart Rate", min_value=60, max_value=220, step=1, key="f_thalach")
                with c10:
                    oldpeak = st.number_input("Heart Strain Score (Stress Test)", min_value=-2.0, max_value=7.0, step=0.1, format="%.1f", key="f_oldpeak")

                c11, c12, c13 = st.columns(3)
                with c11:
                    slope = st.selectbox("Heartbeat Trend at Peak Exercise", options=list(PLAIN_LABELS["slope"].keys()), format_func=lambda k: PLAIN_LABELS["slope"][k], key="f_slope")
                with c12:
                    ca = st.selectbox("Narrowed Heart Vessels on Scan", options=list(PLAIN_LABELS["ca"].keys()), format_func=lambda k: PLAIN_LABELS["ca"][k], key="f_ca")
                with c13:
                    thal = st.selectbox("Heart Blood Flow Test", options=list(PLAIN_LABELS["thal"].keys()), format_func=lambda k: PLAIN_LABELS["thal"][k], key="f_thal")

                submitted = st.form_submit_button("Predict Heart Disease Risk", type="primary", use_container_width=True)
                if submitted:
                    input_record = {
                        "age": float(age), "sex": int(sex), "cp": int(cp), "trestbps": float(trestbps),
                        "chol": float(chol), "fbs": int(fbs), "restecg": int(restecg),
                        "thalach": float(thalach), "exang": int(exang), "oldpeak": float(oldpeak),
                        "slope": int(slope), "ca": float(ca), "thal": int(thal),
                    }

        if validation_error:
            st.error(validation_error)

    if submitted and not validation_error:
        result = execute_screening(mode_choice, input_record, db_backend)
        result["features"] = input_record
        st.session_state["tier_results"][mode_choice] = result

    # Right Pane: Risk Assessment + TreeSHAP + What-If Simulator
    with result_col:
        st.subheader("Risk Assessment")

        with st.container(border=True):
            res = st.session_state["tier_results"].get(mode_choice)

            if res:
                st.markdown(build_risk_header_html(res["risk_tier"], res["tier_css"], res["risk_probability"]), unsafe_allow_html=True)
                st.markdown(build_risk_scale_html(res["risk_probability"]), unsafe_allow_html=True)
                st.caption(res["tier_desc"])

                if res["ood_warnings"]:
                    warn_body = "<br>".join(f"&bull; {w}" for w in res["ood_warnings"])
                    st.markdown(
                        '<div class="ood-box"><strong>Out-of-Range Input Notice:</strong> '
                        f"One or more values fall outside 98% of training records:<br>{warn_body}</div>",
                        unsafe_allow_html=True,
                    )

                exp = res["explanation"]
                st.markdown('<div class="group-label">Top Drivers Behind This Score</div>', unsafe_allow_html=True)
                st.caption(f"{exp['method']} ({exp['unit']}; red pushes risk up, green lowers risk)")
                st.markdown(build_drivers_html(exp["drivers"], max_items=5), unsafe_allow_html=True)

                if res["what_if_scenarios"]:
                    st.markdown('<div class="group-label">What-If Sensitivity (Model Simulation)</div>', unsafe_allow_html=True)
                    st.caption("Observational model sensitivity only—not a guaranteed clinical outcome.")
                    st.markdown(build_what_if_html(res["what_if_scenarios"]), unsafe_allow_html=True)

                st.markdown('<div class="group-label">General Next Steps</div>', unsafe_allow_html=True)
                for tip in generate_suggestions(mode_choice, res["features"], res["risk_tier"]):
                    st.markdown(f"- {tip}")

                if res["log_id"] is not None:
                    st.caption(f"Logged anonymously as Record #{res['log_id']} ({res['db_backend']})")
                elif res["log_error"]:
                    st.caption(f"Logging skipped: {res['log_error']}")
            else:
                st.markdown("Fill in the details on the left (or load a sample profile) and click **Predict Heart Disease Risk**.")
                st.markdown(
                    f"**Screening Risk Tiers**\n"
                    f"- **Low Risk:** `< {LOW_RISK_UPPER:.2f}`\n"
                    f"- **Moderate Risk:** `{LOW_RISK_UPPER:.2f} – {MODERATE_RISK_UPPER:.2f}`\n"
                    f"- **High Risk:** `> {MODERATE_RISK_UPPER:.2f}`"
                )

        st.markdown(
            '<div class="disclaimer-text">'
            "<strong>Medical Disclaimer:</strong> Strictly for educational and demonstration purposes. "
            "Trained on historical public datasets (70k Cardiovascular cohort &amp; UCI Heart Disease cohort), "
            "this tool is not a medical device or clinical diagnostic tool and does not replace professional "
            "medical advice, diagnosis, or treatment."
            "</div>",
            unsafe_allow_html=True,
        )

    # Bottom Analytics, Bootstrap CIs, Subgroup Fairness & Audit Logs
    st.write("")
    tab_tiers, tab_fair, tab_plots, tab_logs = st.tabs(
        ["Cohort Benchmarks & CIs", "Subgroup Fairness Audit", "Calibration & Confusion Matrices", "Recent Logs"]
    )

    with tab_tiers:
        summary_rows = []
        for m_key in ("basic", "full"):
            tm = tiers_meta[m_key]
            t50 = tm["final_test_at_0.50"]
            t30 = tm["final_test_at_0.30"]
            ci = tm["bootstrap_ci95"]
            summary_rows.append(
                {
                    "Tier": tm["dataset_label"],
                    "Test N": tm["test_rows"],
                    "Model": tm["best_model_name"],
                    "Calibrated": "Platt" if tm["calibrated"] else "Raw",
                    "Recall @0.50 (95% CI)": f"{t50['recall']:.3f} [{ci['recall_at_0.50_ci95'][0]:.3f}, {ci['recall_at_0.50_ci95'][1]:.3f}]",
                    "Recall @0.30 (95% CI)": f"{t30['recall']:.3f} [{ci['recall_at_0.30_ci95'][0]:.3f}, {ci['recall_at_0.30_ci95'][1]:.3f}]",
                    "ROC-AUC (95% CI)": f"{t50['roc_auc']:.3f} [{ci['roc_auc_ci95'][0]:.3f}, {ci['roc_auc_ci95'][1]:.3f}]",
                    "Brier": t50["brier_score"],
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

        st.caption(f"Candidate comparison on the held-out test set ({active_tier['dataset_label']}):")
        st.dataframe(pd.DataFrame(active_tier["test_comparison_at_0.50"]), hide_index=True, use_container_width=True)

    with tab_fair:
        st.caption(f"Held-out test subgroup Recall, Precision, and False Negatives at threshold 0.50 ({active_tier['dataset_label']}):")
        st.dataframe(pd.DataFrame(active_tier["subgroup_audit_at_0.50"]), hide_index=True, use_container_width=True)

        thresh_df = pd.DataFrame(active_tier["best_model_test_thresholds"])[
            ["threshold", "recall", "precision", "f1_score", "fn", "fp"]
        ]
        st.caption("Screening threshold sensitivity (Recall vs. False Negatives):")
        st.dataframe(thresh_df, hide_index=True, use_container_width=True)

    with tab_plots:
        p1, p2 = st.columns([1.0, 1.35])
        with p1:
            if CAL_PLOT_PATH.exists():
                st.image(str(CAL_PLOT_PATH), caption="Calibration Reliability Curves (Both Cohorts)")
        with p2:
            cm_path = CM_BASIC_PATH if mode_choice == "basic" else CM_FULL_PATH
            if cm_path.exists():
                st.image(str(cm_path), caption=f"Confusion Matrices — {active_tier['dataset_label']}")

    with tab_logs:
        integrity = verify_artifact_checksums()
        st.caption(
            f"Storage backend: **{db_backend}** | "
            f"Model checksums: **{integrity['status']}** ({integrity['checked']} artifacts)"
        )

        recent = fetch_recent_predictions(limit=15)
        if recent:
            st.dataframe(pd.DataFrame(recent), hide_index=True, use_container_width=True)
        else:
            st.info("No predictions logged yet.")

        st.markdown("**Live Input Drift Monitor** *(logged requests vs. training cohort)*")
        drift = compute_input_drift(
            mode=mode_choice,
            training_stats=active_tier.get("training_stats", {}),
            payloads=fetch_logged_payloads(mode=mode_choice, limit=200),
        )
        if drift["status"] == "insufficient_samples":
            st.caption(
                f"Collecting baseline traffic ({drift['sample_count']}/{drift['min_samples_required']} "
                f"logged {mode_choice} predictions needed before computing drift)."
            )
        else:
            st.caption(f"Drift status ({drift['sample_count']} samples): **{drift['status']}**")
            st.dataframe(pd.DataFrame(drift["features"]), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()