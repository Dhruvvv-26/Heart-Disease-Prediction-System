"""
End-to-end dual-cohort training & audit pipeline:
  - FULL Clinical Tier:  920-row UCI Heart Disease dataset (13 hospital features)
  - BASIC Home Tier:     70,000-row Cardiovascular Disease dataset (11 home inputs + BMI & Pulse Pressure)

Each cohort is split (80/20 stratified), tuned (5-fold Stratified CV on ROC-AUC),
selected (OOF Recall with Precision >= 0.70 guard), calibration-gated (OOF Brier),
and audited (bootstrap 95% CIs + demographic subgroup Recall/FN audit) independently.
"""

from __future__ import annotations

import inspect
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    analyze_thresholds,
    bootstrap_metric_cis,
    compute_metrics,
    compute_subgroup_audit,
    evaluate_all_models,
    plot_calibration_comparison,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    TIER_SCHEMAS,
    build_feature_steps,
    compute_training_stats,
    load_and_clean_cardio_data,
    load_and_clean_data,
    resolve_cardio_dataset_path,
    resolve_dataset_path,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

RISK_TIERS = {"low_upper": 0.30, "moderate_upper": 0.65}
SCREENING_THRESHOLD = 0.30

_LR_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def get_model_configs(mode: str, scale_pos_weight: float) -> Dict[str, Dict[str, Any]]:
    """Return compact, scale-appropriate hyperparameter grids for each cohort."""
    if mode == "basic":
        # Fast, well-regularized grid tuned for ~55,000 training rows
        lr_reg = (
            {"classifier__alpha": [0.5, 1.0, 5.0]}
            if _LR_SUPPORTS_ALPHA
            else {"classifier__C": [2.0, 1.0, 0.2]}
        )
        return {
            "Logistic Regression": {
                "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                "param_grid": {**lr_reg, "classifier__class_weight": [None, "balanced"]},
            },
            "Random Forest": {
                "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                "param_grid": {
                    "classifier__n_estimators": [150],
                    "classifier__max_depth": [8, 12],
                    "classifier__min_samples_leaf": [15, 40],
                    "classifier__class_weight": [None, "balanced"],
                },
            },
            "XGBoost": {
                "estimator": XGBClassifier(
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
                "param_grid": {
                    "classifier__n_estimators": [150, 250],
                    "classifier__max_depth": [3, 5],
                    "classifier__learning_rate": [0.05, 0.1],
                    "classifier__subsample": [0.8],
                    "classifier__scale_pos_weight": [1.0, round(scale_pos_weight, 3)],
                },
            },
        }

    # Full Clinical tier (~736 training rows)
    lr_reg = (
        {"classifier__alpha": [0.2, 1.0, 2.0, 10.0, 20.0]}
        if _LR_SUPPORTS_ALPHA
        else {"classifier__C": [5.0, 1.0, 0.5, 0.1, 0.05]}
    )
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {**lr_reg, "classifier__class_weight": [None, "balanced"]},
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [4, 6, 10, None],
                "classifier__min_samples_leaf": [2, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__subsample": [0.8, 1.0],
                "classifier__scale_pos_weight": [1.0, round(scale_pos_weight, 3)],
            },
        },
    }


def train_cohort_tier(
    mode: str,
    dataset_label: str,
    dataset_file: str,
    X: pd.DataFrame,
    y: pd.Series,
    reports_dir: Path,
    cleaning_report: Dict[str, Any] | None = None,
) -> Tuple[Any, Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Run leak-free split, 5-fold CV tuning, calibration gate, CIs, and subgroup audit."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    scale_pos_weight = int((y_train == 0).sum()) / max(int((y_train == 1).sum()), 1)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    model_configs = get_model_configs(mode=mode, scale_pos_weight=scale_pos_weight)

    trained_models: Dict[str, Pipeline] = {}
    cv_summary: Dict[str, Dict[str, Any]] = {}

    print(
        f"\n=== Training Tier: {mode.upper()} ({dataset_label}) | "
        f"Train={len(X_train):,}, Test={len(X_test):,}, PosRate={y.mean():.1%} ==="
    )

    for model_name, cfg in model_configs.items():
        pipeline = Pipeline(
            steps=[
                *build_feature_steps(mode=mode),
                ("classifier", cfg["estimator"]),
            ]
        )

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=cfg["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_pipe: Pipeline = grid.best_estimator_
        trained_models[model_name] = best_pipe

        oof_probs = cross_val_predict(
            best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_050 = compute_metrics(y_train, oof_probs, threshold=0.50)
        oof_screen = compute_metrics(y_train, oof_probs, threshold=SCREENING_THRESHOLD)

        cv_summary[model_name] = {
            "best_params": grid.best_params_,
            "cv_roc_auc_mean": round(float(grid.best_score_), 4),
            "oof_at_0.50": oof_050,
            "oof_at_screening_threshold": oof_screen,
        }

        print(
            f"  - {model_name:20s} | CV AUC: {grid.best_score_:.4f} | "
            f"OOF Recall@0.50: {oof_050['recall']:.4f} (FN={oof_050['fn']}) | "
            f"Prec: {oof_050['precision']:.4f} | Brier: {oof_050['brier_score']:.4f}"
        )

    # Select winning model strictly on OOF CV Recall (with Precision >= 0.70 guard)
    eligible = [
        name
        for name, info in cv_summary.items()
        if info["oof_at_0.50"]["precision"] >= 0.70
    ] or list(cv_summary.keys())

    best_name = max(
        eligible,
        key=lambda n: (
            cv_summary[n]["oof_at_0.50"]["recall"],
            cv_summary[n]["cv_roc_auc_mean"],
            cv_summary[n]["oof_at_0.50"]["f1_score"],
        ),
    )
    raw_winner = trained_models[best_name]

    # Calibration gate: compare raw vs. Platt Scaling strictly on OOF Brier Score
    raw_oof = cv_summary[best_name]["oof_at_0.50"]
    cal_candidate = CalibratedClassifierCV(
        estimator=clone(raw_winner),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    )
    cal_oof_probs = cross_val_predict(
        cal_candidate, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    cal_oof = compute_metrics(y_train, cal_oof_probs, threshold=0.50)
    cal_candidate.fit(X_train, y_train)

    use_calibrated = (
        cal_oof["brier_score"] < raw_oof["brier_score"]
        and cal_oof["roc_auc"] >= raw_oof["roc_auc"] - 0.01
    )
    final_model = cal_candidate if use_calibrated else raw_winner

    print(
        f"  > Selected: {best_name} | OOF Brier Raw={raw_oof['brier_score']:.4f} "
        f"vs Platt={cal_oof['brier_score']:.4f} | Calibration Adopted: {use_calibrated}"
    )

    # Held-out test evaluation
    csv_name = "model_comparison.csv" if mode == "full" else "model_comparison_basic.csv"
    cm_name = "confusion_matrices.png" if mode == "full" else "confusion_matrices_basic.png"
    test_comp_df = evaluate_all_models(
        trained_models=trained_models,
        X_test=X_test,
        y_test=y_test,
        threshold=0.50,
        reports_dir=reports_dir,
        save_plots=True,
        csv_filename=csv_name,
        cm_filename=cm_name,
        plot_title=f"{mode.title()} Tier ({dataset_label}) Confusion Matrices",
    )

    raw_test_probs = raw_winner.predict_proba(X_test)[:, 1]
    cal_test_probs = cal_candidate.predict_proba(X_test)[:, 1]
    final_test_probs = cal_test_probs if use_calibrated else raw_test_probs

    final_test_050 = compute_metrics(y_test, final_test_probs, threshold=0.50)
    final_test_030 = compute_metrics(y_test, final_test_probs, threshold=SCREENING_THRESHOLD)
    threshold_table = analyze_thresholds(y_test, final_test_probs)
    bootstrap_cis = bootstrap_metric_cis(y_test, final_test_probs)
    subgroup_audit = compute_subgroup_audit(X_test, y_test, final_test_probs, threshold=0.50)

    print(
        f"  Held-Out Test ({mode.upper()} Final Model):\n"
        f"    @0.50 -> Recall={final_test_050['recall']:.4f} "
        f"(95% CI {bootstrap_cis['recall_at_0.50_ci95']}), FN={final_test_050['fn']}, "
        f"Prec={final_test_050['precision']:.4f}, AUC={final_test_050['roc_auc']:.4f} "
        f"(95% CI {bootstrap_cis['roc_auc_ci95']}), Brier={final_test_050['brier_score']:.4f}\n"
        f"    @0.30 -> Recall={final_test_030['recall']:.4f} "
        f"(95% CI {bootstrap_cis['recall_at_0.30_ci95']}), FN={final_test_030['fn']}, "
        f"Prec={final_test_030['precision']:.4f}"
    )

    sex_rows = [r for r in subgroup_audit if r["dimension"] == "Sex"]
    for sr in sex_rows:
        print(
            f"    Subgroup [{sr['group']:6s}, n={sr['n']:5d}] -> "
            f"Recall={sr['recall']:.4f}, Prec={sr['precision']:.4f}, FN={sr['fn']}"
        )

    tier_meta = {
        "mode": mode,
        "dataset_label": dataset_label,
        "dataset_file": dataset_file,
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "cleaning_report": cleaning_report or {},
        "feature_columns": TIER_SCHEMAS[mode]["raw_inputs"],
        "best_model_name": best_name,
        "calibrated": bool(use_calibrated),
        "calibration_method": "sigmoid (Platt Scaling, 5-fold CV)" if use_calibrated else "none",
        "calibration_audit": {
            "oof_raw_brier": raw_oof["brier_score"],
            "oof_cal_brier": cal_oof["brier_score"],
            "oof_raw_ece": raw_oof["ece"],
            "oof_cal_ece": cal_oof["ece"],
            "test_raw_brier": compute_metrics(y_test, raw_test_probs)["brier_score"],
            "test_cal_brier": compute_metrics(y_test, cal_test_probs)["brier_score"],
        },
        "final_test_at_0.50": final_test_050,
        "final_test_at_0.30": final_test_030,
        "bootstrap_ci95": bootstrap_cis,
        "subgroup_audit_at_0.50": subgroup_audit,
        "cv_summary": cv_summary,
        "test_comparison_at_0.50": test_comp_df.to_dict(orient="records"),
        "best_model_test_thresholds": threshold_table,
        "training_stats": compute_training_stats(X_train, mode=mode),
    }

    curve_entries = {
        f"{mode.title()} {best_name} (Final{' Cal' if use_calibrated else ' Raw'})": (
            np.asarray(y_test, dtype=int),
            final_test_probs,
        ),
        f"{mode.title()} {best_name} ({'Raw' if use_calibrated else 'Platt'})": (
            np.asarray(y_test, dtype=int),
            raw_test_probs if use_calibrated else cal_test_probs,
        ),
    }
    return final_model, tier_meta, curve_entries


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    models_dir = PROJECT_ROOT / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Full Clinical cohort (UCI 920 rows)
    uci_path = resolve_dataset_path(PROJECT_ROOT / "data" / "raw")
    X_uci, y_uci = load_and_clean_data(uci_path)

    # 2. Load Basic Home cohort (Cardiovascular 70,000 rows)
    cardio_path = resolve_cardio_dataset_path(PROJECT_ROOT / "data" / "raw")
    X_cardio, y_cardio, cardio_clean_report = load_and_clean_cardio_data(cardio_path)
    print(f"[Cardio Cleaning Audit] {cardio_clean_report}")

    # 3. Train both cohort-pure tiers
    full_model, full_meta, full_curves = train_cohort_tier(
        mode="full",
        dataset_label="UCI Clinical (13 features)",
        dataset_file=uci_path.name,
        X=X_uci,
        y=y_uci,
        reports_dir=reports_dir,
    )

    basic_model, basic_meta, basic_curves = train_cohort_tier(
        mode="basic",
        dataset_label="Cardiovascular 70k (11 inputs + BMI/PP)",
        dataset_file=cardio_path.name,
        X=X_cardio,
        y=y_cardio,
        reports_dir=reports_dir,
        cleaning_report=cardio_clean_report,
    )

    # 4. Plot calibration reliability across both cohorts
    plot_calibration_comparison(
        curves={**full_curves, **basic_curves},
        save_path=reports_dir / "calibration_curve.png",
    )

    # 5. Save serialized pipelines & unified metadata
    joblib.dump(full_model, models_dir / "full_model.joblib")
    joblib.dump(full_model, models_dir / "best_model.joblib")
    joblib.dump(basic_model, models_dir / "basic_model.joblib")

    metadata = {
        "schema_version": "3.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "risk_tiers": RISK_TIERS,
        "selection_criterion": (
            "Highest out-of-fold CV Recall (with Precision >= 0.70 guard), tie-broken by "
            "CV ROC-AUC and F1-Score; Platt Scaling adopted only when it lowers OOF Brier Score."
        ),
        # Backward-compatible top-level aliases for Full tier
        "feature_columns": FEATURE_COLUMNS,
        "best_model_name": full_meta["best_model_name"],
        "test_comparison_at_0.50": full_meta["test_comparison_at_0.50"],
        "best_model_test_thresholds": full_meta["best_model_test_thresholds"],
        "tiers": {
            "full": full_meta,
            "basic": basic_meta,
        },
    }

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== Artifacts Saved ===")
    print(f"  - Full Model (UCI):      {models_dir / 'full_model.joblib'}")
    print(f"  - Basic Model (70k):     {models_dir / 'basic_model.joblib'}")
    print(f"  - Metadata:              {models_dir / 'model_metadata.json'}")
    print(f"  - Confusion Matrices:    {reports_dir / 'confusion_matrices.png'} & confusion_matrices_basic.png")
    print(f"  - Calibration Curve:     {reports_dir / 'calibration_curve.png'}")


if __name__ == "__main__":
    main()