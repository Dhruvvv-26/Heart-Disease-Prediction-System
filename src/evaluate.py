"""
Evaluation utilities: discrimination & calibration metrics, bootstrap 95% CIs,
demographic subgroup Recall/FN audits, threshold sensitivity, confusion matrices,
and calibration reliability plots across independent cohorts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        mask = (yp >= low) & (yp <= high if i == n_bins - 1 else yp < high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return round(float(ece), 4)


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute discrimination, calibration, and confusion matrix metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": compute_ece(y_true, y_prob, n_bins=10),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_metric_cis(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bootstrap: int | None = None,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """
    Compute non-parametric 95% bootstrap confidence intervals for Recall@0.50,
    Recall@0.30, ROC-AUC, and Brier Score on the held-out test set.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    n = len(yt)
    if n_bootstrap is None:
        n_bootstrap = 300 if n > 5000 else 1000

    rng = np.random.default_rng(seed)
    rec50, rec30, aucs, briers = [], [], [], []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        pb = yp[idx]
        if yb.min() == yb.max():
            continue
        rec50.append(recall_score(yb, (pb >= 0.50).astype(int), zero_division=0))
        rec30.append(recall_score(yb, (pb >= 0.30).astype(int), zero_division=0))
        aucs.append(roc_auc_score(yb, pb))
        briers.append(brier_score_loss(yb, pb))

    def _ci(vals: List[float]) -> List[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_bootstrap": int(n_bootstrap),
        "recall_at_0.50_ci95": _ci(rec50),
        "recall_at_0.30_ci95": _ci(rec30),
        "roc_auc_ci95": _ci(aucs),
        "brier_score_ci95": _ci(briers),
    }


def compute_subgroup_audit(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> List[Dict[str, Any]]:
    """
    Audit screening Recall, Precision, and False Negatives across biological sex
    and age brackets to surface potential demographic performance gaps.
    """
    df_eval = pd.DataFrame(
        {
            "sex": X_test["sex"].values,
            "age": X_test["age"].values,
            "y_true": np.asarray(y_test, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
        }
    )

    slices: List[Tuple[str, str, pd.Series]] = [
        ("Sex", "Female", df_eval["sex"] == 0),
        ("Sex", "Male", df_eval["sex"] == 1),
        ("Age", "< 50 yrs", df_eval["age"] < 50),
        ("Age", "50–59 yrs", (df_eval["age"] >= 50) & (df_eval["age"] < 60)),
        ("Age", "60+ yrs", df_eval["age"] >= 60),
    ]

    rows: List[Dict[str, Any]] = []
    for dimension, group_name, mask in slices:
        sub = df_eval.loc[mask]
        n = int(len(sub))
        if n == 0:
            continue
        yt = sub["y_true"].values
        yp = sub["y_prob"].values
        pred = (yp >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        auc_val = (
            round(float(roc_auc_score(yt, yp)), 4)
            if len(np.unique(yt)) == 2
            else None
        )
        rows.append(
            {
                "dimension": dimension,
                "group": group_name,
                "n": n,
                "positive_rate": round(float(yt.mean()), 4),
                "recall": round(float(recall_score(yt, pred, zero_division=0)), 4),
                "precision": round(float(precision_score(yt, pred, zero_division=0)), 4),
                "roc_auc": auc_val,
                "fn": int(fn),
                "fp": int(fp),
            }
        )

    return rows


def analyze_thresholds(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    thresholds: List[float] | None = None,
) -> List[Dict[str, Any]]:
    if thresholds is None:
        thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.65]
    return [compute_metrics(y_true, y_prob, threshold=t) for t in thresholds]


def evaluate_all_models(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
    reports_dir: Path | str = "reports",
    save_plots: bool = True,
    csv_filename: str = "model_comparison.csv",
    cm_filename: str = "confusion_matrices.png",
    plot_title: str = "Held-Out Test Set Confusion Matrices",
) -> pd.DataFrame:
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    confusion_matrices: Dict[str, np.ndarray] = {}

    for model_name, pipeline in trained_models.items():
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_prob, threshold=threshold)
        rows.append({"model": model_name, **metrics})
        confusion_matrices[model_name] = np.array(
            [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["recall", "roc_auc"], ascending=[False, False]
    ).reset_index(drop=True)

    comparison_df.to_csv(reports_path / csv_filename, index=False)

    if save_plots:
        _plot_confusion_matrices(
            confusion_matrices,
            threshold=threshold,
            save_path=reports_path / cm_filename,
            title=plot_title,
        )

    return comparison_df


def plot_calibration_comparison(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Path | str,
    title: str = "Probability Calibration Reliability Curves (Held-Out Test Sets)",
) -> None:
    """Plot calibration reliability curves across cohorts: label -> (y_true, y_prob)."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfectly calibrated")

    colors = ["#2563eb", "#10b981", "#f59e0b", "#ef4444"]
    for idx, (label, (yt, probs)) in enumerate(curves.items()):
        frac_pos, mean_pred = calibration_curve(yt, probs, n_bins=10, strategy="quantile")
        brier = brier_score_loss(yt, probs)
        ece = compute_ece(yt, probs)
        ax.plot(
            mean_pred,
            frac_pos,
            marker="o",
            linewidth=2,
            color=colors[idx % len(colors)],
            label=f"{label} (Brier={brier:.3f}, ECE={ece:.3f})",
        )

    ax.set_xlabel("Mean Predicted Risk Probability", fontsize=10)
    ax.set_ylabel("Observed Disease Rate", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.3)

    plt.tight_layout()
    fig.savefig(Path(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(
    cm_dict: Dict[str, np.ndarray],
    threshold: float,
    save_path: Path,
    title: str = "Held-Out Test Set Confusion Matrices",
) -> None:
    n_models = len(cm_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.8))
    if n_models == 1:
        axes = [axes]

    labels = ["No Disease (0)", "Disease (1)"]

    for ax, (model_name, cm) in zip(axes, cm_dict.items()):
        tn, fp, fn, tp = cm.ravel()
        annot = np.array(
            [[f"TN\n{tn}", f"FP\n{fp}"], [f"FN (Missed)\n{fn}", f"TP\n{tp}"]]
        )

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ax.set_title(f"{model_name}\nRecall: {recall_val:.3f} | FN: {fn}", fontsize=12, pad=10)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    fig.suptitle(f"{title} (Threshold = {threshold:.2f})", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)