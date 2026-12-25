"""Model evaluation metrics, per-condition breakdowns, and Seaborn/Matplotlib charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils import ensure_dir, resolve_path, save_json, setup_logger

logger = setup_logger(__name__)


def _compute_scores(model: Any, X: np.ndarray) -> np.ndarray | None:
    """Return continuous positive-class confidence scores for ROC-AUC if available."""
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X)
            if probs.shape[1] >= 2:
                return probs[:, 1]
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        try:
            return model.decision_function(X)
        except Exception:
            pass
    return None


def _plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    """Save a dark-navy themed confusion matrix matching the dashboard visual style."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Free (0)", "Occupied (1)"],
        yticklabels=["Free (0)", "Occupied (1)"],
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Linear SVM (LBP + HOG)", color="#f8fafc", fontsize=13, pad=12, weight="bold")
    ax.set_xlabel("Predicted Label", color="#cbd5e1", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Label", color="#cbd5e1", fontsize=11, labelpad=8)
    ax.tick_params(colors="#e2e8f0", labelsize=10)

    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(colors="#cbd5e1")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_metrics_bar(metrics: dict[str, float], out_path: Path) -> None:
    """Save a bar chart of Accuracy, Precision, Recall, and F1-Score."""
    keys = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    values = [metrics[k] * 100.0 for k in keys]
    colors = ["#3b82f6", "#22c55e", "#a855f7", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor="#0f172a")
    ax.set_facecolor("#162036")
    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor="#1e293b")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", color="#cbd5e1", fontsize=11)
    ax.set_title("Classification Performance (Test Set)", color="#f8fafc", fontsize=13, pad=12, weight="bold")
    ax.tick_params(colors="#e2e8f0", labelsize=10)
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.45)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=10,
            weight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_condition_breakdown(df: pd.DataFrame, out_path: Path) -> None:
    """Save per-weather / per-parking-lot accuracy breakdown chart if available."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2), facecolor="#0f172a")
    ax.set_facecolor("#162036")
    bars = ax.bar(df["group"], df["accuracy"] * 100.0, color="#3b82f6", width=0.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)", color="#cbd5e1")
    ax.set_title("Accuracy by Condition / Parking Lot", color="#f8fafc", fontsize=12, pad=10, weight="bold")
    ax.tick_params(colors="#e2e8f0", axis="both")
    plt.xticks(rotation=15, ha="right")
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.45)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    for bar, val in zip(bars, df["accuracy"] * 100.0):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", color="#f8fafc", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: dict[str, Any],
    test_metadata: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained classifier on held-out test features and save artifacts."""
    eval_dir = ensure_dir(resolve_path(output_dir or config.get("paths", {}).get("evaluation_dir", "outputs/evaluation")))

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

    roc_auc: float | None = None
    if len(np.unique(y_test)) == 2:
        scores = _compute_scores(model, X_test)
        if scores is not None:
            roc_auc = float(roc_auc_score(y_test, scores))

    cls_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["FREE", "OCCUPIED"],
        output_dict=True,
        zero_division=0,
    )

    condition_rows: list[dict[str, Any]] = []
    if test_metadata is not None and len(test_metadata) == len(y_test):
        eval_df = test_metadata.reset_index(drop=True).copy()
        eval_df["y_true"] = y_test
        eval_df["y_pred"] = y_pred
        for col in ("weather", "parking_lot"):
            if col in eval_df.columns:
                valid_vals = [v for v in eval_df[col].unique() if v != "unknown"]
                for val in sorted(valid_vals):
                    sub = eval_df[eval_df[col] == val]
                    condition_rows.append(
                        {
                            "category": col,
                            "group": f"{col}: {val}",
                            "samples": int(len(sub)),
                            "accuracy": float(accuracy_score(sub["y_true"], sub["y_pred"])),
                            "f1_score": float(f1_score(sub["y_true"], sub["y_pred"], pos_label=1, zero_division=0)),
                        }
                    )

    cm_path = eval_dir / "confusion_matrix.png"
    summary_path = eval_dir / "metrics_summary.png"
    _plot_confusion_matrix(cm, cm_path)
    _plot_metrics_bar(
        {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1},
        summary_path,
    )

    breakdown_path: Path | None = None
    if condition_rows:
        breakdown_path = eval_dir / "condition_breakdown.png"
        _plot_condition_breakdown(pd.DataFrame(condition_rows), breakdown_path)

    results: dict[str, Any] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "test_samples": int(len(y_test)),
        "class_distribution": {
            "FREE": int((y_test == 0).sum()),
            "OCCUPIED": int((y_test == 1).sum()),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "condition_breakdown": condition_rows,
        "plots": {
            "confusion_matrix": str(cm_path),
            "metrics_summary": str(summary_path),
            "condition_breakdown": str(breakdown_path) if breakdown_path else None,
        },
    }

    metrics_path = eval_dir / "evaluation_metrics.json"
    save_json(results, metrics_path)
    logger.info(
        "Evaluation complete -> Accuracy=%.4f, Precision=%.4f, Recall=%.4f, F1=%.4f (saved to %s)",
        acc,
        prec,
        rec,
        f1,
        metrics_path,
    )
    return results
