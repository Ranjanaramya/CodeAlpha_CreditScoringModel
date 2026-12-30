"""Evaluation plots and EDA visualization suite for the Credit Scoring Model."""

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
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR, TARGET_COL
from src.features import CreditFeatureEngineer

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {
    "Logistic Regression": "#2563EB",
    "Decision Tree": "#F59E0B",
    "Random Forest": "#10B981",
    "Gradient Boosting": "#8B5CF6",
}


def extract_feature_importances(pipeline: Any, top_n: int = 15) -> pd.DataFrame:
    """Extract top feature importances (or absolute standardized coefficients) from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
        metric_label = "Feature Importance"
    elif hasattr(classifier, "coef_"):
        importances = np.abs(np.asarray(classifier.coef_, dtype=float).ravel())
        metric_label = "|Standardized Coefficient|"
    else:
        return pd.DataFrame(columns=["feature", "importance", "metric"])

    imp_df = (
        pd.DataFrame(
            {
                "feature": clean_names,
                "importance": importances,
                "metric": metric_label,
            }
        )
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return imp_df


def plot_eda_overview(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path:
    """Plot a 2x2 EDA summary of target balance and key financial drivers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fe = CreditFeatureEngineer().fit(df)
    enriched = fe.transform(df)
    enriched["Status"] = enriched[TARGET_COL].map({1: "Creditworthy", 0: "High Risk"})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle("Exploratory Data Analysis — Financial Risk Drivers", fontsize=15, fontweight="bold", y=0.98)

    # 1. Target balance
    counts = enriched["Status"].value_counts()
    bars = axes[0, 0].bar(
        counts.index,
        counts.values,
        color=["#10B981", "#EF4444"],
        width=0.55,
        edgecolor="#1F2937",
        linewidth=0.8,
    )
    axes[0, 0].set_title("Target Class Distribution", fontweight="bold")
    axes[0, 0].set_ylabel("Number of Applicants")
    for bar in bars:
        h = bar.get_height()
        pct = h / len(enriched) * 100
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            h + len(enriched) * 0.015,
            f"{int(h):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0, 0].set_ylim(0, counts.max() * 1.2)

    # 2. Debt-to-Income Ratio by class
    sns.kdeplot(
        data=enriched,
        x="debt_to_income_ratio",
        hue="Status",
        fill=True,
        common_norm=False,
        palette={"Creditworthy": "#10B981", "High Risk": "#EF4444"},
        alpha=0.35,
        linewidth=2,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Debt-to-Income Ratio Distribution", fontweight="bold")
    axes[0, 1].set_xlabel("Debt-to-Income Ratio (DTI)")
    axes[0, 1].set_xlim(0, 1.5)

    # 3. Credit Utilization Ratio by class
    sns.kdeplot(
        data=enriched,
        x="credit_utilization_ratio",
        hue="Status",
        fill=True,
        common_norm=False,
        palette={"Creditworthy": "#10B981", "High Risk": "#EF4444"},
        alpha=0.35,
        linewidth=2,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Credit Utilization Ratio Distribution", fontweight="bold")
    axes[1, 0].set_xlabel("Credit Utilization Ratio")
    axes[1, 0].set_xlim(0, 1.2)

    # 4. Default rate by late payment count
    late_binned = enriched["num_late_payments_2yr"].clip(upper=5)
    risk_by_late = (
        enriched.assign(late_bucket=late_binned)
        .groupby("late_bucket")[TARGET_COL]
        .apply(lambda s: (1.0 - s.mean()) * 100)
        .reset_index(name="high_risk_pct")
    )
    labels = [str(int(v)) if v < 5 else "5+" for v in risk_by_late["late_bucket"]]
    axes[1, 1].bar(labels, risk_by_late["high_risk_pct"], color="#EF4444", alpha=0.85, edgecolor="#1F2937")
    axes[1, 1].set_title("High-Risk Rate by Late Payments (Past 2 Years)", fontweight="bold")
    axes[1, 1].set_xlabel("Number of Late Payments (2 yr)")
    axes[1, 1].set_ylabel("High-Risk Rate (%)")
    axes[1, 1].set_ylim(0, 100)
    for idx, val in enumerate(risk_by_late["high_risk_pct"]):
        axes[1, 1].text(idx, val + 2.0, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "01_eda_overview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path:
    """Plot correlation heatmap of top numeric & engineered features with creditworthiness."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fe = CreditFeatureEngineer().fit(df)
    enriched = fe.transform(df)
    numeric_df = enriched.select_dtypes(include=[np.number])

    # Select top 14 features most correlated with target (plus target itself)
    corr_with_target = numeric_df.corr()[TARGET_COL].abs().sort_values(ascending=False)
    top_cols = corr_with_target.head(15).index.tolist()
    corr_matrix = numeric_df[top_cols].corr()

    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix — Top Financial Features & Creditworthiness", fontsize=13, fontweight="bold", pad=14)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()

    out_path = output_dir / "02_correlation_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(metrics_dict: dict[str, dict[str, Any]], output_dir: Path = FIGURES_DIR) -> Path:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1-Score, and ROC-AUC."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_names = list(metrics_dict.keys())

    x = np.arange(len(metric_labels))
    width = 0.8 / max(len(model_names), 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(model_names):
        vals = [metrics_dict[name]["test_metrics"][k] for k in metric_keys]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=name,
            color=PALETTE.get(name, f"C{i}"),
            edgecolor="#1F2937",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("Model Performance Comparison on Held-Out Test Set", fontsize=14, fontweight="bold", pad=12)
    ax.legend(frameon=True, loc="lower right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    out_path = output_dir / "03_model_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(
    fitted_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot side-by-side ROC and Precision-Recall curves for all evaluated models."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    for name, model in fitted_models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_val = roc_auc_score(y_test, y_prob)

        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)

        color = PALETTE.get(name, None)
        ax_roc.plot(fpr, tpr, lw=2.3, color=color, label=f"{name} (AUC = {roc_val:.3f})")
        ax_pr.plot(recall, precision, lw=2.3, color=color, label=f"{name} (AP = {ap_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", lw=1.2, label="Random Baseline")
    ax_roc.set_title("ROC Curves (Receiver Operating Characteristic)", fontsize=12.5, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate", fontsize=11)
    ax_roc.legend(loc="lower right", frameon=True)
    ax_roc.grid(True, linestyle="--", alpha=0.45)

    baseline = float(np.mean(y_test))
    ax_pr.axhline(baseline, linestyle="--", color="#6B7280", lw=1.2, label=f"No-Skill Baseline ({baseline:.2f})")
    ax_pr.set_title("Precision-Recall Curves", fontsize=12.5, fontweight="bold")
    ax_pr.set_xlabel("Recall", fontsize=11)
    ax_pr.set_ylabel("Precision", fontsize=11)
    ax_pr.set_ylim(0.5, 1.02)
    ax_pr.legend(loc="lower left", frameon=True)
    ax_pr.grid(True, linestyle="--", alpha=0.45)

    plt.tight_layout()
    out_path = output_dir / "04_roc_pr_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrices(
    fitted_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot confusion matrices for all models in a 2x2 grid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n_models = len(fitted_models)
    cols = 2
    rows = int(np.ceil(n_models / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 4.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    fig.suptitle("Confusion Matrices — Test Set Evaluation", fontsize=14, fontweight="bold", y=0.99)

    for idx, (name, model) in enumerate(fitted_models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        cm_pct = cm / cm.sum() * 100
        annot = np.array(
            [[f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)" for c in range(2)] for r in range(2)]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["High Risk (0)", "Creditworthy (1)"],
            yticklabels=["High Risk (0)", "Creditworthy (1)"],
            ax=axes_flat[idx],
            annot_kws={"size": 10.5, "fontweight": "bold"},
            linewidths=1,
            linecolor="white",
        )
        axes_flat[idx].set_title(name, fontsize=12, fontweight="bold")
        axes_flat[idx].set_xlabel("Predicted Label")
        axes_flat[idx].set_ylabel("True Label")

    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = output_dir / "05_confusion_matrices.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_importance(
    best_model_name: str,
    best_model: Any,
    output_dir: Path = FIGURES_DIR,
    top_n: int = 15,
) -> Path:
    """Plot horizontal bar chart of top features for the winning model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    imp_df = extract_feature_importances(best_model, top_n=top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(imp_df)))
    bars = ax.barh(imp_df["feature"], imp_df["importance"], color=colors, edgecolor="#1F2937", linewidth=0.5)

    metric_label = imp_df["metric"].iloc[0] if len(imp_df) > 0 else "Importance"
    ax.set_xlabel(metric_label, fontsize=11, fontweight="bold")
    ax.set_title(f"Top {top_n} Most Influential Features — {best_model_name}", fontsize=13, fontweight="bold", pad=12)

    max_val = imp_df["importance"].max() if len(imp_df) else 1.0
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.8)

    ax.set_xlim(0, max_val * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    plt.tight_layout()

    out_path = output_dir / "06_feature_importance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(
    df: pd.DataFrame,
    fitted_models: dict[str, Any],
    metrics_dict: dict[str, dict[str, Any]],
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save the full visual evaluation report."""
    return [
        plot_eda_overview(df, output_dir),
        plot_correlation_heatmap(df, output_dir),
        plot_model_comparison(metrics_dict, output_dir),
        plot_roc_and_pr_curves(fitted_models, X_test, y_test, output_dir),
        plot_confusion_matrices(fitted_models, X_test, y_test, output_dir),
        plot_feature_importance(best_model_name, fitted_models[best_model_name], output_dir),
    ]
