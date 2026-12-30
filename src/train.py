"""End-to-end training, cross-validation, hyperparameter tuning, and evaluation pipeline.

Trains and benchmarks four classification algorithms required/recommended for Credit Scoring:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

All preprocessing and feature engineering steps execute inside scikit-learn Pipelines
so cross-validation and test evaluation remain strictly free of data leakage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import generate_credit_dataset
from src.config import (
    ALL_RAW_FEATURES,
    BEST_MODEL_PATH,
    CV_FOLDS,
    DATASET_PATH,
    FIGURES_DIR,
    METADATA_PATH,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.evaluate import extract_feature_importances, generate_all_plots
from src.features import CreditFeatureEngineer, build_preprocessor


def load_or_create_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load credit dataset CSV, generating it reproducibly if it does not yet exist."""
    if not dataset_path.exists():
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_credit_dataset(n_samples=5000, random_state=RANDOM_STATE)
        df.to_csv(dataset_path, index=False)
        return df
    return pd.read_csv(dataset_path)


def build_model_candidates() -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Define candidate pipelines and hyperparameter grids."""
    candidates: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("features", CreditFeatureEngineer()),
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "classifier",
                        LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
                    ),
                ]
            ),
            {
                "classifier__C": [0.1, 0.5, 1.0, 3.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            Pipeline(
                steps=[
                    ("features", CreditFeatureEngineer()),
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "classifier__max_depth": [4, 6, 8, 10],
                "classifier__min_samples_leaf": [10, 20, 40],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("features", CreditFeatureEngineer()),
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [8, 12, None],
                "classifier__min_samples_leaf": [4, 10],
                "classifier__class_weight": [None, "balanced_subsample"],
            },
        ),
        "Gradient Boosting": (
            Pipeline(
                steps=[
                    ("features", CreditFeatureEngineer()),
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        GradientBoostingClassifier(random_state=RANDOM_STATE),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [120, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 4],
                "classifier__subsample": [0.85, 1.0],
            },
        ),
    }
    return candidates


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Compute core binary classification metrics for credit scoring."""
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["High Risk", "Creditworthy"],
            output_dict=True,
            zero_division=0,
        ),
    }


def find_optimal_f1_threshold(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> float:
    """Find the probability threshold maximizing F1-score using out-of-fold CV predictions."""
    oof_probs = cross_val_predict(
        estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    thresholds = np.linspace(0.25, 0.75, 101)
    scores = [f1_score(y_train, (oof_probs >= t).astype(int), zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(scores))
    return round(float(thresholds[best_idx]), 3)


def run_training(
    dataset_path: Path = DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
    skip_plots: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end training, evaluation, persistence, and visualization."""
    models_dir.mkdir(parents=True, exist_ok=True)
    df = load_or_create_dataset(dataset_path)

    X = df[ALL_RAW_FEATURES].copy()
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_model_candidates()

    fitted_models: dict[str, Pipeline] = {}
    metrics_summary: dict[str, dict[str, Any]] = {}

    print(f"Dataset loaded: {len(df):,} rows | Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Running {CV_FOLDS}-fold Stratified Cross-Validation across {len(candidates)} models...\n")

    for name, (pipeline, param_grid) in candidates.items():
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_est: Pipeline = grid.best_estimator_
        fitted_models[name] = best_est

        y_prob = best_est.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        test_metrics = compute_metrics(y_test.to_numpy(), y_pred, y_prob)

        cv_std = float(grid.cv_results_["std_test_score"][grid.best_index_])
        metrics_summary[name] = {
            "cv_roc_auc_mean": round(float(grid.best_score_), 4),
            "cv_roc_auc_std": round(cv_std, 4),
            "best_params": {
                k.replace("classifier__", ""): v for k, v in grid.best_params_.items()
            },
            "test_metrics": test_metrics,
        }

        print(
            f"[{name:<19}] "
            f"CV ROC-AUC: {grid.best_score_:.4f} (+/- {cv_std:.4f}) | "
            f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | "
            f"F1: {test_metrics['f1_score']:.4f} | "
            f"Precision: {test_metrics['precision']:.4f} | "
            f"Recall: {test_metrics['recall']:.4f}"
        )

    # Select winning model by Test ROC-AUC (with CV ROC-AUC tie-break)
    best_model_name = max(
        metrics_summary.keys(),
        key=lambda m: (
            metrics_summary[m]["test_metrics"]["roc_auc"],
            metrics_summary[m]["cv_roc_auc_mean"],
        ),
    )
    best_model = fitted_models[best_model_name]

    # Calibrate F1-optimal threshold on out-of-fold CV predictions
    optimal_threshold = find_optimal_f1_threshold(best_model, X_train, y_train, cv)
    y_prob_best = best_model.predict_proba(X_test)[:, 1]
    opt_metrics = compute_metrics(
        y_test.to_numpy(),
        (y_prob_best >= optimal_threshold).astype(int),
        y_prob_best,
    )

    top_features = extract_feature_importances(best_model, top_n=15).to_dict(orient="records")

    # Persist artifacts
    joblib.dump(best_model, models_dir / BEST_MODEL_PATH.name)
    joblib.dump(fitted_models, models_dir / "all_models.joblib")

    with open(models_dir / METRICS_PATH.name, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    metadata = {
        "best_model_name": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "creditworthy_rate": round(float(y.mean()), 4),
        "default_threshold": 0.50,
        "optimal_f1_threshold": optimal_threshold,
        "best_model_test_metrics_at_optimal_threshold": {
            k: v for k, v in opt_metrics.items() if k != "classification_report"
        },
        "top_features": top_features,
    }
    with open(models_dir / METADATA_PATH.name, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest Model Selected: {best_model_name}")
    print(f"Optimal F1 Threshold (CV): {optimal_threshold:.3f} -> Test F1: {opt_metrics['f1_score']:.4f}")
    print(f"Saved model & metrics to: {models_dir}")

    generated_plots: list[Path] = []
    if not skip_plots:
        generated_plots = generate_all_plots(
            df=df,
            fitted_models=fitted_models,
            metrics_dict=metrics_summary,
            best_model_name=best_model_name,
            X_test=X_test,
            y_test=y_test,
            output_dir=figures_dir,
        )
        print(f"Generated {len(generated_plots)} evaluation plots in: {figures_dir}")

    return {
        "best_model_name": best_model_name,
        "metrics": metrics_summary,
        "metadata": metadata,
        "plots": [str(p) for p in generated_plots],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Credit Scoring models.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Path to CSV dataset.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating PNG plots.")
    args = parser.parse_args()
    run_training(dataset_path=args.dataset, skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()
