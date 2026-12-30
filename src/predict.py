"""Inference helper for single-applicant and batch credit scoring."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_RAW_FEATURES, BEST_MODEL_PATH, METADATA_PATH


def load_artifacts(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the saved best sklearn pipeline and model metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )
    model = joblib.load(model_path)
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return model, metadata


def probability_to_credit_score(prob_creditworthy: float) -> int:
    """Map creditworthy probability [0, 1] monotonically to a FICO-like 300-850 score."""
    p = float(np.clip(prob_creditworthy, 0.005, 0.995))
    log_odds = np.log(p / (1.0 - p))
    # Center around 640 at p=0.50; span roughly 300 to 850 across realistic probabilities
    score = 640.0 + 48.0 * log_odds
    return int(np.clip(round(score), 300, 850))


def get_risk_tier(credit_score: int) -> str:
    """Categorize a 300-850 credit score into standard lending risk tiers."""
    if credit_score >= 760:
        return "Excellent"
    if credit_score >= 700:
        return "Good"
    if credit_score >= 640:
        return "Fair"
    if credit_score >= 580:
        return "Poor"
    return "Very Poor"


def _build_key_factors(enriched_row: pd.Series) -> dict[str, list[str]]:
    """Generate transparent, rule-backed strength and risk explanations for an applicant."""
    strengths: list[str] = []
    risks: list[str] = []

    dti = float(enriched_row["debt_to_income_ratio"])
    util = float(enriched_row["credit_utilization_ratio"])
    late = int(enriched_row["num_late_payments_2yr"])
    prior_default = int(enriched_row["has_prior_default"])
    savings_ratio = float(enriched_row["savings_to_debt_ratio"])
    hist_years = float(enriched_row["credit_history_years"])
    inquiries = int(enriched_row["num_credit_inquiries_6m"])

    if dti <= 0.30:
        strengths.append(f"Healthy Debt-to-Income ratio ({dti * 100:.1f}%)")
    elif dti >= 0.50:
        risks.append(f"Elevated Debt-to-Income ratio ({dti * 100:.1f}%)")

    if util <= 0.30:
        strengths.append(f"Low revolving credit utilization ({util * 100:.1f}%)")
    elif util >= 0.70:
        risks.append(f"High credit utilization ({util * 100:.1f}%)")

    if late == 0:
        strengths.append("Clean 2-year payment history (0 late payments)")
    elif late >= 2:
        risks.append(f"Recent payment delinquencies ({late} late payments in 2 years)")

    if prior_default == 1:
        risks.append("Prior credit default recorded on file")

    if savings_ratio >= 0.50:
        strengths.append("Strong liquid savings buffer relative to debt")
    elif savings_ratio < 0.10:
        risks.append("Low liquid savings cushion relative to existing debt")

    if hist_years >= 8:
        strengths.append(f"Established credit history ({hist_years:.1f} years)")
    elif hist_years < 2:
        risks.append(f"Short credit history ({hist_years:.1f} years)")

    if inquiries >= 4:
        risks.append(f"Frequent recent credit inquiries ({inquiries} in 6 months)")

    return {"strengths": strengths, "risk_flags": risks}


def score_applicant(
    applicant: dict[str, Any],
    model: Any | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score a single applicant dictionary and return prediction, score, and risk breakdown."""
    if model is None:
        model, metadata = load_artifacts()
        if threshold is None:
            threshold = float(metadata.get("default_threshold", 0.50))
    elif threshold is None:
        threshold = 0.50

    input_df = pd.DataFrame([applicant])[ALL_RAW_FEATURES]
    prob_good = float(model.predict_proba(input_df)[0, 1])
    is_creditworthy = bool(prob_good >= threshold)
    credit_score = probability_to_credit_score(prob_good)
    risk_tier = get_risk_tier(credit_score)

    enriched = model.named_steps["features"].transform(input_df).iloc[0]
    factors = _build_key_factors(enriched)

    return {
        "creditworthy": is_creditworthy,
        "decision": "Approved (Creditworthy)" if is_creditworthy else "High Risk (Manual Review / Decline)",
        "creditworthy_probability": round(prob_good, 4),
        "default_probability": round(1.0 - prob_good, 4),
        "credit_score": credit_score,
        "risk_tier": risk_tier,
        "threshold_used": threshold,
        "engineered_metrics": {
            "debt_to_income_pct": round(float(enriched["debt_to_income_ratio"]) * 100, 1),
            "credit_utilization_pct": round(float(enriched["credit_utilization_ratio"]) * 100, 1),
            "loan_to_income_pct": round(float(enriched["loan_to_income_ratio"]) * 100, 1),
            "monthly_loan_payment_est": round(float(enriched["monthly_loan_payment_est"]), 2),
            "payment_to_monthly_income_pct": round(float(enriched["payment_to_monthly_income"]) * 100, 1),
            "financial_stress_index": round(float(enriched["financial_stress_index"]), 3),
        },
        "key_factors": factors,
    }


def score_batch(
    df: pd.DataFrame,
    model: Any | None = None,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Score a DataFrame of applicants and append probability, score, tier, and decision columns."""
    if model is None:
        model, _ = load_artifacts()

    missing_cols = [c for c in ALL_RAW_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input CSV is missing required columns: {missing_cols}")

    probs = model.predict_proba(df[ALL_RAW_FEATURES])[:, 1]
    scores = [probability_to_credit_score(p) for p in probs]
    tiers = [get_risk_tier(s) for s in scores]
    decisions = ["Creditworthy" if p >= threshold else "High Risk" for p in probs]

    result = df.copy()
    result["creditworthy_probability"] = np.round(probs, 4)
    result["credit_score"] = scores
    result["risk_tier"] = tiers
    result["prediction"] = decisions
    return result


if __name__ == "__main__":
    sample_profiles = {
        "Strong Applicant": {
            "age": 38,
            "annual_income": 95000,
            "employment_length_years": 9.0,
            "home_ownership": "MORTGAGE",
            "education_level": "Bachelor",
            "loan_purpose": "Home Improvement",
            "loan_amount": 14000,
            "loan_term_months": 36,
            "interest_rate": 8.5,
            "total_debt": 18000,
            "credit_limit": 45000,
            "revolving_balance": 6500,
            "credit_history_years": 12.0,
            "num_open_accounts": 7,
            "num_late_payments_2yr": 0,
            "num_credit_inquiries_6m": 1,
            "savings_balance": 32000,
            "has_prior_default": 0,
        },
        "High-Risk Applicant": {
            "age": 26,
            "annual_income": 34000,
            "employment_length_years": 1.0,
            "home_ownership": "RENT",
            "education_level": "High School",
            "loan_purpose": "Business",
            "loan_amount": 18000,
            "loan_term_months": 60,
            "interest_rate": 24.0,
            "total_debt": 28000,
            "credit_limit": 8000,
            "revolving_balance": 7400,
            "credit_history_years": 2.0,
            "num_open_accounts": 4,
            "num_late_payments_2yr": 4,
            "num_credit_inquiries_6m": 5,
            "savings_balance": 450,
            "has_prior_default": 1,
        },
    }

    for label, profile in sample_profiles.items():
        res = score_applicant(profile)
        print(f"\n=== {label} ===")
        print(json.dumps(res, indent=2))
