"""Unit and integration tests for the Credit Scoring Model pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import generate_credit_dataset
from src.config import ALL_RAW_FEATURES, ENGINEERED_FEATURES, TARGET_COL
from src.features import CreditFeatureEngineer
from src.predict import (
    get_risk_tier,
    probability_to_credit_score,
    score_applicant,
    score_batch,
)


def test_dataset_generation_structure():
    df = generate_credit_dataset(n_samples=300, random_state=42)
    assert len(df) == 300
    for col in ALL_RAW_FEATURES + [TARGET_COL]:
        assert col in df.columns
    assert set(df[TARGET_COL].unique()).issubset({0, 1})
    # Reasonable class balance (neither degenerate 0% nor 100%)
    pos_rate = df[TARGET_COL].mean()
    assert 0.50 <= pos_rate <= 0.88


def test_feature_engineering_handles_nans():
    df = generate_credit_dataset(n_samples=100, random_state=7)
    X = df[ALL_RAW_FEATURES].copy()
    X.loc[0, "revolving_balance"] = np.nan
    X.loc[1, "savings_balance"] = np.nan

    fe = CreditFeatureEngineer().fit(X)
    transformed = fe.transform(X)

    for col in ENGINEERED_FEATURES:
        assert col in transformed.columns
        assert not transformed[col].isna().any(), f"Engineered column {col} contains NaN"


def test_score_mapping_monotonic():
    low = probability_to_credit_score(0.10)
    mid = probability_to_credit_score(0.50)
    high = probability_to_credit_score(0.95)
    assert 300 <= low < mid < high <= 850
    assert get_risk_tier(780) == "Excellent"
    assert get_risk_tier(520) == "Very Poor"


def test_trained_model_inference_and_batch():
    strong_profile = {
        "age": 40,
        "annual_income": 110000,
        "employment_length_years": 10.0,
        "home_ownership": "OWN",
        "education_level": "Master",
        "loan_purpose": "Home Improvement",
        "loan_amount": 12000,
        "loan_term_months": 36,
        "interest_rate": 7.5,
        "total_debt": 12000,
        "credit_limit": 50000,
        "revolving_balance": 4000,
        "credit_history_years": 14.0,
        "num_open_accounts": 6,
        "num_late_payments_2yr": 0,
        "num_credit_inquiries_6m": 0,
        "savings_balance": 45000,
        "has_prior_default": 0,
    }
    risky_profile = {
        "age": 24,
        "annual_income": 28000,
        "employment_length_years": 0.5,
        "home_ownership": "RENT",
        "education_level": "High School",
        "loan_purpose": "Business",
        "loan_amount": 20000,
        "loan_term_months": 60,
        "interest_rate": 26.5,
        "total_debt": 26000,
        "credit_limit": 6000,
        "revolving_balance": 5800,
        "credit_history_years": 1.5,
        "num_open_accounts": 3,
        "num_late_payments_2yr": 5,
        "num_credit_inquiries_6m": 6,
        "savings_balance": 200,
        "has_prior_default": 1,
    }

    strong_res = score_applicant(strong_profile)
    risky_res = score_applicant(risky_profile)

    assert strong_res["creditworthy_probability"] > risky_res["creditworthy_probability"]
    assert strong_res["credit_score"] > risky_res["credit_score"]
    assert strong_res["creditworthy"] is True
    assert risky_res["creditworthy"] is False

    batch_df = pd.DataFrame([strong_profile, risky_profile])
    scored = score_batch(batch_df)
    assert len(scored) == 2
    assert {"creditworthy_probability", "credit_score", "risk_tier", "prediction"}.issubset(scored.columns)
