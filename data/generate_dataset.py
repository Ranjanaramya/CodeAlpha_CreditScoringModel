"""Generate a realistic, reproducible consumer credit dataset for credit scoring.

The dataset models real-world credit bureau and loan application attributes
(income, debt balances, credit utilization, payment history, prior defaults,
loan details, and financial stability indicators) with realistic correlations,
non-linear risk effects, moderate class imbalance (~72% creditworthy / ~28% high risk),
and realistic missing values (~2-3%) to exercise end-to-end preprocessing pipelines.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_PATH,
    EDUCATION_OPTIONS,
    HOME_OWNERSHIP_OPTIONS,
    LOAN_PURPOSE_OPTIONS,
    LOAN_TERM_OPTIONS,
    RANDOM_STATE,
    TARGET_COL,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_credit_dataset(
    n_samples: int = 5000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create a realistic synthetic consumer creditworthiness dataset."""
    rng = np.random.default_rng(random_state)

    # Applicant demographics & stability
    age = np.clip(rng.normal(loc=39.0, scale=11.5, size=n_samples), 21, 74).round().astype(int)

    max_emp = np.maximum(age - 19, 1)
    emp_raw = rng.gamma(shape=2.2, scale=3.2, size=n_samples)
    employment_length_years = np.minimum(emp_raw, max_emp).round(1)

    education_level = rng.choice(
        EDUCATION_OPTIONS,
        size=n_samples,
        p=[0.24, 0.16, 0.37, 0.18, 0.05],
    )
    edu_income_boost = np.select(
        [
            education_level == "High School",
            education_level == "Associate",
            education_level == "Bachelor",
            education_level == "Master",
            education_level == "Doctorate",
        ],
        [0.80, 0.92, 1.08, 1.25, 1.38],
        default=1.0,
    )

    # Annual income (USD): log-normal scaled by age, experience, and education
    base_income = rng.lognormal(mean=10.85, sigma=0.48, size=n_samples)
    age_factor = 1.0 + 0.012 * np.clip(age - 25, 0, 30)
    annual_income = np.clip(base_income * edu_income_boost * age_factor, 18000, 260000).round(-2)

    # Home ownership correlated with age & income
    home_probs = np.column_stack([
        np.clip(0.55 - 0.008 * (age - 21), 0.12, 0.60),  # RENT
        np.clip(0.28 + 0.005 * (age - 21), 0.20, 0.52),  # MORTGAGE
        np.clip(0.10 + 0.004 * (age - 21), 0.08, 0.32),  # OWN
        np.full(n_samples, 0.04),                        # OTHER
    ])
    home_probs = home_probs / home_probs.sum(axis=1, keepdims=True)
    home_ownership = np.array(
        [rng.choice(HOME_OWNERSHIP_OPTIONS, p=p) for p in home_probs]
    )

    # Credit history & accounts
    max_credit_hist = np.maximum(age - 18, 1)
    credit_history_years = np.clip(
        rng.beta(a=2.3, b=2.5, size=n_samples) * max_credit_hist,
        0.5,
        max_credit_hist,
    ).round(1)

    num_open_accounts = np.clip(
        rng.poisson(lam=4.0 + 0.18 * credit_history_years),
        1,
        22,
    ).astype(int)

    # Credit limits & revolving balances
    credit_limit = np.clip(
        annual_income * rng.uniform(0.15, 0.65, size=n_samples) * (1 + 0.02 * credit_history_years),
        1500,
        150000,
    ).round(-1)

    # Latent financial discipline factor (unobserved directly, drives correlated behaviors)
    discipline = rng.normal(loc=0.0, scale=1.0, size=n_samples)

    utilization_latent = np.clip(
        rng.beta(a=2.0, b=3.6, size=n_samples) - 0.14 * discipline,
        0.01,
        1.15,
    )
    revolving_balance = np.clip(credit_limit * utilization_latent, 0, credit_limit * 1.15).round(2)

    # Total existing debt (mortgages/auto/student/revolving)
    mortgage_debt = np.where(
        home_ownership == "MORTGAGE",
        rng.uniform(0.4, 1.8, size=n_samples) * annual_income * 0.25,
        0.0,
    )
    other_debt = annual_income * np.clip(
        rng.beta(a=1.8, b=4.5, size=n_samples) - 0.06 * discipline,
        0.0,
        0.85,
    )
    total_debt = np.clip(revolving_balance + other_debt + mortgage_debt * 0.35, 0, 220000).round(2)

    # Savings balance
    savings_ratio = np.clip(
        rng.lognormal(mean=-2.1 + 0.45 * discipline, sigma=0.85, size=n_samples),
        0.0,
        1.6,
    )
    savings_balance = np.clip(annual_income * savings_ratio, 0, 180000).round(2)

    # Payment history & inquiries
    late_rate = np.clip(np.exp(-0.45 - 0.95 * discipline), 0.05, 6.0)
    num_late_payments_2yr = np.clip(rng.poisson(lam=late_rate), 0, 9).astype(int)

    inq_rate = np.clip(np.exp(0.15 - 0.45 * discipline), 0.15, 5.0)
    num_credit_inquiries_6m = np.clip(rng.poisson(lam=inq_rate), 0, 8).astype(int)

    prior_default_prob = _sigmoid(-2.45 - 1.15 * discipline + 0.38 * num_late_payments_2yr)
    has_prior_default = (rng.random(size=n_samples) < prior_default_prob).astype(int)

    # Loan application details
    loan_purpose = rng.choice(
        LOAN_PURPOSE_OPTIONS,
        size=n_samples,
        p=[0.34, 0.18, 0.13, 0.11, 0.09, 0.15],
    )
    loan_term_months = rng.choice(LOAN_TERM_OPTIONS, size=n_samples, p=[0.08, 0.16, 0.38, 0.16, 0.22])
    loan_amount = np.clip(
        annual_income * rng.uniform(0.06, 0.48, size=n_samples),
        1000,
        60000,
    ).round(-2)

    # Interest rate reflects observed risk profile + market noise
    dti_true = total_debt / (annual_income + 1.0)
    util_true = revolving_balance / (credit_limit + 1.0)
    lti_true = loan_amount / (annual_income + 1.0)

    interest_rate = np.clip(
        7.5
        + 6.2 * util_true
        + 3.5 * dti_true
        + 1.35 * num_late_payments_2yr
        + 3.4 * has_prior_default
        + 0.45 * num_credit_inquiries_6m
        - 0.10 * credit_history_years
        + rng.normal(0, 1.8, size=n_samples),
        5.5,
        29.5,
    ).round(2)

    # Non-linear ground-truth creditworthiness log-odds
    purpose_risk = np.select(
        [
            loan_purpose == "Business",
            loan_purpose == "Medical",
            loan_purpose == "Debt Consolidation",
            loan_purpose == "Home Improvement",
            loan_purpose == "Education",
        ],
        [-0.38, -0.25, -0.05, 0.22, 0.10],
        default=0.0,
    )
    home_bonus = np.select(
        [
            home_ownership == "OWN",
            home_ownership == "MORTGAGE",
            home_ownership == "RENT",
        ],
        [0.35, 0.22, -0.15],
        default=-0.20,
    )

    # Non-linear threshold penalties (realistic interactions for tree models & logistic regression)
    high_util_penalty = np.where(util_true > 0.75, -1.05 * (util_true - 0.75) * 4.0, 0.0)
    high_dti_penalty = np.where(dti_true > 0.55, -1.25 * (dti_true - 0.55) * 3.0, 0.0)
    double_stress_penalty = np.where((util_true > 0.65) & (num_late_payments_2yr >= 2), -0.95, 0.0)
    savings_buffer = np.log1p(savings_balance / (total_debt + 1000.0))

    log_odds = (
        3.35
        - 2.15 * dti_true
        - 2.05 * util_true
        - 1.65 * lti_true
        - 0.62 * num_late_payments_2yr
        - 1.35 * has_prior_default
        - 0.22 * num_credit_inquiries_6m
        - 0.055 * (interest_rate - 12.0)
        + 0.045 * np.minimum(credit_history_years, 20.0)
        + 0.035 * np.minimum(employment_length_years, 15.0)
        + 0.55 * savings_buffer
        + 0.28 * np.log1p(annual_income / 50000.0)
        + home_bonus
        + purpose_risk
        + high_util_penalty
        + high_dti_penalty
        + double_stress_penalty
        + rng.normal(0.0, 0.95, size=n_samples)
    )

    creditworthy_prob = _sigmoid(log_odds)
    creditworthy = (rng.random(size=n_samples) < creditworthy_prob).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "employment_length_years": employment_length_years,
            "home_ownership": home_ownership,
            "education_level": education_level,
            "loan_purpose": loan_purpose,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "interest_rate": interest_rate,
            "total_debt": total_debt,
            "credit_limit": credit_limit,
            "revolving_balance": revolving_balance,
            "credit_history_years": credit_history_years,
            "num_open_accounts": num_open_accounts,
            "num_late_payments_2yr": num_late_payments_2yr,
            "num_credit_inquiries_6m": num_credit_inquiries_6m,
            "savings_balance": savings_balance,
            "has_prior_default": has_prior_default,
            TARGET_COL: creditworthy,
        }
    )

    # Inject realistic missing values (~2-3%) in selected financial history columns
    missing_specs = {
        "employment_length_years": 0.030,
        "savings_balance": 0.025,
        "revolving_balance": 0.020,
        "credit_history_years": 0.015,
    }
    for col, frac in missing_specs.items():
        mask = rng.random(size=n_samples) < frac
        df.loc[mask, col] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate consumer credit scoring dataset.")
    parser.add_argument("--samples", type=int, default=5000, help="Number of applicant rows.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    parser.add_argument("--output", type=Path, default=DATASET_PATH, help="Output CSV path.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_credit_dataset(n_samples=args.samples, random_state=args.seed)
    df.to_csv(args.output, index=False)

    pos_rate = df[TARGET_COL].mean() * 100
    print(f"Saved dataset to {args.output} ({len(df):,} rows, {df.shape[1]} columns)")
    print(f"Target distribution -> Creditworthy (1): {pos_rate:.2f}% | High Risk (0): {100 - pos_rate:.2f}%")
    print(f"Total missing cells: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
