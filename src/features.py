"""Domain-specific feature engineering for credit scoring.

Implements a leak-free scikit-learn compatible transformer (`CreditFeatureEngineer`)
that derives financial ratios and risk indicators inside the modeling pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ALL_NUMERIC_FEATURES, RAW_CATEGORICAL_FEATURES


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create engineered financial history features from raw applicant records."""

    def fit(self, X: pd.DataFrame, y=None) -> "CreditFeatureEngineer":
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        # Learn training medians for safe ratio computation when raw fields are NaN
        self._medians_ = {
            col: float(df[col].median())
            for col in [
                "annual_income",
                "total_debt",
                "credit_limit",
                "revolving_balance",
                "savings_balance",
                "credit_history_years",
                "loan_amount",
                "interest_rate",
                "loan_term_months",
                "age",
                "num_open_accounts",
                "num_late_payments_2yr",
            ]
            if col in df.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        def _safe_col(name: str) -> pd.Series:
            return pd.to_numeric(df[name], errors="coerce").fillna(self._medians_.get(name, 0.0))

        annual_income = _safe_col("annual_income").clip(lower=1.0)
        total_debt = _safe_col("total_debt").clip(lower=0.0)
        credit_limit = _safe_col("credit_limit").clip(lower=1.0)
        revolving_balance = _safe_col("revolving_balance").clip(lower=0.0)
        savings_balance = _safe_col("savings_balance").clip(lower=0.0)
        loan_amount = _safe_col("loan_amount").clip(lower=0.0)
        interest_rate = _safe_col("interest_rate").clip(lower=0.0)
        loan_term_months = _safe_col("loan_term_months").clip(lower=1.0)
        age = _safe_col("age").clip(lower=18.0)
        credit_history_years = _safe_col("credit_history_years").clip(lower=0.0)
        num_open_accounts = _safe_col("num_open_accounts").clip(lower=0.0)
        num_late_payments = _safe_col("num_late_payments_2yr").clip(lower=0.0)

        # 1. Debt-to-Income ratio (DTI)
        dti = total_debt / annual_income
        df["debt_to_income_ratio"] = dti.clip(0.0, 5.0)

        # 2. Credit Utilization ratio
        util = revolving_balance / credit_limit
        df["credit_utilization_ratio"] = util.clip(0.0, 1.5)

        # 3. Loan-to-Income ratio (LTI)
        lti = loan_amount / annual_income
        df["loan_to_income_ratio"] = lti.clip(0.0, 3.0)

        # 4. Estimated monthly loan payment (standard amortization formula)
        monthly_rate = (interest_rate / 100.0) / 12.0
        n_months = loan_term_months
        monthly_payment = np.where(
            monthly_rate > 0,
            loan_amount * (monthly_rate * (1.0 + monthly_rate) ** n_months)
            / (((1.0 + monthly_rate) ** n_months) - 1.0),
            loan_amount / n_months,
        )
        df["monthly_loan_payment_est"] = np.round(monthly_payment, 2)

        # 5. Monthly loan payment to monthly gross income ratio
        monthly_income = annual_income / 12.0
        df["payment_to_monthly_income"] = (monthly_payment / monthly_income).clip(0.0, 2.0)

        # 6. Savings buffer relative to total debt
        df["savings_to_debt_ratio"] = (savings_balance / (total_debt + 1000.0)).clip(0.0, 10.0)

        # 7. Delinquency intensity per open credit account
        df["delinquency_rate_per_account"] = num_late_payments / (num_open_accounts + 1.0)

        # 8. Credit history maturity relative to adult years
        df["credit_history_to_age_ratio"] = (credit_history_years / np.maximum(age - 17.0, 1.0)).clip(0.0, 1.0)

        # 9. Income capacity per open account
        df["income_per_open_account"] = annual_income / (num_open_accounts + 1.0)

        # 10. Composite financial stress index
        df["financial_stress_index"] = (
            0.35 * df["debt_to_income_ratio"]
            + 0.35 * df["credit_utilization_ratio"]
            + 0.30 * (num_late_payments / 5.0)
        )

        return df


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical credit features."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, RAW_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
