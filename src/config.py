"""Central configuration and paths for the Credit Scoring Model project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_PATH = DATA_DIR / "credit_data.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_credit_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_COL = "creditworthy"

RAW_NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "total_debt",
    "credit_limit",
    "revolving_balance",
    "credit_history_years",
    "num_open_accounts",
    "num_late_payments_2yr",
    "num_credit_inquiries_6m",
    "savings_balance",
    "has_prior_default",
]

RAW_CATEGORICAL_FEATURES = [
    "home_ownership",
    "education_level",
    "loan_purpose",
]

ENGINEERED_FEATURES = [
    "debt_to_income_ratio",
    "credit_utilization_ratio",
    "loan_to_income_ratio",
    "monthly_loan_payment_est",
    "payment_to_monthly_income",
    "savings_to_debt_ratio",
    "delinquency_rate_per_account",
    "credit_history_to_age_ratio",
    "income_per_open_account",
    "financial_stress_index",
]

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
ALL_RAW_FEATURES = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

HOME_OWNERSHIP_OPTIONS = ["RENT", "MORTGAGE", "OWN", "OTHER"]
EDUCATION_OPTIONS = ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
LOAN_PURPOSE_OPTIONS = [
    "Debt Consolidation",
    "Home Improvement",
    "Business",
    "Education",
    "Medical",
    "Personal",
]
LOAN_TERM_OPTIONS = [12, 24, 36, 48, 60]
