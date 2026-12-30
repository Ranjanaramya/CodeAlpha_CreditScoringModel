"""Interactive Streamlit Demo App for CodeAlpha Task 1: Credit Scoring Model.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_RAW_FEATURES,
    DATASET_PATH,
    EDUCATION_OPTIONS,
    FIGURES_DIR,
    HOME_OWNERSHIP_OPTIONS,
    LOAN_PURPOSE_OPTIONS,
    LOAN_TERM_OPTIONS,
    METADATA_PATH,
    METRICS_PATH,
)
from src.predict import load_artifacts, score_applicant, score_batch

st.set_page_config(
    page_title="Credit Scoring Model — CodeAlpha",
    page_icon="💳",
    layout="wide",
)

PRESETS = {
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
    "Borderline Applicant": {
        "age": 31,
        "annual_income": 54000,
        "employment_length_years": 3.5,
        "home_ownership": "RENT",
        "education_level": "Associate",
        "loan_purpose": "Debt Consolidation",
        "loan_amount": 15000,
        "loan_term_months": 48,
        "interest_rate": 16.5,
        "total_debt": 24000,
        "credit_limit": 16000,
        "revolving_balance": 9800,
        "credit_history_years": 5.0,
        "num_open_accounts": 5,
        "num_late_payments_2yr": 2,
        "num_credit_inquiries_6m": 3,
        "savings_balance": 3200,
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


@st.cache_resource
def get_model_and_metadata():
    return load_artifacts()


@st.cache_data
def get_metrics():
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.title("💳 Credit Scoring Model — Creditworthiness Predictor")
    st.caption(
        "CodeAlpha Machine Learning Internship (Task 1) • End-to-End Feature Engineering, "
        "Multi-Model Comparison & Real-Time Risk Assessment"
    )

    try:
        model, metadata = get_model_and_metadata()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    metrics_dict = get_metrics()

    with st.sidebar:
        st.header("Model Info")
        st.write(f"**Active Model:** {metadata.get('best_model_name', 'N/A')}")
        st.write(f"**Training Samples:** {metadata.get('train_rows', 0):,}")
        st.write(f"**Test Samples:** {metadata.get('test_rows', 0):,}")
        default_thresh = float(metadata.get("default_threshold", 0.50))
        opt_thresh = float(metadata.get("optimal_f1_threshold", 0.50))
        threshold = st.slider(
            "Approval Decision Threshold",
            min_value=0.20,
            max_value=0.85,
            value=default_thresh,
            step=0.01,
            help=f"Default: 0.50 | CV F1-Optimal Threshold: {opt_thresh:.2f}",
        )
        st.divider()
        st.markdown(
            "**Quick Demo Presets**\n\nLoad a sample profile in the first tab to see how "
            "financial indicators drive the predicted credit score."
        )

    tab_single, tab_dashboard, tab_batch = st.tabs(
        ["🔍 Single Applicant Scorer", "📊 Model Benchmark Dashboard", "📁 Batch CSV Scoring"]
    )

    # ------------------------------------------------------------------ #
    # TAB 1: Single Applicant Scorer
    # ------------------------------------------------------------------ #
    with tab_single:
        preset_choice = st.radio(
            "Load Sample Applicant Profile:",
            options=list(PRESETS.keys()),
            horizontal=True,
        )
        defaults = PRESETS[preset_choice]

        with st.form("applicant_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Profile & Income")
                age = st.number_input("Age (years)", 21, 75, int(defaults["age"]))
                annual_income = st.number_input(
                    "Annual Income ($)", 10000, 500000, int(defaults["annual_income"]), step=1000
                )
                employment_length_years = st.number_input(
                    "Employment Length (years)", 0.0, 45.0, float(defaults["employment_length_years"]), step=0.5
                )
                home_ownership = st.selectbox(
                    "Home Ownership",
                    HOME_OWNERSHIP_OPTIONS,
                    index=HOME_OWNERSHIP_OPTIONS.index(defaults["home_ownership"]),
                )
                education_level = st.selectbox(
                    "Education Level",
                    EDUCATION_OPTIONS,
                    index=EDUCATION_OPTIONS.index(defaults["education_level"]),
                )
                savings_balance = st.number_input(
                    "Liquid Savings Balance ($)", 0, 500000, int(defaults["savings_balance"]), step=500
                )

            with col2:
                st.subheader("Credit & Debt History")
                total_debt = st.number_input(
                    "Total Existing Debt ($)", 0, 500000, int(defaults["total_debt"]), step=500
                )
                credit_limit = st.number_input(
                    "Total Credit Limit ($)", 500, 300000, int(defaults["credit_limit"]), step=500
                )
                revolving_balance = st.number_input(
                    "Current Revolving Balance ($)", 0, 300000, int(defaults["revolving_balance"]), step=250
                )
                credit_history_years = st.number_input(
                    "Credit History Length (years)", 0.5, 45.0, float(defaults["credit_history_years"]), step=0.5
                )
                num_open_accounts = st.number_input(
                    "Open Credit Accounts", 1, 30, int(defaults["num_open_accounts"])
                )
                num_late_payments_2yr = st.number_input(
                    "Late Payments (Past 2 Years)", 0, 15, int(defaults["num_late_payments_2yr"])
                )

            with col3:
                st.subheader("Loan Request & Risk History")
                loan_purpose = st.selectbox(
                    "Loan Purpose",
                    LOAN_PURPOSE_OPTIONS,
                    index=LOAN_PURPOSE_OPTIONS.index(defaults["loan_purpose"]),
                )
                loan_amount = st.number_input(
                    "Requested Loan Amount ($)", 1000, 100000, int(defaults["loan_amount"]), step=500
                )
                loan_term_months = st.selectbox(
                    "Loan Term (Months)",
                    LOAN_TERM_OPTIONS,
                    index=LOAN_TERM_OPTIONS.index(defaults["loan_term_months"]),
                )
                interest_rate = st.number_input(
                    "Interest Rate (%)", 4.0, 35.0, float(defaults["interest_rate"]), step=0.25
                )
                num_credit_inquiries_6m = st.number_input(
                    "Credit Inquiries (Past 6 Months)", 0, 15, int(defaults["num_credit_inquiries_6m"])
                )
                has_prior_default = st.selectbox(
                    "Prior Default on File?",
                    options=[0, 1],
                    index=int(defaults["has_prior_default"]),
                    format_func=lambda v: "Yes" if v == 1 else "No",
                )

            submitted = st.form_submit_button("Evaluate Creditworthiness", type="primary", use_container_width=True)

        applicant_payload = {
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
        }

        if submitted or True:
            result = score_applicant(applicant_payload, model=model, threshold=threshold)

            if result["creditworthy"]:
                st.success(f"### ✅ Decision: {result['decision']}")
            else:
                st.error(f"### ⚠️ Decision: {result['decision']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Credit Score", f"{result['credit_score']} / 850", result["risk_tier"])
            m2.metric("Creditworthy Probability", f"{result['creditworthy_probability'] * 100:.1f}%")
            m3.metric("Default Risk Probability", f"{result['default_probability'] * 100:.1f}%")
            m4.metric(
                "Est. Monthly Payment",
                f"${result['engineered_metrics']['monthly_loan_payment_est']:,.2f}",
            )

            st.subheader("Engineered Financial Ratios")
            eng = result["engineered_metrics"]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Debt-to-Income (DTI)", f"{eng['debt_to_income_pct']:.1f}%")
            r2.metric("Credit Utilization", f"{eng['credit_utilization_pct']:.1f}%")
            r3.metric("Loan-to-Income (LTI)", f"{eng['loan_to_income_pct']:.1f}%")
            r4.metric("Financial Stress Index", f"{eng['financial_stress_index']:.3f}")

            f_col1, f_col2 = st.columns(2)
            with f_col1:
                st.markdown("#### Positive Strengths")
                strengths = result["key_factors"]["strengths"]
                if strengths:
                    for item in strengths:
                        st.markdown(f"- ✅ {item}")
                else:
                    st.write("No major positive indicators flagged.")

            with f_col2:
                st.markdown("#### Risk Flags")
                risks = result["key_factors"]["risk_flags"]
                if risks:
                    for item in risks:
                        st.markdown(f"- 🚩 {item}")
                else:
                    st.write("No major risk flags triggered.")

    # ------------------------------------------------------------------ #
    # TAB 2: Model Benchmark Dashboard
    # ------------------------------------------------------------------ #
    with tab_dashboard:
        st.subheader("Classification Algorithm Benchmark (Held-Out Test Set)")
        if metrics_dict:
            rows = []
            for model_name, info in metrics_dict.items():
                tm = info["test_metrics"]
                rows.append(
                    {
                        "Model": model_name,
                        "CV ROC-AUC (Mean)": info["cv_roc_auc_mean"],
                        "Test ROC-AUC": tm["roc_auc"],
                        "PR-AUC": tm["pr_auc"],
                        "Accuracy": tm["accuracy"],
                        "Precision": tm["precision"],
                        "Recall": tm["recall"],
                        "F1-Score": tm["f1_score"],
                    }
                )
            summary_df = pd.DataFrame(rows).sort_values("Test ROC-AUC", ascending=False)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.subheader("Evaluation & Diagnostic Visualizations")
        chart_files = [
            ("Model Performance Comparison", "03_model_comparison.png"),
            ("ROC & Precision-Recall Curves", "04_roc_pr_curves.png"),
            ("Confusion Matrices", "05_confusion_matrices.png"),
            ("Top Feature Importances", "06_feature_importance.png"),
            ("EDA — Financial Risk Drivers", "01_eda_overview.png"),
            ("Feature Correlation Heatmap", "02_correlation_heatmap.png"),
        ]
        for idx in range(0, len(chart_files), 2):
            c1, c2 = st.columns(2)
            for col_box, (title, fname) in zip([c1, c2], chart_files[idx : idx + 2]):
                fpath = FIGURES_DIR / fname
                if fpath.exists():
                    col_box.markdown(f"**{title}**")
                    col_box.image(str(fpath), use_container_width=True)

    # ------------------------------------------------------------------ #
    # TAB 3: Batch CSV Scoring
    # ------------------------------------------------------------------ #
    with tab_batch:
        st.subheader("Batch Applicant Scoring")
        st.write(
            "Upload a CSV containing applicant financial records (matching the dataset schema) "
            "or run scoring on a built-in 25-applicant sample."
        )
        uploaded = st.file_uploader("Upload Applicants CSV", type=["csv"])
        use_sample = st.checkbox("Use built-in 25-applicant sample from credit_data.csv", value=uploaded is None)

        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_sample and DATASET_PATH.exists():
            batch_df = pd.read_csv(DATASET_PATH)[ALL_RAW_FEATURES].head(25)

        if batch_df is not None:
            try:
                scored_df = score_batch(batch_df, model=model, threshold=threshold)
                approved_cnt = int((scored_df["prediction"] == "Creditworthy").sum())
                avg_score = float(scored_df["credit_score"].mean())

                k1, k2, k3 = st.columns(3)
                k1.metric("Total Applicants Scored", len(scored_df))
                k2.metric("Approved (Creditworthy)", f"{approved_cnt} ({approved_cnt / len(scored_df) * 100:.1f}%)")
                k3.metric("Average Credit Score", f"{avg_score:.0f}")

                st.dataframe(scored_df, use_container_width=True)
                st.download_button(
                    "Download Scored Predictions CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_credit_applicants.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not score CSV: {exc}")


if __name__ == "__main__":
    main()
