# 💳 Credit Scoring Model — CodeAlpha Machine Learning Internship (Task 1)

An end-to-end, production-structured machine learning project that predicts an individual's **creditworthiness** (`Creditworthy` vs. `High Risk`) from historical financial and loan application data. Built for **Task 1** of the **CodeAlpha Machine Learning Internship**.

---

## 📌 Project Highlights

- **Domain Feature Engineering (Zero Data Leakage):** Custom scikit-learn transformer (`CreditFeatureEngineer`) that derives **10 financial health & risk indicators** (Debt-to-Income, Credit Utilization, Amortized Monthly Payment, Financial Stress Index, etc.) strictly inside cross-validation pipelines.
- **Multi-Algorithm Benchmark & Hyperparameter Tuning:** 5-fold Stratified Cross-Validation (`GridSearchCV` optimizing **ROC-AUC**) comparing **Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting**.
- **Comprehensive Evaluation Suite:** Evaluates **Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, Confusion Matrices, and Feature Importances, plus CV out-of-fold threshold calibration.
- **Interactive Streamlit Web App & CLI Inference:** Score single applicants (with a FICO-like **300–850 credit score**, risk tier, and plain-English strengths/risk flags) or score entire applicant CSVs in batch.
- **End-to-End Jupyter Notebook:** Clean walkthrough notebook in `notebooks/Credit_Scoring_Model.ipynb`.

---

## 📊 Model Benchmark Results (Held-Out Test Set, n = 1,000)

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** ⭐ | **0.8812 ± 0.0021** | **0.8863** | **0.9161** | 0.8040 | **0.8643** | 0.8081 | 0.8353 |
| **Gradient Boosting** | 0.8744 ± 0.0034 | 0.8801 | 0.9127 | 0.8220 | 0.8388 | 0.8797 | 0.8587 |
| **Random Forest** | 0.8732 ± 0.0055 | 0.8799 | 0.9095 | **0.8280** | 0.8331 | **0.9008** | **0.8656** |
| **Decision Tree** | 0.8555 ± 0.0057 | 0.8521 | 0.8720 | 0.7780 | 0.7982 | 0.8553 | 0.8257 |

> **Threshold Calibration Insight:** Because Logistic Regression was tuned with `class_weight="balanced"`, its default 0.50 cutoff favors higher Precision (`0.8643`). Calibrating the decision threshold via out-of-fold cross-validation (`threshold = 0.320`) boosts its Test **F1-Score to `0.8664`** (Accuracy `0.8260`, Recall `0.9171`) while maintaining the highest **ROC-AUC (`0.8863`)** and **PR-AUC (`0.9161`)**.

---

## 📈 Visual Evaluation Report

### Model Comparison & ROC / Precision-Recall Curves
![Model Performance Comparison](reports/figures/03_model_comparison.png)
![ROC and Precision-Recall Curves](reports/figures/04_roc_pr_curves.png)

### Confusion Matrices & Top Feature Importances
![Confusion Matrices](reports/figures/05_confusion_matrices.png)
![Top Feature Importances](reports/figures/06_feature_importance.png)

### Exploratory Data Analysis & Correlations
![EDA Overview](reports/figures/01_eda_overview.png)
![Correlation Heatmap](reports/figures/02_correlation_heatmap.png)

---

## 🧠 Dataset & Feature Engineering

The dataset (`data/credit_data.csv`, 5,000 applicant records, 61.5% Creditworthy / 38.5% High Risk, with realistic ~2–3% missing values in selected history fields) is generated reproducibly via `data/generate_dataset.py` to mirror real consumer credit bureau features (income, debts, revolving utilization, payment history, prior defaults, loan details, and savings). You can also swap in your own CSV matching the feature schema.

### Engineered Features (`src/features.py`)

| Engineered Feature | Formula / Definition | Financial Rationale |
| :--- | :--- | :--- |
| `debt_to_income_ratio` | `total_debt / annual_income` | Core solvency metric (#1 most influential feature) |
| `credit_utilization_ratio` | `revolving_balance / credit_limit` | Measures revolving credit dependency |
| `loan_to_income_ratio` | `loan_amount / annual_income` | Relative burden of requested loan |
| `monthly_loan_payment_est` | Standard amortized monthly payment | Estimated cash-flow commitment |
| `payment_to_monthly_income` | `monthly_loan_payment_est / (annual_income / 12)` | Monthly affordability ratio |
| `savings_to_debt_ratio` | `savings_balance / (total_debt + 1000)` | Emergency liquidity buffer |
| `delinquency_rate_per_account` | `num_late_payments_2yr / (num_open_accounts + 1)` | Delinquency intensity normalized by accounts |
| `credit_history_to_age_ratio` | `credit_history_years / (age - 17)` | Credit maturity relative to adult life |
| `income_per_open_account` | `annual_income / (num_open_accounts + 1)` | Income support per active credit line |
| `financial_stress_index` | `0.35*DTI + 0.35*Util + 0.30*(LatePayments/5)` | Composite multi-factor stress signal (#2 feature) |

---

## 🗂️ Repository Structure

```text
CodeAlpha_CreditScoringModel/
├── app/
│   └── streamlit_app.py             # Interactive web demo (Single Scorer, Dashboard, Batch CSV)
├── data/
│   ├── generate_dataset.py          # Reproducible 5,000-row financial credit dataset generator
│   └── credit_data.csv              # Ready-to-run dataset
├── models/
│   ├── best_credit_model.joblib     # Serialized winning scikit-learn Pipeline
│   ├── all_models.joblib            # All 4 tuned pipelines
│   ├── model_metrics.json           # Full CV & test metrics for all models
│   └── model_metadata.json          # Winner metadata, optimal threshold & top features
├── notebooks/
│   └── Credit_Scoring_Model.ipynb   # End-to-end exploratory & modeling notebook
├── reports/
│   └── figures/                     # 6 high-resolution EDA & evaluation plots
├── src/
│   ├── config.py                    # Paths, feature schemas, constants
│   ├── features.py                  # Leak-free CreditFeatureEngineer & ColumnTransformer
│   ├── train.py                     # 5-fold CV training, tuning, threshold calibration
│   ├── evaluate.py                  # Visualization generator
│   └── predict.py                   # Single-applicant & batch scoring API + 300–850 score mapper
├── tests/
│   └── test_pipeline.py             # Automated pipeline & inference verification tests
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/Ranjanaramya/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Training & Evaluation Pipeline
```bash
python -m src.train
```
This trains and tunes all 4 classifiers with 5-fold cross-validation, saves the best pipeline and metrics in `models/`, and regenerates all 6 plots in `reports/figures/`.

### 3. Run CLI Sample Inference
```bash
python -m src.predict
```
Scores sample Strong and High-Risk applicant profiles and prints their decision, credit score (300–850), risk tier, engineered ratios, and key factors.

### 4. Launch the Interactive Streamlit Demo App
```bash
streamlit run app/streamlit_app.py
```

### 5. Explore the Jupyter Notebook
```bash
jupyter notebook notebooks/Credit_Scoring_Model.ipynb
```

### 6. Run Tests
```bash
python -m pytest -v
```

---

## 🎥 LinkedIn Video Walkthrough Suggestions

When recording your CodeAlpha LinkedIn explanation video, a concise 2–3 minute flow works great:
1. **Problem Statement (20s):** Predicting creditworthiness using past financial history.
2. **Feature Engineering (30s):** Show `src/features.py` and highlight how engineered features (`debt_to_income_ratio` and `financial_stress_index`) became the #1 and #2 strongest predictors.
3. **Model Comparison (40s):** Walk through `03_model_comparison.png`, `04_roc_pr_curves.png`, and `05_confusion_matrices.png` comparing Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting.
4. **Live Demo (45s):** Open `streamlit run app/streamlit_app.py`, toggle between **Strong Applicant** (Score ~822, Approved) and **High-Risk Applicant** (Score ~386, High Risk), and showcase the Batch CSV scoring tab.
5. **Wrap-Up (15s):** Share your GitHub repo link and tag `@CodeAlpha`.

---

## 📜 License & Acknowledgment

Developed as part of the **CodeAlpha Machine Learning Internship** program.
