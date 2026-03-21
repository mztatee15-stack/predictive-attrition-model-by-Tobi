# 🧠 HR Attrition Prediction Engine
### Production-grade ML system for employee flight risk detection

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Production_API-009688?style=flat&logo=fastapi&logoColor=white)
![Status](https://img.shields.io/badge/Status-Live-22c55e?style=flat)

> **Built by Tobi Omoode — People Scientist & HR Analytics practitioner**
> Trained on IBM Watson HR Analytics dataset · 1,470 employees · 35 features · 44 engineered features

---

## 🎯 The Business Problem

Employee attrition costs organisations **1.5–2× an employee's annual salary** per leaver — a figure most HR teams can't quantify until it's too late. Without a predictive system, HR is always reacting to resignation letters rather than preventing them.

**This project answers three questions a VP of HR actually asks:**
- Which employees are most likely to leave in the next 90 days?
- *Why* is each person at risk — and what is the single biggest driver?
- What would it cost us if they left, and what should we do first?

---

## 🏗️ What I Built

A full end-to-end ML system — from raw CSV to a live, explainable, interactive dashboard.

```
Raw HR Data (1,470 employees · 35 features · 16% attrition rate)
       ↓
Data Pipeline — 4 useless columns dropped · 7 text columns encoded → 44 features
       ↓
Train/Test Split — 1,176 training · 294 held-out test employees
       ↓
Model Comparison — Logistic Regression vs XGBoost (with class imbalance handling)
       ↓
SHAP Explainability — 44 SHAP values per employee · global + per-person charts
       ↓
FastAPI Endpoint — /predict · /predict/batch · /health · Swagger docs
       ↓
Streamlit Dashboard — 8 strategic insight modules · live deployment
```

---

## 📊 Actual Model Results

These are the real numbers from my training run — not estimates.

| Metric | Logistic Regression | XGBoost |
|--------|-------------------|---------|
| **AUC-ROC** | **0.7971** | 0.7703 |
| **Avg Precision** | **0.6192** | 0.4620 |
| **Leavers caught (%)** | **68.1%** | 36.2% |
| **Leavers missed** | **15** | 30 |

> **Notable finding:** Logistic Regression outperformed XGBoost on this dataset across every metric. This is a real and valid result — not every dataset benefits from a more complex model. With only 237 attrition cases (16%) in 1,470 records, Logistic Regression's linear decision boundary generalised better than XGBoost's ensemble approach. The production model uses Logistic Regression, with XGBoost documented as the comparison baseline.

**Class imbalance:** 986 stayed vs 190 left in training (5.2:1 ratio). XGBoost was trained with `scale_pos_weight=5.2` to handle this — yet Logistic Regression still won on leavers caught, which is the business-critical metric.

**Highest-risk employee found:** Row 92 in the test set — predicted probability **99.7%** — and they actually left. Profile: Age 25, Monthly Income £1,118, 1 year at company, working overtime, distance from home 24 miles.

---

## 🖥️ Live Dashboard — 8 Strategic Modules

**[🔗 Live Demo →](https://mztatee15-stack-attrition.streamlit.app)** *(deploy to Streamlit Cloud to populate)*

| Module | What it shows |
|--------|--------------|
| 🎯 **Risk table** | All employees ranked by attrition probability with SHAP explanations |
| 💰 **Cost calculator** | £ exposure if high-risk employees leave (adjustable multiplier) |
| 🚀 **Flight risk velocity** | Whose risk score is accelerating week-over-week |
| 🏢 **Department health scorecard** | Heatmap: overtime, satisfaction, promotion velocity, risk |
| ⏳ **Tenure death valley** | Which year of service has the highest attrition risk |
| 💷 **Pay equity matrix** | Scatter: underpaid vs at-risk — the priority fix list |
| 👔 **Manager impact analysis** | Which managers have the highest/lowest team risk scores |
| 🌍 **DEI breakdown** | Whether attrition risk is distributed fairly by gender and seniority |
| 🎯 **Retention prioritiser** | Interventions ranked by ROI — where to spend the retention budget |

---

## 🔬 Technical Details

### Data Preparation

```python
# Starting point: 1,470 employees · 35 columns
# After cleaning: 33 columns (4 zero-variance columns dropped)
# After encoding: 46 columns → 44 model features

cols_to_drop = ['EmployeeNumber', 'StandardHours', 'EmployeeCount', 'Over18']
# EmployeeNumber = ID only · StandardHours = 80 for everyone · Over18 = Y for everyone

text_cols = ['BusinessTravel', 'Department', 'EducationField',
             'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
df_model = pd.get_dummies(df, columns=text_cols, drop_first=True)
# Result: 47 columns total → 46 features (X) + 1 target (y)
```

### Class Imbalance Handling

```python
# Training set breakdown:
# Stayed: 986 (83.8%)
# Left:   190 (16.2%)
# Imbalance ratio: 5.2×

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=5.2,  # pays 5.2× more attention to leavers
    eval_metric='auc'
)
```

### SHAP Explainability

Every prediction comes with two levels of explanation:
- **Global:** `shap.summary_plot()` — which of the 44 features matter most across all 294 test employees
- **Per-employee:** Waterfall chart — why this specific person was flagged, with each feature's exact SHAP contribution

### Production API (FastAPI)

```bash
# Single prediction
POST /predict
{"Age": 25, "MonthlyIncome": 1118, "OverTime_Yes": 1, "YearsAtCompany": 1, ...}

# Returns:
{
  "attrition_risk_pct": "99%",
  "risk_label": "High",
  "top_3_reasons": [
    {"feature": "MonthlyIncome", "impact": 0.51},
    {"feature": "OverTime_Yes",  "impact": 0.38},
    {"feature": "YearsAtCompany","impact": 0.29}
  ]
}

# Batch scoring (up to 500 employees)
POST /predict/batch
```

---

## 🗂️ Repository Structure

```
hr-attrition-prediction-engine/
│
├── 📓 Notebooks
│   ├── Attrition_prediction_engine.ipynb    # Full pipeline: EDA → modelling → SHAP → save
│   └── model_comparison.png                 # LR vs XGBoost comparison chart
│
├── 🚀 Application
│   ├── app.py                               # Streamlit dashboard (8 modules)
│   ├── main.py                              # FastAPI endpoints
│   ├── model.py                             # Model loading + prediction logic
│   └── requirements.txt
│
├── 🤖 Model Artefacts
│   ├── attrition_model.joblib               # Trained model (44 features)
│   ├── feature_names.json                   # Exact feature list + order
│   └── model_card.json                      # Model documentation
│
├── 📊 SHAP Evidence
│   ├── shap_summary.png                     # Global feature importance (15 features shown)
│   └── shap_waterfall.png                   # Per-employee explanation chart
│
└── 📁 Data
    └── employee_test_data.csv               # 60-employee synthetic test dataset
```

---

## ⚡ Quick Start

### Option A — Streamlit Dashboard

```bash
git clone https://github.com/mztatee15-stack/predictive-attrition-model-by-Tobi.git
cd hr-attrition-prediction-engine
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` — upload `employee_test_data.csv` or click **Load sample employees**.

### Option B — FastAPI

```bash
uvicorn main:app --reload
# Docs at: http://localhost:8000/docs
```

### Option C — Google Colab (no local setup)

```python
!pip install streamlit pyngrok shap xgboost --quiet
!streamlit run app.py &
from pyngrok import ngrok
print("Dashboard:", ngrok.connect(8501))
```

---

## 📦 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.12 (Colab) |
| ML | XGBoost 2.0, scikit-learn |
| Explainability | SHAP (TreeExplainer · 44 features · 294 test employees) |
| API | FastAPI + Pydantic |
| Dashboard | Streamlit |
| Visualisation | Matplotlib, Seaborn |
| Model persistence | joblib |
| Deployment | Google Colab + ngrok (dev) · Streamlit Cloud (prod) |

---

## 📈 Business Impact

From the actual model output on 1,470 IBM Watson employees:

- **68.1% of employees who actually left were correctly identified** before they resigned (Logistic Regression)
- **Highest-risk individual:** 99.7% predicted probability — confirmed leaver · Age 25 · Income £1,118/mo · Overtime · 1 year tenure
- **Class imbalance finding:** At 5.2:1 (stayed:left), simpler models can outperform ensembles — a real data science result worth discussing in interviews
- **8 strategic insight modules** surface the systemic causes behind individual scores — not just who is at risk, but why the organisation is leaking talent

---

## 💡 What I Learned & Would Do Differently

**Logistic Regression beat XGBoost** — this was unexpected and genuinely interesting. With small imbalanced datasets, regularised linear models sometimes outperform gradient boosting because they are less likely to overfit the majority class. In a real deployment I would explore:

- SMOTE (synthetic minority oversampling) before XGBoost training
- XGBoost hyperparameter tuning via cross-validation grid search
- LightGBM as an alternative ensemble approach
- Threshold tuning (currently 0.5) to optimise for recall on the leaver class

---

## 🔭 Production Roadmap

- [ ] Live Workday/SAP connector — replace CSV upload with scheduled API pull
- [ ] MLflow experiment registry — version and compare all model runs
- [ ] Automated Slack/email alerts — notify manager when employee crosses threshold
- [ ] Model drift monitoring — Evidently AI to flag data distribution shift
- [ ] SMOTE + XGBoost rerun — test whether oversampling closes the gap with LR

---

## 📚 Dataset

**IBM HR Analytics Employee Attrition & Performance**
- Source: [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- 1,470 employees · 35 original features · 44 after encoding · 16% attrition rate
- Fictional dataset created by IBM data scientists for analytics education

---

## 👤 About

I'm **Tobi Omoode**, a People Scientist building at the intersection of people data, machine learning, and strategic HR. This is Project 01 of a 6-project HR Analytics portfolio built to demonstrate production-grade data science skills applied to real workforce challenges.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Tobi_Omoode-0077B5?style=flat&logo=linkedin)](https://linkedin.com/in/tobi8943)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat&logo=github)](https://github.com/mztatee15-stack)
[![Portfolio](https://img.shields.io/badge/Portfolio-HR_Analytics-185FA5?style=flat)](https://mztatee15-stack-attrition.streamlit.app)

---

## ⚠️ Disclaimer

This model was trained on a fictional IBM dataset for educational and portfolio purposes. All predictions are probabilistic — this tool is designed to support HR decision-making, not replace human judgement. Employee data should always be handled in accordance with GDPR and relevant data protection legislation.

---

*Project 01 of 6 · HR Analytics Portfolio · Tobi Omoode · 2026*
