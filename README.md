# 🧠 HR Attrition Prediction Engine
### Employee flight-risk detection with explainable ML

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat)
![scikit--learn](https://img.shields.io/badge/scikit--learn-Benchmark-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Portfolio_Project-185FA5?style=flat)

> **Built by Tobi Omoode · Data science & AI practitioner**
> Trained on the IBM Watson HR Analytics dataset · 1,470 employees · 35 raw features · 44 engineered features

---

## 🎯 The Business Problem

Employee attrition costs organisations 1.5 to 2 times an employee's annual salary per leaver, a figure most HR teams cannot quantify until it is too late. Without a predictive system, HR is always reacting to resignation letters rather than preventing them.

**This project answers three questions a VP of HR actually asks:**
- Which employees are most likely to leave in the next 90 days?
- *Why* is each person at risk, and what is the single biggest driver?
- What would it cost us if they left, and what should we do first?

---

## 🏗️ What I Built

An end-to-end ML pipeline, from raw CSV to an explainable, interactive dashboard.

```
Raw HR Data (1,470 employees · 35 features · 16% attrition rate)
       ↓
Data Pipeline — 4 zero-variance columns dropped · 7 text columns encoded → 44 features
       ↓
Train/Test Split — 1,176 training · 294 held-out test employees
       ↓
Model Comparison — Logistic Regression vs XGBoost (with class imbalance handling)
       ↓
SHAP Explainability — 44 SHAP values per employee · global + per-person charts
       ↓
Streamlit Dashboard — nine strategic insight modules
```

---

## 📊 Actual Model Results

These are the real numbers from my training run, not estimates.

| Metric | Logistic Regression | XGBoost |
|--------|-------------------|---------|
| **AUC-ROC** | **0.7971** | 0.7703 |
| **Avg Precision** | **0.6192** | 0.4620 |
| **Leavers caught (%)** | **68.1%** | 36.2% |
| **Leavers missed** | **15** | 30 |

> **Headline finding: the simpler model won.** Logistic regression beat XGBoost on every metric, including the business-critical one, leavers caught. With only 237 attrition cases (16%) in 1,470 records, the linear decision boundary generalised better than gradient boosting, even with `scale_pos_weight=5.2` compensating for the 5.2:1 class imbalance. Not every dataset rewards a more complex model, and publishing that comparison honestly is the point.

**What this repository ships:** the XGBoost pipeline (`attrition_model.joblib`, 44 features), which powers the TreeExplainer SHAP dashboard below with global summary plots and per-employee waterfall explanations. Closing the gap to the logistic regression benchmark with SMOTE, hyperparameter tuning, and threshold optimisation is the first item on the roadmap.

**Highest-risk employee found:** row 92 in the test set, predicted probability **99.7%**, and they actually left. Profile: age 25, monthly income £1,118, 1 year at company, working overtime, 24 miles from home.

---

## 🖥️ Dashboard — Nine Strategic Modules

Runs locally in two commands (Quick Start below); Streamlit Cloud-ready.

| Module | What it shows |
|--------|--------------|
| 🎯 **Risk table** | All employees ranked by attrition probability with SHAP explanations |
| 💰 **Cost calculator** | £ exposure if high-risk employees leave (adjustable multiplier) |
| 🚀 **Flight risk velocity** | Whose risk score is accelerating week over week |
| 🏢 **Department health scorecard** | Heatmap: overtime, satisfaction, promotion velocity, risk |
| ⏳ **Tenure death valley** | Which year of service has the highest attrition risk |
| 💷 **Pay equity matrix** | Scatter: underpaid vs at-risk, the priority fix list |
| 👔 **Manager impact analysis** | Which managers have the highest and lowest team risk scores |
| 🌍 **DEI breakdown** | Whether attrition risk is distributed fairly by gender and seniority |
| 🎯 **Retention prioritiser** | Interventions ranked by ROI, where to spend the retention budget |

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
- **Global:** `shap.summary_plot()` shows which of the 44 features matter most across all 294 test employees
- **Per-employee:** waterfall chart showing why this specific person was flagged, with each feature's exact SHAP contribution

---

## 🗂️ Repository Structure

```
predictive-attrition-model-by-Tobi/
├── app.py                    # Streamlit dashboard (nine modules, 1,300+ lines)
├── attrition_model.joblib    # Trained XGBoost model (44 features)
├── feature_names.json        # Exact feature list and order
├── model_card.json           # Model documentation
├── requirements.txt          # Dependencies
├── model_comparison.png      # LR vs XGBoost comparison chart
├── shap_summary.png          # Global feature importance
└── shap_waterfall.png        # Per-employee explanation chart
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/mztatee15-stack/predictive-attrition-model-by-Tobi.git
cd predictive-attrition-model-by-Tobi
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, then click **Load sample employees**, or upload a CSV matching the 44 features listed in `feature_names.json`.

---

## 📦 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| ML | XGBoost 2.0, scikit-learn |
| Explainability | SHAP (TreeExplainer · 44 features · 294 test employees) |
| Dashboard | Streamlit |
| Visualisation | Matplotlib |
| Model persistence | joblib |

---

## 📈 Business Impact

From the actual model output on 1,470 IBM Watson employees:

- **68.1% of employees who actually left were correctly identified** before they resigned (logistic regression benchmark)
- **Highest-risk individual:** 99.7% predicted probability, confirmed leaver · age 25 · income £1,118/mo · overtime · 1 year tenure
- **Class imbalance finding:** at 5.2:1 (stayed:left), simpler models can outperform ensembles, a real data science result worth discussing in interviews
- **Nine strategic insight modules** surface the systemic causes behind individual scores: not just who is at risk, but why the organisation is leaking talent

---

## 💡 What I Learned & Would Do Differently

**Logistic regression beat XGBoost.** This was unexpected and genuinely interesting. With small imbalanced datasets, regularised linear models sometimes outperform gradient boosting because they are less likely to overfit the majority class. In a real deployment I would explore:

- SMOTE (synthetic minority oversampling) before XGBoost training
- XGBoost hyperparameter tuning via cross-validation grid search
- LightGBM as an alternative ensemble approach
- Threshold tuning (currently 0.5) to optimise for recall on the leaver class

---

## 🔭 Production Roadmap

- [ ] SMOTE + tuned XGBoost rerun, to test whether oversampling closes the gap with logistic regression
- [ ] FastAPI scoring endpoint (`/predict`, `/predict/batch`) with Swagger docs
- [ ] Streamlit Cloud deployment for a public live demo
- [ ] Live HRIS connector, replacing CSV upload with a scheduled API pull
- [ ] MLflow experiment registry to version and compare all model runs
- [ ] Model drift monitoring (Evidently AI) to flag data distribution shift

---

## 📚 Dataset

**IBM HR Analytics Employee Attrition & Performance**
- Source: [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- 1,470 employees · 35 original features · 44 after encoding · 16% attrition rate
- Fictional dataset created by IBM data scientists for analytics education

---

## 👤 About

I am **Tobi Omoode**. I build ML models, AI agents and analytics systems, applied so far to people data. This project is part of my applied machine learning portfolio.

[![Portfolio](https://img.shields.io/badge/Portfolio-mztatee15--stack.github.io-185FA5?style=flat)](https://mztatee15-stack.github.io)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Tobi_Omoode-0077B5?style=flat&logo=linkedin)](https://linkedin.com/in/tobi8943)
[![GitHub](https://img.shields.io/badge/GitHub-mztatee15--stack-181717?style=flat&logo=github)](https://github.com/mztatee15-stack)

---

## ⚠️ Disclaimer

This model was trained on a fictional IBM dataset for educational and portfolio purposes. All predictions are probabilistic. This tool is designed to support HR decision-making, not replace human judgement. Employee data should always be handled in accordance with GDPR and relevant data protection legislation.

---

*Applied ML portfolio · Tobi Omoode · 2026*
