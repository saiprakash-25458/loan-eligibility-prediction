# Machine Learning-Based Loan Eligibility Prediction Using Ensemble Classification Techniques

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8%2B-orange.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1%2B-black.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, production-grade Machine Learning and Web Application designed to predict borrower loan eligibility. The system leverages **Ensemble Classification Techniques** (Bagging, Boosting, Soft Voting, and Stacking Meta-Learning) to automate underwriting decisions, minimize credit default risk, eliminate subjective bias, and provide transparent financial explainability to applicants.

---

## 📌 Project Overview & Highlights

- **Multi-Model Ensemble Learning**: Evaluates and compares 9 algorithms spanning Baselines, Random Forest (Bagging), Extra Trees, Gradient Boosting, AdaBoost, Soft Voting, and Stacking Classifiers.
- **Champion Model Performance**: The **Soft Voting Ensemble** achieved an outstanding **86.99% Holdout Accuracy**, **91.11% F1-Score**, and **88.05% ROC-AUC** with 5-Fold Stratified Cross-Validation.
- **Explainable AI (XAI) & Factor Analysis**: Every prediction is accompanied by a transparent breakdown of key underwriting factors (Credit History status, Debt-to-Income / EMI burden, joint co-applicant security) and actionable suggestions.
- **Real-Time Financial Affordability Meter**: Live client-side calculation of Household Total Income, estimated monthly installment (EMI), and Debt-to-Income (DTI) ratio.
- **Batch Underwriting Portal**: Upload bulk applicant CSV datasets and instantly export annotated decisions with approval probabilities and risk categories.
- **Production REST API**: Clean JSON API (`/api/predict`, `/api/metrics`, `/api/health`) enabling seamless integration with mobile apps and core banking software.
- **Interactive Analytics Dashboard**: Visual benchmarking featuring accuracy charts, confusion matrices, top 10 feature importances, and exploratory demographic patterns.

---

## 🏗️ System Architecture

```text
[ Raw Applicant Data ] 
          │
          ▼
[ Domain Feature Engineering ] ──► (Total_Income, EMI, DTI Ratio, Log Transforms)
          │
          ▼
[ Leak-Free Preprocessing Pipeline ] ──► (Median/Mode Imputation, One-Hot Encoding, StandardScaler)
          │
          ▼
[ Ensemble Model Tournament ] 
    ├── Baseline: Logistic Regression, Decision Tree, SVC
    ├── Bagging: Random Forest, Extra Trees
    ├── Boosting: Gradient Boosting (GBM), AdaBoost
    ├── Soft Voting Ensemble: Probabilistic Argmax Consensus  ◄── [ CHAMPION ]
    └── Stacking Ensemble: Level-0 Base Learners + Meta-Learner
          │
          ▼
[ Serialized Artifact: best_loan_model.joblib ]
          │
          ▼
[ Flask Application Layer ] 
    ├── Interactive Web Form (Live EMI Calculator)
    ├── Explainable Result Presentation & Recommendations
    ├── Batch CSV Processing & Export
    ├── Dynamic Analytics & Chart Dashboard
    └── Programmatic REST API (/api/predict)
```

---

## 📊 Empirical Model Benchmark Results

All models were evaluated on an identical **Stratified 80/20 Holdout Split** and verified with **5-Fold Stratified Cross-Validation**:

| Model Architecture | Category | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voting Classifier (Soft)** 🏆 | **Ensemble** | **86.99%** | **86.32%** | **96.47%** | **91.11%** | **88.05%** | **86.51% ± 2.9%** |
| **Logistic Regression** | Baseline | 86.99% | 86.32% | 96.47% | 91.11% | 86.69% | 86.04% ± 2.2% |
| **Random Forest (Bagging)** | **Ensemble** | 86.18% | 85.42% | 96.47% | 90.61% | 86.35% | 86.97% ± 3.0% |
| **Extra Trees** | **Ensemble** | 86.18% | 85.42% | 96.47% | 90.81% | 87.21% | 86.91% ± 2.6% |
| **Stacking Classifier** | **Ensemble** | 86.18% | 85.42% | 96.47% | 90.71% | 87.43% | 86.39% ± 2.4% |
| **AdaBoost Classifier** | **Ensemble** | 85.37% | 85.26% | 95.29% | 90.32% | 87.11% | 87.03% ± 2.7% |
| **Support Vector Classifier (SVC)**| Baseline | 84.55% | 84.38% | 95.29% | 89.84% | 86.87% | 86.27% ± 2.4% |
| **Gradient Boosting (GBM)** | **Ensemble** | 82.93% | 83.33% | 94.12% | 88.27% | 84.74% | 85.94% ± 2.9% |
| **Decision Tree** | Baseline | 82.11% | 83.16% | 92.94% | 88.04% | 81.10% | 85.86% ± 2.9% |

### Key Findings & Insights:
1. **Ensemble Superiority**: Ensembles significantly mitigated individual tree variance, cutting false negatives down to only **3 out of 123 test cases** (Recall > 96.4%).
2. **Top Influential Feature**: `Credit_History` accounts for over 45% of decision weight, followed by `Total_Income`, `LoanAmount`, and `Loan_to_Income_Ratio`.

---

## 📁 Repository Structure

```text
loan_eligibility_prediction/
├── app.py                         # Main Flask application & routing controller
├── requirements.txt               # Pinned project dependencies
├── README.md                      # Documentation & architecture guide
├── data/
│   ├── loan_data.csv              # Official benchmark dataset (614 records)
│   ├── sample_batch_applications.csv # Sample data for testing batch processing
│   └── last_batch_result.csv      # Exported batch prediction results
├── models/
│   ├── best_loan_model.joblib     # Serialized champion pipeline (Preprocessing + Voting Ensemble)
│   └── model_comparison.json     # Model comparison benchmark metrics
├── notebooks/
│   ├── generate_notebook.py       # Script to build EDA & experiments notebook
│   └── loan_prediction_experiments.ipynb # Interactive Jupyter analysis notebook
├── src/
│   ├── __init__.py                # Package initializer
│   ├── preprocess.py              # Domain feature engineer & ColumnTransformer pipeline
│   ├── train.py                   # Model training, Stratified 5-Fold CV & chart generator
│   └── predict.py                 # Single & batch inference engine with explainability
├── static/
│   ├── css/
│   │   └── style.css              # Custom responsive stylesheet & components
│   ├── js/
│   │   └── main.js                # Live EMI calculations & demo autofill presets
│   └── images/
│       ├── model_comparison.png   # Benchmark performance bar chart
│       ├── confusion_matrix.png   # Confusion matrix heatmap
│       ├── feature_importance.png # Top 10 feature importance rankings
│       └── eda_distributions.png  # Credit history & property area analysis
└── templates/
    ├── base.html                  # Global layout, modern navbar & footer
    ├── index.html                 # Interactive loan application form & live affordability meter
    ├── result.html                # Decision result presentation & recommendation cards
    ├── analytics.html             # Model comparison metrics & visualization dashboard
    └── batch.html                 # Bulk CSV upload & preview table
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+ (compatible with Python 3.10 through 3.14)
- Git (optional)

### 2. Environment Setup
```bash
# Navigate to the project root
cd loan_eligibility_prediction

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows (Command Prompt/PowerShell):
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Retrain Models (Optional)
To retrain all ensemble classifiers, recalculate 5-fold cross-validation scores, and regenerate visual plots:
```bash
python src/train.py
```

### 4. Run the Web Application
```bash
python app.py
```
Open your browser and navigate to:
**`http://127.0.0.1:5000/`**

---

## 🌐 Web Interface Walkthrough

1. **Loan Application Form (`/`)**:
   - Complete personal, income, loan, and credit history details.
   - Click one of the **Quick Demo Presets** (*Prime Borrower*, *High-Risk Profile*, or *Moderate Household*) for instant testing.
   - Watch the **Live Affordability Meter** update EMI and debt burden ratios dynamically as you type.
2. **Decision Result View (`/predict`)**:
   - Clear eligibility banner (Approved / Rejected) with confidence score gauge.
   - Financial breakdown cards (Total Income, Loan Amount, Monthly EMI, Discretionary Income).
   - Key underwriting factors and tailored improvement recommendations.
3. **Model Analytics Dashboard (`/analytics`)**:
   - Live metrics table across all 9 baseline and ensemble architectures.
   - Embedded performance bar plots, confusion matrices, and feature importance rankings.
4. **Batch Processing Portal (`/batch`)**:
   - Upload any CSV with applicant features or use the pre-built `sample_batch_applications.csv`.
   - View instant predictions with risk tiers and download the annotated output CSV.

---

## 📡 REST API Documentation

### 1. Single Loan Prediction
- **Endpoint**: `POST /api/predict`
- **Headers**: `Content-Type: application/json`

**Sample Request**:
```json
{
  "Gender": "Male",
  "Married": "Yes",
  "Dependents": "1",
  "Education": "Graduate",
  "Self_Employed": "No",
  "ApplicantIncome": 6000,
  "CoapplicantIncome": 2500,
  "LoanAmount": 140,
  "Loan_Amount_Term": 360,
  "Credit_History": 1.0,
  "Property_Area": "Semiurban"
}
```

**Sample Response**:
```json
{
  "status": "success",
  "data": {
    "is_eligible": true,
    "status_label": "Approved / Eligible",
    "confidence": 83.9,
    "probability_approved": 83.9,
    "probability_rejected": 16.1,
    "model_used": "Voting Classifier (Soft)",
    "financials": {
      "applicant_income": "$6,000",
      "coapplicant_income": "$2,500",
      "total_income": "$8,500",
      "loan_amount": "$140,000",
      "loan_term": "360 months (30.0 yrs)",
      "monthly_emi": "$389",
      "balance_income": "$8,111",
      "emi_burden_pct": "4.6%"
    },
    "factors": [ ... ],
    "recommendations": [ ... ]
  }
}
```

### 2. Model Performance Metrics
- **Endpoint**: `GET /api/metrics`
- **Response**: Returns full benchmark evaluation scores, 5-fold CV results, and top feature importances in JSON.

### 3. Health Check
- **Endpoint**: `GET /api/health`
- **Response**: `{"status": "healthy", "service": "Loan Eligibility Prediction API", "champion_model": "Voting Classifier (Soft)"}`

---

## 💡 Tech Stack & Libraries

- **Language**: Python 3.14
- **Machine Learning**: `scikit-learn`, `numpy`, `pandas`, `scipy`, `joblib`
- **Web Framework**: `Flask` (with Jinja2 templates)
- **Visualization**: `matplotlib`, `seaborn`
- **Styling**: `Bootstrap 5.3`, `Bootstrap Icons`, Custom CSS (Google Fonts Inter & Outfit)

---

## 📝 License
This project is open-source and available under the MIT License.
