"""
Prediction & Explainability Service for Loan Eligibility.
Handles both single interactive predictions with human-readable financial insights,
and high-throughput batch processing for CSV uploads.
"""

import json
import os
import sys

# Ensure src and venv are in sys.path
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

venv_site = os.path.abspath(os.path.join(src_dir, '..', '.venv', 'Lib', 'site-packages'))
if os.path.exists(venv_site) and venv_site not in sys.path:
    sys.path.append(venv_site)

import joblib
import numpy as np
import pandas as pd
from preprocess import clean_raw_input, LoanFeatureEngineer


class LoanPredictor:
    def __init__(self, model_path="models/best_loan_model.joblib", metadata_path="models/model_comparison.json"):
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.pipeline = None
        self.metadata = None
        self.load_model_and_metadata()

    def load_model_and_metadata(self):
        """Loads the serialized scikit-learn pipeline and comparison metadata."""
        if os.path.exists(self.model_path):
            self.pipeline = joblib.load(self.model_path)
            print(f"[LoanPredictor] Model pipeline successfully loaded from {self.model_path}")
        else:
            print(f"[LoanPredictor] Warning: Model file {self.model_path} not found.")

        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r") as f:
                self.metadata = json.load(f)
            print(f"[LoanPredictor] Metadata successfully loaded from {self.metadata_path}")
        else:
            self.metadata = {}

    def predict_single(self, input_data):
        """
        Executes inference for a single applicant and provides domain-specific
        financial explanations and risk assessment.
        """
        if self.pipeline is None:
            self.load_model_and_metadata()
            if self.pipeline is None:
                raise RuntimeError("Model pipeline is not trained or loaded yet.")

        # Prepare clean single-row DataFrame
        df_input = clean_raw_input(input_data)

        # Raw features for financial health indicators
        app_inc = float(df_input['ApplicantIncome'].iloc[0])
        coapp_inc = float(df_input['CoapplicantIncome'].iloc[0])
        total_inc = app_inc + coapp_inc
        loan_amt_k = float(df_input['LoanAmount'].iloc[0]) # In thousands
        loan_term_months = float(df_input['Loan_Amount_Term'].iloc[0])
        credit_history = float(df_input['Credit_History'].iloc[0])
        prop_area = str(df_input['Property_Area'].iloc[0])

        # Financial Calculations
        emi = (loan_amt_k * 1000.0) / (loan_term_months if loan_term_months > 0 else 360)
        emi_burden_pct = (emi / total_inc * 100.0) if total_inc > 0 else 100.0
        balance_income = total_inc - emi

        # Pipeline Inference
        pred_class = int(self.pipeline.predict(df_input)[0])
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(df_input)[0]
            prob_approved = float(probs[1])
            prob_rejected = float(probs[0])
        else:
            prob_approved = 1.0 if pred_class == 1 else 0.0
            prob_rejected = 1.0 - prob_approved

        is_eligible = bool(pred_class == 1)
        confidence = prob_approved if is_eligible else prob_rejected
        confidence_pct = round(confidence * 100.0, 1)

        # Interpretability & Factor Analysis
        factors = []
        recommendations = []

        # 1. Credit History Impact
        if credit_history == 1.0:
            factors.append({
                "name": "Credit History",
                "status": "Positive",
                "icon": "bi-check-circle-fill",
                "color": "success",
                "description": "Applicant has a clean credit track record meeting institutional lending guidelines."
            })
        else:
            factors.append({
                "name": "Credit History",
                "status": "High Risk",
                "icon": "bi-exclamation-triangle-fill",
                "color": "danger",
                "description": "No verified credit history or prior default detected. Institutional risk score is elevated."
            })
            recommendations.append("Resolve outstanding balances and establish a 6+ month positive credit repayment record.")

        # 2. Debt-to-Income / EMI Burden Impact
        if emi_burden_pct <= 35.0:
            factors.append({
                "name": "EMI Affordability",
                "status": "Healthy",
                "icon": "bi-shield-check",
                "color": "success",
                "description": f"Estimated monthly installment (${emi:,.0f}) is {emi_burden_pct:.1f}% of total household income (ideal threshold < 35%)."
            })
        elif emi_burden_pct <= 50.0:
            factors.append({
                "name": "EMI Affordability",
                "status": "Moderate",
                "icon": "bi-info-circle-fill",
                "color": "warning",
                "description": f"Estimated monthly installment (${emi:,.0f}) is {emi_burden_pct:.1f}% of total income. Within acceptable limits."
            })
        else:
            factors.append({
                "name": "EMI Affordability",
                "status": "Strained",
                "icon": "bi-exclamation-circle-fill",
                "color": "danger",
                "description": f"Estimated monthly installment (${emi:,.0f}) exceeds {emi_burden_pct:.1f}% of total monthly income."
            })
            recommendations.append("Extend the loan tenure or request a smaller loan amount to lower the monthly EMI burden below 40%.")

        # 3. Coapplicant Income Impact
        if coapp_inc > 0:
            factors.append({
                "name": "Joint Guarantee",
                "status": "Positive",
                "icon": "bi-people-fill",
                "color": "success",
                "description": f"Co-applicant provides supplementary monthly income of ${coapp_inc:,.0f}, reducing underwriting risk."
            })
        else:
            if not is_eligible:
                recommendations.append("Consider adding an earning co-applicant (spouse or family member) to boost loan approval eligibility.")

        # 4. Property Area Factor
        if prop_area == "Semiurban":
            factors.append({
                "name": "Property Location",
                "status": "Favorable",
                "icon": "bi-geo-alt-fill",
                "color": "success",
                "description": "Semiurban property collateral holds historically higher institutional loan recovery and approval rates."
            })

        # Default positive recommendations
        if is_eligible and not recommendations:
            recommendations.append("Maintain existing liquidity and refrain from opening new credit card accounts before final loan disbursement.")
            recommendations.append("Ensure official salary slips and tax returns for the past 2 financial years are ready for underwriting verification.")

        return {
            "is_eligible": is_eligible,
            "status_label": "Approved / Eligible" if is_eligible else "Rejected / Ineligible",
            "status_class": "success" if is_eligible else "danger",
            "confidence": confidence_pct,
            "probability_approved": round(prob_approved * 100.0, 1),
            "probability_rejected": round(prob_rejected * 100.0, 1),
            "model_used": self.metadata.get("best_model_name", "Ensemble Classifier"),
            "financials": {
                "applicant_income": f"${app_inc:,.0f}",
                "coapplicant_income": f"${coapp_inc:,.0f}",
                "total_income": f"${total_inc:,.0f}",
                "loan_amount": f"${loan_amt_k * 1000:,.0f}",
                "loan_term": f"{int(loan_term_months)} months ({round(loan_term_months/12, 1)} yrs)",
                "monthly_emi": f"${emi:,.0f}",
                "balance_income": f"${balance_income:,.0f}",
                "emi_burden_pct": f"{emi_burden_pct:.1f}%"
            },
            "factors": factors,
            "recommendations": recommendations
        }

    def predict_batch(self, df_raw):
        """
        Performs batch inference on a pandas DataFrame and adds prediction columns.
        """
        if self.pipeline is None:
            self.load_model_and_metadata()
            if self.pipeline is None:
                raise RuntimeError("Model pipeline is not trained or loaded yet.")

        df = df_raw.copy()
        preds = self.pipeline.predict(df)
        probs = self.pipeline.predict_proba(df)[:, 1] if hasattr(self.pipeline, "predict_proba") else preds

        df['Prediction'] = ['Approved' if p == 1 else 'Rejected' for p in preds]
        df['Approval_Probability'] = [f"{round(prob * 100.0, 1)}%" for prob in probs]
        df['Risk_Category'] = [
            'Low Risk' if prob >= 0.75 else ('Moderate Risk' if prob >= 0.50 else 'High Risk')
            for prob in probs
        ]

        total = len(df)
        approved_count = int(np.sum(preds == 1))
        rejected_count = int(np.sum(preds == 0))
        approval_rate = round((approved_count / total * 100.0), 1) if total > 0 else 0

        summary = {
            "total_records": total,
            "approved_count": approved_count,
            "rejected_count": rejected_count,
            "approval_rate": f"{approval_rate}%"
        }

        return df, summary
