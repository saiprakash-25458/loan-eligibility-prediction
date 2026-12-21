"""
Data Preprocessing and Feature Engineering Module for Loan Eligibility Prediction.
Includes scikit-learn compatible transformer for custom feature engineering.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Transformer that derives domain-specific loan features:
    - Total_Income = ApplicantIncome + CoapplicantIncome
    - EMI = (LoanAmount * 1000) / Loan_Amount_Term
    - Balance_Income = Total_Income - EMI
    - Loan_to_Income_Ratio = (LoanAmount * 1000) / (Total_Income + 1)
    - Log transforms for skewed monetary values
    """

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Create a deep copy to avoid modifying original dataframe
        df = X.copy()

        # Fill potential NaNs in numerical inputs before calculating ratios
        app_inc = pd.to_numeric(df['ApplicantIncome'], errors='coerce').fillna(0)
        coapp_inc = pd.to_numeric(df['CoapplicantIncome'], errors='coerce').fillna(0)
        loan_amt = pd.to_numeric(df['LoanAmount'], errors='coerce').fillna(0)
        loan_term = pd.to_numeric(df['Loan_Amount_Term'], errors='coerce').fillna(360)
        loan_term = loan_term.apply(lambda x: 360.0 if x <= 0 or pd.isna(x) else float(x))

        # 1. Total Income
        df['Total_Income'] = app_inc + coapp_inc

        # 2. EMI: Approximate monthly installment (LoanAmount is in thousands)
        df['EMI'] = (loan_amt * 1000.0) / loan_term

        # 3. Balance Income: Leftover income after paying monthly EMI
        df['Balance_Income'] = df['Total_Income'] - df['EMI']

        # 4. Debt to Income / Loan to Income Ratio
        df['Loan_to_Income_Ratio'] = (loan_amt * 1000.0) / (df['Total_Income'] + 1.0)

        # 5. Log Transformations to normalize skewed distributions
        df['log_ApplicantIncome'] = np.log1p(np.maximum(app_inc, 0))
        df['log_CoapplicantIncome'] = np.log1p(np.maximum(coapp_inc, 0))
        df['log_LoanAmount'] = np.log1p(np.maximum(loan_amt, 0))
        df['log_Total_Income'] = np.log1p(np.maximum(df['Total_Income'], 0))

        # Clean dependents format (e.g. '3+' -> '3')
        if 'Dependents' in df.columns:
            df['Dependents'] = df['Dependents'].astype(str).str.replace('+', '', regex=False).str.strip()
            df['Dependents'] = df['Dependents'].replace({'nan': '0', 'None': '0', '': '0'})

        # Clean Credit_History (ensure string or numeric categorical)
        if 'Credit_History' in df.columns:
            df['Credit_History'] = pd.to_numeric(df['Credit_History'], errors='coerce').fillna(1.0).astype(str)

        return df


def get_preprocessor():
    """
    Returns an unfitted ColumnTransformer pipeline for preprocessing.
    Numeric Pipeline: Imputation (median) -> Standardization (StandardScaler)
    Categorical Pipeline: Imputation (most frequent) -> One-Hot Encoding
    """
    numeric_features = [
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Loan_Amount_Term',
        'Total_Income',
        'EMI',
        'Balance_Income',
        'Loan_to_Income_Ratio',
        'log_ApplicantIncome',
        'log_CoapplicantIncome',
        'log_LoanAmount',
        'log_Total_Income'
    ]

    categorical_features = [
        'Gender',
        'Married',
        'Dependents',
        'Education',
        'Self_Employed',
        'Credit_History',
        'Property_Area'
    ]

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, numeric_features),
            ('cat', cat_transformer, categorical_features)
        ],
        remainder='drop'
    )

    return preprocessor


def build_full_pipeline(classifier):
    """
    Builds an end-to-end scikit-learn Pipeline incorporating:
    1. Feature Engineering (LoanFeatureEngineer)
    2. ColumnTransformer (Imputation + Scaling + OneHotEncoding)
    3. Classification Estimator
    """
    full_pipeline = Pipeline(steps=[
        ('feature_engineer', LoanFeatureEngineer()),
        ('preprocessor', get_preprocessor()),
        ('classifier', classifier)
    ])
    return full_pipeline


def clean_raw_input(data_dict):
    """
    Converts and sanitizes a single application dictionary from a web form or API
    into a valid pandas DataFrame for the pipeline.
    """
    # Required keys with sensible defaults
    clean_record = {
        'Gender': str(data_dict.get('Gender', 'Male')).strip().capitalize(),
        'Married': str(data_dict.get('Married', 'Yes')).strip().capitalize(),
        'Dependents': str(data_dict.get('Dependents', '0')).replace('+', '').strip(),
        'Education': str(data_dict.get('Education', 'Graduate')).strip().capitalize(),
        'Self_Employed': str(data_dict.get('Self_Employed', 'No')).strip().capitalize(),
        'ApplicantIncome': float(data_dict.get('ApplicantIncome', 5000.0) or 0.0),
        'CoapplicantIncome': float(data_dict.get('CoapplicantIncome', 0.0) or 0.0),
        'LoanAmount': float(data_dict.get('LoanAmount', 150.0) or 0.0),
        'Loan_Amount_Term': float(data_dict.get('Loan_Amount_Term', 360.0) or 360.0),
        'Credit_History': float(data_dict.get('Credit_History', 1.0) if data_dict.get('Credit_History') is not None else 1.0),
        'Property_Area': str(data_dict.get('Property_Area', 'Urban')).strip().capitalize()
    }

    return pd.DataFrame([clean_record])
