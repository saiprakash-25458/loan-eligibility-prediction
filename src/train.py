"""
Training & Ensemble Model Comparison Pipeline for Loan Eligibility Prediction.
Implements:
- Logistic Regression, Decision Tree, Support Vector Machine (Baselines)
- Random Forest, Extra Trees (Bagging Ensembles)
- Gradient Boosting, AdaBoost (Boosting Ensembles)
- Voting Classifier (Soft Voting Ensemble)
- Stacking Classifier (Stacking Ensemble with Logistic Regression meta-learner)
- Rigorous Stratified Cross-Validation & Metric Evaluation
- Feature Importance extraction & Visual Plot Generation
"""

import json
import os
import sys

# Ensure both local src and venv site-packages are available
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

venv_site = os.path.abspath(os.path.join(src_dir, '..', '.venv', 'Lib', 'site-packages'))
if os.path.exists(venv_site) and venv_site not in sys.path:
    sys.path.append(venv_site)

import matplotlib
matplotlib.use('Agg') # Headless backend for web/server environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from preprocess import LoanFeatureEngineer, get_preprocessor, build_full_pipeline


def train_and_evaluate_models(data_path="data/loan_data.csv", output_dir="models", static_img_dir="static/images"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(static_img_dir, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Loading and Preparing Dataset...")
    print("=" * 60)
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")

    # Drop Loan_ID as it is merely an arbitrary identifier
    if 'Loan_ID' in df.columns:
        df = df.drop(columns=['Loan_ID'])

    # Drop rows without target value
    df = df.dropna(subset=['Loan_Status'])

    # Encode Target variable: 'Y' -> 1, 'N' -> 0
    df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})
    print(f"Target distribution:\n{df['Loan_Status'].value_counts(normalize=True).to_dict()}")

    X = df.drop(columns=['Loan_Status'])
    y = df['Loan_Status']

    # Step 2: Stratified Train/Test Split (80% train, 20% test)
    # ML Best Practice: Split BEFORE any fitting/transformations to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # Pre-transform feature data for fast cross-validation & model fitting
    feature_eng = LoanFeatureEngineer()
    preprocessor = get_preprocessor()

    # Fit transformer strictly on training data
    X_train_fe = feature_eng.fit_transform(X_train)
    X_train_proc = preprocessor.fit_transform(X_train_fe)

    X_test_fe = feature_eng.transform(X_test)
    X_test_proc = preprocessor.transform(X_test_fe)

    # Extract feature names from preprocessor for feature importance analysis
    num_cols = preprocessor.named_transformers_['num'].feature_names_in_.tolist()
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['encoder']
    cat_cols_encoded = cat_encoder.get_feature_names_out().tolist()
    all_feature_names = num_cols + cat_cols_encoded
    print(f"Total features after engineering and encoding: {len(all_feature_names)}")

    # Define Base and Ensemble Models
    models = {
        # Baselines
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42),
        "Support Vector Classifier": SVC(probability=True, kernel='rbf', C=1.0, random_state=42),

        # Ensemble Techniques
        "Random Forest (Bagging)": RandomForestClassifier(
            n_estimators=150, max_depth=6, min_samples_split=6, random_state=42
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150, max_depth=6, min_samples_split=6, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42
        ),
    }

    # Advanced Ensemble 1: Soft Voting Classifier (combines diverse best models)
    voting_clf = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(max_iter=1000, random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42))
        ],
        voting='soft'
    )
    models["Voting Classifier (Soft)"] = voting_clf

    # Advanced Ensemble 2: Stacking Classifier (Meta-Learner on base ensembles)
    stacking_clf = StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42)),
            ('et', ExtraTreesClassifier(n_estimators=150, max_depth=6, random_state=42))
        ],
        final_estimator=LogisticRegression(random_state=42),
        cv=5
    )
    models["Stacking Classifier"] = stacking_clf

    print("\n" + "=" * 60)
    print("STEP 2: Training and Evaluating Models with 5-Fold Stratified CV...")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fitted_models = {}

    for name, model in models.items():
        print(f"\n--> Training {name}...")

        # 5-Fold Stratified Cross Validation on Training Data
        cv_scores = cross_val_score(model, X_train_proc, y_train, cv=cv, scoring='f1')
        cv_f1_mean = float(np.mean(cv_scores))
        cv_f1_std = float(np.std(cv_scores))

        # Fit on whole train set and evaluate on test set
        model.fit(X_train_proc, y_train)
        fitted_models[name] = model

        y_pred = model.predict(X_test_proc)
        y_prob = model.predict_proba(X_test_proc)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred).tolist()

        results[name] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(roc_auc, 4),
            "CV_F1_Mean": round(cv_f1_mean, 4),
            "CV_F1_Std": round(cv_f1_std, 4),
            "Confusion_Matrix": cm,
            "Is_Ensemble": "Ensemble" in name or name in ["Random Forest (Bagging)", "Extra Trees", "Gradient Boosting", "AdaBoost", "Voting Classifier (Soft)", "Stacking Classifier"]
        }

        print(f"    Test Acc: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f} | CV F1: {cv_f1_mean:.4f} (+/- {cv_f1_std:.4f})")

    # Step 3: Identify the Best Ensemble Model
    # We rank based on harmonic composite score of Test F1, ROC-AUC, and CV F1
    def composite_score(item):
        m = item[1]
        return (m["F1_Score"] * 0.4) + (m["ROC_AUC"] * 0.3) + (m["CV_F1_Mean"] * 0.3)

    best_model_name = max(results.keys(), key=lambda k: composite_score((k, results[k])))
    best_estimator = fitted_models[best_model_name]
    print("\n" + "=" * 60)
    print(f"BEST PERFORMING MODEL: {best_model_name}")
    print(f"Metrics: {results[best_model_name]}")
    print("=" * 60)

    # Step 4: Build & Export the Full Self-Contained Deployment Pipeline
    # Wraps Feature Engineering + Preprocessor + Best Estimator into 1 pipeline
    full_pipeline = build_full_pipeline(best_estimator)
    # Fit the full pipeline on X_train (unprocessed) to lock in parameters
    full_pipeline.fit(X_train, y_train)

    pipeline_path = os.path.join(output_dir, "best_loan_model.joblib")
    joblib.dump(full_pipeline, pipeline_path)
    print(f"\nSaved full deployment pipeline to {pipeline_path}")

    # Step 5: Feature Importance Extraction
    feature_importances = []
    # Check if estimator has feature_importances_ (Random Forest, Gradient Boosting, Extra Trees)
    if hasattr(best_estimator, "feature_importances_"):
        raw_importances = best_estimator.feature_importances_
        for feat_name, imp in sorted(zip(all_feature_names, raw_importances), key=lambda x: x[1], reverse=True):
            feature_importances.append({"feature": feat_name, "importance": round(float(imp), 4)})
    elif hasattr(best_estimator, "coef_"):
        raw_importances = np.abs(best_estimator.coef_[0])
        for feat_name, imp in sorted(zip(all_feature_names, raw_importances), key=lambda x: x[1], reverse=True):
            feature_importances.append({"feature": feat_name, "importance": round(float(imp), 4)})
    else:
        # Default to Random Forest feature importance for explainability in ensemble models
        rf_model = fitted_models["Random Forest (Bagging)"]
        raw_importances = rf_model.feature_importances_
        for feat_name, imp in sorted(zip(all_feature_names, raw_importances), key=lambda x: x[1], reverse=True):
            feature_importances.append({"feature": feat_name, "importance": round(float(imp), 4)})

    # Step 6: Save Model Comparison & Metrics to JSON
    metadata = {
        "best_model_name": best_model_name,
        "best_metrics": results[best_model_name],
        "all_results": results,
        "feature_importances": feature_importances[:15],
        "dataset_summary": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "approval_rate": round(float(df['Loan_Status'].mean()), 4),
            "features_engineered": [
                "Total_Income (Applicant + Coapplicant)",
                "EMI (Estimated Monthly Installment)",
                "Balance_Income (Total_Income - EMI)",
                "Loan_to_Income_Ratio",
                "Log-Transformed Financial Features"
            ]
        }
    }

    metadata_path = os.path.join(output_dir, "model_comparison.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved evaluation metadata to {metadata_path}")

    # Step 7: Generate Visual Figures for Web Application
    generate_visualizations(results, best_model_name, feature_importances, df, static_img_dir)
    print(f"Generated dashboard visual charts in {static_img_dir}")

    return metadata


def generate_visualizations(results, best_model_name, feature_importances, df, static_img_dir):
    """Generates charts for the web application's Analytics dashboard."""

    # Plot 1: Model Comparison Bar Chart (Accuracy, F1-Score, ROC-AUC)
    model_names = list(results.keys())
    accs = [results[m]["Accuracy"] for m in model_names]
    f1s = [results[m]["F1_Score"] for m in model_names]
    rocs = [results[m]["ROC_AUC"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25

    plt.figure(figsize=(14, 6))
    plt.bar(x - width, accs, width, label='Accuracy', color='#3b82f6')
    plt.bar(x, f1s, width, label='F1-Score', color='#10b981')
    plt.bar(x + width, rocs, width, label='ROC-AUC', color='#8b5cf6')

    plt.ylabel('Score (0 - 1.0)', fontsize=12)
    plt.title('Performance Comparison Across All ML Models & Ensemble Techniques', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(x, model_names, rotation=25, ha='right', fontsize=10)
    plt.ylim(0.5, 1.0)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(static_img_dir, "model_comparison.png"), dpi=200)
    plt.close()

    # Plot 2: Confusion Matrix Heatmap for Best Model
    best_cm = np.array(results[best_model_name]["Confusion_Matrix"])
    plt.figure(figsize=(6, 5))
    plt.imshow(best_cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix: {best_model_name}', fontsize=13, fontweight='bold', pad=12)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Rejected (0)', 'Approved (1)'], fontsize=10)
    plt.yticks(tick_marks, ['Rejected (0)', 'Approved (1)'], fontsize=10)

    # Add text annotations inside cells
    thresh = best_cm.max() / 2.
    for i in range(best_cm.shape[0]):
        for j in range(best_cm.shape[1]):
            plt.text(j, i, format(best_cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if best_cm[i, j] > thresh else "black",
                     fontsize=14, fontweight='bold')

    plt.ylabel('Actual Label', fontsize=11)
    plt.xlabel('Predicted Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(static_img_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # Plot 3: Top Feature Importances
    if feature_importances:
        top_feats = feature_importances[:10]
        f_names = [f["feature"] for f in reversed(top_feats)]
        f_vals = [f["importance"] for f in reversed(top_feats)]

        plt.figure(figsize=(9, 6))
        bars = plt.barh(f_names, f_vals, color='#0284c7')
        plt.xlabel('Relative Importance / Weight', fontsize=11)
        plt.title('Top 10 Most Influential Features for Loan Approval', fontsize=13, fontweight='bold', pad=12)
        plt.grid(axis='x', linestyle='--', alpha=0.5)
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
                     va='center', fontsize=9, color='#1e293b')
        plt.tight_layout()
        plt.savefig(os.path.join(static_img_dir, "feature_importance.png"), dpi=200)
        plt.close()

    # Plot 4: Domain & EDA Insights (Credit History & Property Area approval rates)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Credit History vs Loan Status
    credit_approval = df.groupby('Credit_History')['Loan_Status'].mean()
    axes[0].bar(['No Credit / Default (0.0)', 'Good Credit History (1.0)'], credit_approval.values, color=['#ef4444', '#10b981'], width=0.5)
    axes[0].set_ylabel('Approval Probability', fontsize=11)
    axes[0].set_title('Loan Approval Rate by Credit History', fontsize=12, fontweight='bold')
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)
    for i, v in enumerate(credit_approval.values):
        axes[0].text(i, v + 0.03, f"{v*100:.1f}%", ha='center', fontweight='bold')

    # Property Area vs Loan Status
    prop_approval = df.groupby('Property_Area')['Loan_Status'].mean()
    axes[1].bar(prop_approval.index, prop_approval.values, color=['#6366f1', '#06b6d4', '#f59e0b'], width=0.5)
    axes[1].set_ylabel('Approval Probability', fontsize=11)
    axes[1].set_title('Loan Approval Rate by Property Area', fontsize=12, fontweight='bold')
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)
    for i, v in enumerate(prop_approval.values):
        axes[1].text(i, v + 0.03, f"{v*100:.1f}%", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(static_img_dir, "eda_distributions.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    train_and_evaluate_models()
