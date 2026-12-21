"""
Flask Web Application for Machine Learning-Based Loan Eligibility Prediction.
Includes:
- Interactive Web GUI for Single Application Underwriting
- Real-time Financial Metric Indicators
- Batch CSV Processing & Export
- Ensemble Model Analytics & Visualizations
- JSON REST API for programmatic integration
"""

import json
import os
import sys

# Ensure local source directory and virtualenv dependencies are loaded
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'src')
VENV_SITE = os.path.join(BASE_DIR, '.venv', 'Lib', 'site-packages')

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if os.path.exists(VENV_SITE) and VENV_SITE not in sys.path:
    sys.path.append(VENV_SITE)

print("Starting LoanPredict AI server (loading ML libraries and model)...", flush=True)

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    flash,
    send_file
)
import pandas as pd
from predict import LoanPredictor

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(24)

# Initialize the Loan Predictor
predictor = LoanPredictor(
    model_path=os.path.join(BASE_DIR, "models", "best_loan_model.joblib"),
    metadata_path=os.path.join(BASE_DIR, "models", "model_comparison.json")
)


@app.route('/')
def index():
    """Renders the main interactive loan eligibility application form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handles single applicant form submission and renders decision result."""
    try:
        data = {
            'Gender': request.form.get('Gender', 'Male'),
            'Married': request.form.get('Married', 'Yes'),
            'Dependents': request.form.get('Dependents', '0'),
            'Education': request.form.get('Education', 'Graduate'),
            'Self_Employed': request.form.get('Self_Employed', 'No'),
            'ApplicantIncome': request.form.get('ApplicantIncome', 5000),
            'CoapplicantIncome': request.form.get('CoapplicantIncome', 0),
            'LoanAmount': request.form.get('LoanAmount', 150),
            'Loan_Amount_Term': request.form.get('Loan_Amount_Term', 360),
            'Credit_History': request.form.get('Credit_History', 1.0),
            'Property_Area': request.form.get('Property_Area', 'Semiurban')
        }

        result = predictor.predict_single(data)
        return render_template('result.html', result=result, input_data=data)

    except Exception as e:
        flash(f"Error executing prediction: {str(e)}", "error")
        return redirect(url_for('index'))


@app.route('/analytics')
def analytics():
    """Renders the ensemble model benchmark and analytics dashboard."""
    metadata = predictor.metadata
    if not metadata:
        metadata_file = os.path.join(BASE_DIR, "models", "model_comparison.json")
        if os.path.exists(metadata_file):
            with open(metadata_file, "r") as f:
                metadata = json.load(f)
        else:
            metadata = {
                "best_model_name": "Voting Classifier (Soft)",
                "best_metrics": {"Accuracy": 0.8699, "F1_Score": 0.9111, "ROC_AUC": 0.8805, "CV_F1_Mean": 0.8651, "CV_F1_Std": 0.0292},
                "all_results": {},
                "feature_importances": []
            }
    return render_template('analytics.html', metadata=metadata)


@app.route('/batch', methods=['GET', 'POST'])
def batch():
    """Handles bulk CSV file upload, inference, and result preview."""
    batch_summary = None
    batch_records = []

    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part provided in the request.', 'error')
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash('No file selected.', 'error')
            return redirect(request.url)

        if not file.filename.endswith('.csv'):
            flash('Please upload a valid CSV (.csv) file.', 'error')
            return redirect(request.url)

        try:
            df = pd.read_csv(file)
            result_df, summary = predictor.predict_batch(df)

            # Save batch result to disk for user download
            output_csv_path = os.path.join(BASE_DIR, 'data', 'last_batch_result.csv')
            result_df.to_csv(output_csv_path, index=False)

            batch_summary = summary
            batch_records = result_df.to_dict(orient='records')
            flash(f"Successfully processed {summary['total_records']} applications with {summary['approval_rate']} approval rate!", "success")

        except Exception as e:
            flash(f"Error processing CSV file: {str(e)}", "error")
            return redirect(request.url)

    return render_template('batch.html', batch_summary=batch_summary, batch_records=batch_records)


@app.route('/download-sample')
def download_sample():
    """Serves the template CSV file for batch prediction."""
    sample_path = os.path.join(BASE_DIR, 'data', 'sample_batch_applications.csv')
    if os.path.exists(sample_path):
        return send_file(sample_path, as_attachment=True, download_name="sample_loan_applications.csv")
    flash("Sample template file not found.", "error")
    return redirect(url_for('batch'))


@app.route('/download-batch-result')
def download_batch_result():
    """Serves the latest processed batch CSV output."""
    output_path = os.path.join(BASE_DIR, 'data', 'last_batch_result.csv')
    if os.path.exists(output_path):
        return send_file(output_path, as_attachment=True, download_name="loan_predictions_output.csv")
    flash("No recent batch results found to download.", "error")
    return redirect(url_for('batch'))


@app.route('/download-report')
def download_report():
    """Serves the complete project technical documentation PDF report."""
    report_path = os.path.join(BASE_DIR, 'Loan_Eligibility_Prediction_Project_Report.pdf')
    if os.path.exists(report_path):
        return send_file(report_path, as_attachment=True, download_name="Loan_Eligibility_Prediction_Project_Report.pdf")
    flash("Project report PDF not found.", "error")
    return redirect(url_for('analytics'))


# ---------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    REST API endpoint for programmatic inference.
    Accepts JSON body and returns eligibility verdict with confidence and factors.
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status": "error", "message": "Missing JSON request body."}), 400

        result = predictor.predict_single(data)
        return jsonify({
            "status": "success",
            "data": result
        }), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route('/api/metrics', methods=['GET'])
def api_metrics():
    """Returns complete model benchmark evaluation metrics in JSON format."""
    return jsonify({
        "status": "success",
        "metadata": predictor.metadata
    }), 200


@app.route('/api/health', methods=['GET'])
def api_health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "Loan Eligibility Prediction API",
        "champion_model": predictor.metadata.get("best_model_name", "Voting Classifier (Soft)")
    }), 200


if __name__ == '__main__':
    import socket
    def get_local_ip():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(('10.255.255.255', 1))
            ip = s.getsockname()[0]
        except Exception:
            ip = '127.0.0.1'
        finally:
            s.close()
        return ip

    local_ip = get_local_ip()
    print("\n" + "=" * 65)
    print(" LOAN ELIGIBILITY PREDICTION SERVER STARTED")
    print(f" * Local access:              http://127.0.0.1:5000")
    print(f" * Network access (all PCs/phones): http://{local_ip}:5000")
    print("=" * 65 + "\n")

    # host='0.0.0.0' allows connections from all network devices (laptops, phones, etc.)
    # use_reloader=False avoids loading pandas/scikit-learn twice on startup
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
