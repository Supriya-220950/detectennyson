import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from risk_analyzer import analyze_scam_risk
from train_model import MODELS_DIR, preprocess_text, train_and_evaluate

app = Flask(__name__)

MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

SAMPLE_POSTINGS = [
    {
        "id": "legit_swe_intern",
        "label": "Legitimate: Software Engineering Intern",
        "category": "Legitimate",
        "text": (
            "Company: Northstar Cloud Systems (https://northstarcloud.example.com). "
            "Role: Software Engineering Intern. Work Mode: Hybrid (3 days onsite, 2 days remote). "
            "Compensation: $28 - $32/hour. Responsibilities: Build and test REST API endpoints in Python and Flask, "
            "participate in code reviews, and collaborate with senior engineers on sprint deliverables. "
            "Requirements: Enrolled in a Computer Science or related degree program, familiarity with Git, Python, and SQL. "
            "Interview process includes a 30-minute recruiter screen, a technical assessment, and a final team interview. "
            "No fees are ever charged during hiring. Contact: careers@northstarcloud.example.com."
        ),
    },
    {
        "id": "legit_data_analyst",
        "label": "Legitimate: Junior Data Analyst",
        "category": "Legitimate",
        "text": (
            "Company: BlueRidge Analytics (https://blueridgeanalytics.example.com). "
            "Role: Junior Data Analyst. Work Mode: Remote within the US. "
            "Compensation: $68,000 - $76,000/year with standard health and 401(k) benefits. "
            "Responsibilities: Clean and analyze product telemetry using Pandas and SQL, build weekly KPI dashboards, "
            "and present findings to product managers. Requirements: Bachelor's degree or equivalent experience in "
            "analytics, statistics, or computer science; proficiency in SQL, Excel, and Python. "
            "Qualified candidates complete a recruiter phone screen followed by a structured panel interview. "
            "Apply via our careers portal or email talent@blueridgeanalytics.example.com."
        ),
    },
    {
        "id": "scam_registration_fee",
        "label": "Scam: Registration Fee & Deposit",
        "category": "Suspicious",
        "text": (
            "Role: Remote Administrative & Portal Coordinator. Work from anywhere with flexible hours. "
            "Duties include simple online tasks and assisting management as needed. "
            "A refundable registration fee of $99 is required to activate your employee portal and training kit, "
            "plus a $150 security deposit for laptop shipping before onboarding. "
            "URGENT HIRING! Apply today before spots fill up. Contact via personal Gmail only."
        ),
    },
    {
        "id": "scam_fake_wfh",
        "label": "Scam: Fake Work-From-Home Offer",
        "category": "Suspicious",
        "text": (
            "Role: Work From Home Package Inspection & Data Entry Clerk. "
            "Immediate start, no resume or experience required! No interview—instant onboarding today. "
            "You will handle miscellaneous administrative tasks and receive a check to deposit into your personal bank account "
            "to pay our equipment vendor. Message our hiring manager on WhatsApp or Telegram immediately."
        ),
    },
    {
        "id": "scam_unrealistic_salary",
        "label": "Scam: Unrealistic Salary Promise",
        "category": "Suspicious",
        "text": (
            "Earn $4,500 per week working just 1 hour a day from your phone! "
            "Make $650 daily with minimal effort and huge bonuses—no experience or degree needed. "
            "Guaranteed job placement with $12,000 monthly pay! "
            "Act now! Limited time offer—reply within 2 hours on Telegram to claim your spot."
        ),
    },
    {
        "id": "scam_internship",
        "label": "Scam: Suspicious Internship Offer",
        "category": "Suspicious",
        "text": (
            "Exclusive Guaranteed Software Internship offering $3,500/week stipend. "
            "No interview required—skip the interview by completing onboarding today! "
            "To verify your identity and set up direct deposit, send your bank account number, "
            "routing number, SSN, and a photo of your ID. "
            "A $75 processing fee is required to lock in your internship certificate."
        ),
    },
]


def load_artifacts():
    """Load trained model, vectorizer, and metrics; train automatically if missing."""
    if not (MODEL_PATH.exists() and VECTORIZER_PATH.exists() and METRICS_PATH.exists()):
        train_and_evaluate()

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, vectorizer, metrics


MODEL, VECTORIZER, METRICS = load_artifacts()


def run_prediction(job_description: str) -> dict:
    """Run TF-IDF + ML classification and combine with rule-based risk analysis."""
    cleaned = preprocess_text(job_description)
    if not cleaned:
        raise ValueError("Job description must contain readable text.")

    features = VECTORIZER.transform([cleaned])
    pred_class = int(MODEL.predict(features)[0])

    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(features)[0]
        fraud_prob = float(probs[1])
        predicted_conf = float(probs[pred_class])
    else:
        fraud_prob = 1.0 if pred_class == 1 else 0.0
        predicted_conf = 1.0

    risk_report = analyze_scam_risk(
        text=job_description,
        ml_prediction=pred_class,
        ml_fraud_confidence=fraud_prob,
    )

    return {
        "prediction": "Fraudulent" if pred_class == 1 else "Legitimate",
        "prediction_label": pred_class,
        "model_confidence": round(predicted_conf * 100, 1),
        "best_model": METRICS.get("best_model", "Trained Classifier"),
        "is_synthetic_demo": METRICS.get("is_synthetic_demo", True),
        **risk_report,
    }


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        metrics=METRICS,
        samples=SAMPLE_POSTINGS,
        error=None,
        job_description="",
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    job_description = (request.form.get("job_description") or "").strip()
    if len(job_description) < 15:
        return (
            render_template(
                "index.html",
                metrics=METRICS,
                samples=SAMPLE_POSTINGS,
                error="Please enter a job or internship description (at least 15 characters) to analyze.",
                job_description=job_description,
            ),
            400,
        )

    try:
        result = run_prediction(job_description)
    except ValueError as exc:
        return (
            render_template(
                "index.html",
                metrics=METRICS,
                samples=SAMPLE_POSTINGS,
                error=str(exc),
                job_description=job_description,
            ),
            400,
        )

    return render_template(
        "result.html",
        result=result,
        job_description=job_description,
        metrics=METRICS,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    job_description = (payload.get("job_description") or request.form.get("job_description") or "").strip()

    if not job_description:
        return jsonify({"error": "The 'job_description' field is required and cannot be empty."}), 400
    if len(job_description) < 15:
        return jsonify({"error": "Please provide at least 15 characters for meaningful analysis."}), 400

    try:
        result = run_prediction(job_description)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result), 200


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify(METRICS), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
