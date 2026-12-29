# Fake Job & Internship Offer Detector – NLP Scam Risk Classifier

A beginner-friendly machine learning web application built with **Python, Flask, Scikit-learn, Bootstrap 5, and Chart.js** that analyzes job descriptions and internship offers to flag potentially fraudulent postings.

---

## Project Features
- **Automatic Dataset Handling & Leakage-Free Preprocessing**: Checks `data/` for an existing CSV dataset (`description` and `label`/`fraudulent` columns). If none is found, generates a balanced synthetic demonstration dataset (`data/demo_job_postings.csv`) with 240 postings (120 legitimate, 120 fraudulent).
- **Dual-Model ML Comparison**: Trains and evaluates **Logistic Regression** and **Multinomial Naive Bayes** on Accuracy, Precision, Recall, F1-score, and Confusion Matrix, saving the best model and `TfidfVectorizer` with `joblib`.
- **Transparent Rule-Based Scam Risk Engine (0–100)**: Checks postings for 9 high-signal scam indicators (registration fees, security deposits, guaranteed/no-interview offers, unrealistic salary promises, urgent pressure, sensitive banking/ID requests, missing company name, missing/informal contact details, and vague responsibilities) and combines them with the ML classifier signal.
- **Interactive Dark Navy Dashboard**: Includes 6 one-click sample postings (legitimate jobs, registration-fee scams, fake work-from-home offers, unrealistic salary promises, and suspicious internships), loading spinner, reset button, visual risk gauge, red flag breakdown, safety recommendations, and Chart.js evaluation charts.
- **REST API Endpoints**: JSON endpoints for prediction (`POST /api/predict`) and model metrics (`GET /api/metrics`).

> **Disclaimer**: When no external real-world dataset is provided in `data/`, the classifier trains on a synthetic demonstration dataset for educational purposes. Synthetic evaluation metrics do not represent real-world generalization, and the 0–100 risk score is a heuristic indicator rather than a calibrated probability.

---

## Architecture
```text
detectify/
├── app.py                     # Flask server, web routes (/, /analyze), and JSON APIs (/api/predict, /api/metrics)
├── train_model.py             # Dataset loader/generator, text preprocessing, TF-IDF, model training & evaluation
├── risk_analyzer.py           # Rule-based scam indicator checks & combined 0-100 risk scoring
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── data/
│   └── demo_job_postings.csv  # Balanced synthetic demonstration dataset
├── models/
│   ├── best_model.joblib      # Best trained Scikit-learn classifier
│   ├── tfidf_vectorizer.joblib# Fitted TF-IDF vectorizer
│   └── metrics.json           # Model comparison metrics & confusion matrices
├── templates/
│   ├── index.html             # Landing page, analyzer form, sample buttons & Chart.js model metrics
│   └── result.html            # Prediction result, risk progress bar, red flags, reasons & recommendations
└── static/
    ├── css/style.css          # Dark navy/blue theme and status indicator styles
    └── js/main.js             # Sample loaders, validation, loading state, and Chart.js charts
```

---

## Algorithms & Scoring
1. **Text Preprocessing (`preprocess_text`)**: Handles missing values, lowercases text, strips special characters (`[^a-z0-9\s]`), and normalizes whitespace.
2. **Feature Extraction (`TfidfVectorizer`)**: Fits unigrams and bigrams (`ngram_range=(1, 2)`, `max_features=3000`, English stop words) strictly on the 80% training split to prevent data leakage.
3. **Classifiers**:
   - **Logistic Regression** (`max_iter=1000`)
   - **Multinomial Naive Bayes**
   - Evaluated on the 20% stratified test split; the higher-scoring model (by F1-score, tie-broken by accuracy) is saved.
4. **Combined Risk Score (0–100)**:
   - `combined_score = min(100, round(0.55 * rule_score + 0.45 * ml_fraud_signal))`
   - High-severity financial or identity indicators (e.g., registration fees, security deposits, SSN/banking info) enforce a minimum score floor of 55 so critical red flags are never masked.

---

## Setup Instructions (Ubuntu)
1. **Navigate to the project directory**:
   ```bash
   cd /home/user/Desktop/detectify
   ```
2. **(Optional) Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip3 install -r requirements.txt
   ```

---

## Execution Commands
1. **Train and evaluate the ML models** (generates `data/demo_job_postings.csv` if needed and saves artifacts in `models/`):
   ```bash
   python3 train_model.py
   ```
2. **Start the Flask web application**:
   ```bash
   python3 app.py
   ```
3. **Open the dashboard in your browser**:
   `http://127.0.0.1:5000`

4. **Test the JSON Prediction API**:
   ```bash
   curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"job_description": "Earn $4,500/week from home! Pay $99 registration fee today. No interview required."}'
   ```
