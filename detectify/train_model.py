import json
import os
import random
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_DATASET_PATH = DATA_DIR / "demo_job_postings.csv"


def preprocess_text(text: str) -> str:
    """Normalize job description text: lowercase, strip URLs/special chars, collapse whitespace."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_demo_dataset(seed: int = 42, samples_per_class: int = 120) -> pd.DataFrame:
    """Generate a clearly labeled, balanced synthetic demonstration dataset."""
    rng = random.Random(seed)

    legit_companies = [
        ("Northstar Cloud Systems", "https://northstarcloud.example.com", "careers@northstarcloud.example.com"),
        ("BlueRidge Analytics", "https://blueridgeanalytics.example.com", "talent@blueridgeanalytics.example.com"),
        ("Verdant Health Tech", "https://verdanthealth.example.com", "jobs@verdanthealth.example.com"),
        ("CivicGrid Software", "https://civicgrid.example.com", "recruiting@civicgrid.example.com"),
        ("Harborline Fintech", "https://harborline.example.com", "hr@harborline.example.com"),
        ("Kestrel Robotics", "https://kestrelrobotics.example.com", "people@kestrelrobotics.example.com"),
        ("Oakwood Media Labs", "https://oakwoodmedia.example.com", "hiring@oakwoodmedia.example.com"),
        ("Summit Logistics Group", "https://summitlogistics.example.com", "careers@summitlogistics.example.com"),
    ]

    legit_roles = [
        (
            "Software Engineering Intern",
            "Build and test REST API endpoints in Python and Flask, participate in code reviews, and collaborate with senior engineers on sprint deliverables.",
            "Enrolled in a Computer Science or related degree program, familiarity with Git, Python, and SQL.",
            "$25 - $32/hour",
            "Hybrid (3 days onsite, 2 days remote)",
        ),
        (
            "Data Analyst Intern",
            "Clean and analyze product telemetry using Pandas and SQL, build weekly KPI dashboards, and present findings to product managers.",
            "Coursework in statistics or data science, experience with Excel, SQL, or Python.",
            "$22 - $28/hour",
            "Remote within the US",
        ),
        (
            "Junior Frontend Developer",
            "Implement responsive UI components in HTML, CSS, JavaScript, and Bootstrap, and ensure accessibility compliance across browsers.",
            "1+ year of experience or portfolio projects demonstrating modern JavaScript and responsive layout skills.",
            "$65,000 - $78,000/year",
            "Onsite - Austin, TX",
        ),
        (
            "Product Marketing Intern",
            "Draft customer case studies, assist with webinar logistics, and track campaign conversion metrics in our CRM.",
            "Strong written communication skills and interest in B2B SaaS marketing.",
            "$20 - $24/hour",
            "Hybrid - Chicago, IL",
        ),
        (
            "QA Automation Intern",
            "Write automated integration tests for web workflows, document reproducible bug reports, and verify release candidates.",
            "Basic knowledge of Python or JavaScript and attention to detail.",
            "$23 - $27/hour",
            "Remote",
        ),
        (
            "IT Support Specialist",
            "Troubleshoot employee hardware and software tickets, manage onboarding device provisioning, and maintain internal documentation.",
            "Familiarity with Linux, macOS, and networking fundamentals.",
            "$52,000 - $62,000/year",
            "Onsite - Seattle, WA",
        ),
        (
            "UI/UX Design Intern",
            "Create wireframes and interactive prototypes, conduct usability testing sessions, and iterate on design system components.",
            "Portfolio showcasing Figma prototypes and user-centered design process.",
            "$24 - $29/hour",
            "Hybrid - Boston, MA",
        ),
        (
            "Machine Learning Intern",
            "Preprocess text datasets, train baseline classification models with Scikit-learn, and document evaluation metrics.",
            "Understanding of supervised learning, Python, and Pandas.",
            "$30 - $38/hour",
            "Remote",
        ),
    ]

    legit_processes = [
        "Interview process includes a 30-minute recruiter screen, a technical assessment, and a final team interview.",
        "Qualified candidates will complete a short portfolio review followed by two structured panel interviews.",
        "Applications are reviewed on a rolling basis. Shortlisted applicants will be invited for a phone screen and technical interview.",
        "No fees are ever charged during hiring. Apply directly through our official careers portal.",
    ]

    scam_roles = [
        "Remote Data Entry Clerk",
        "Online Package Inspection Assistant",
        "Work From Home Customer Representative",
        "Guaranteed Software Internship",
        "Virtual Financial Processing Agent",
        "Part-Time Social Media Booster",
        "Executive Personal Assistant (Remote)",
        "Crypto & Payment Verification Intern",
    ]

    scam_hooks = [
        "Earn $4,500 per week working just 1 hour a day from your phone! No experience required.",
        "Guaranteed job placement with $8,000 monthly salary and instant onboarding without any interview!",
        "Make $600 daily from home! Immediate start, no resume or background check needed.",
        "Exclusive internship offering $3,500/week stipend. Spots are filling fast—apply in the next 2 hours!",
    ]

    scam_requirements = [
        "A refundable registration fee of $99 is required to activate your employee portal and training kit.",
        "Applicants must pay a $150 security deposit for laptop shipping and software licensing before onboarding.",
        "To verify your identity and receive direct deposit, send your bank account number, routing number, SSN, and a photo of your ID.",
        "Message our hiring manager on Telegram or WhatsApp immediately and pay a small processing fee to lock in your offer.",
        "You will receive a check to deposit into your personal bank account and wire the remaining balance to our equipment vendor.",
        "No interview required—submit your credit card details for background verification and start today.",
    ]

    scam_vague = [
        "Duties include simple online tasks, handling confidential client transfers, and assisting management as needed.",
        "Flexible responsibilities assigned daily via chat. Just follow simple instructions and earn huge bonuses.",
        "Work on exciting global projects with minimal effort. Full training provided after deposit confirmation.",
        "Manage miscellaneous administrative tasks and process urgent payments for international clients.",
    ]

    scam_urgency = [
        "URGENT HIRING! Only 2 spots left—must confirm payment today or offer expires.",
        "Act now! Immediate selection for the first 10 applicants who complete registration.",
        "Limited time offer! Reply within 3 hours to claim your guaranteed position.",
        "Fast-track hiring—skip the interview by completing the onboarding fee immediately.",
    ]

    rows = []

    for i in range(samples_per_class):
        comp_name, website, email = rng.choice(legit_companies)
        role, resp, req, sal, mode = rng.choice(legit_roles)
        proc = rng.choice(legit_processes)
        desc = (
            f"Company: {comp_name} ({website}). Role: {role}. Work Mode: {mode}. "
            f"Compensation: {sal}. Responsibilities: {resp} "
            f"Requirements: {req} {proc} Contact: {email}."
        )
        rows.append(
            {
                "title": role,
                "company": comp_name,
                "description": desc,
                "label": 0,
                "label_name": "Legitimate",
                "dataset_source": "synthetic_demo",
            }
        )

    for i in range(samples_per_class):
        role = rng.choice(scam_roles)
        hook = rng.choice(scam_hooks)
        req = rng.choice(scam_requirements)
        vague = rng.choice(scam_vague)
        urg = rng.choice(scam_urgency)
        include_company = rng.random() < 0.3
        comp_str = "Global Elite Solutions (no website)" if include_company else "Undisclosed Employer"
        desc = f"Role: {role}. {hook} {vague} {req} {urg} Contact via personal Gmail or Telegram only."
        rows.append(
            {
                "title": role,
                "company": comp_str,
                "description": desc,
                "label": 1,
                "label_name": "Fraudulent",
                "dataset_source": "synthetic_demo",
            }
        )

    rng.shuffle(rows)
    return pd.DataFrame(rows)


def load_or_create_dataset() -> tuple[pd.DataFrame, str]:
    """Use an existing CSV in data/ if suitable; otherwise create the synthetic demo dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing_csvs = sorted(DATA_DIR.glob("*.csv"))
    for csv_path in existing_csvs:
        try:
            df = pd.read_csv(csv_path)
            cols = {c.lower(): c for c in df.columns}
            text_col = cols.get("description") or cols.get("text") or cols.get("job_description")
            label_col = cols.get("label") or cols.get("fraudulent") or cols.get("is_fraud")
            if text_col and label_col:
                out = pd.DataFrame()
                out["description"] = df[text_col].fillna("").astype(str)
                out["label"] = pd.to_numeric(df[label_col], errors="coerce")
                out = out.dropna(subset=["label"]).copy()
                out["label"] = out["label"].astype(int)
                if len(out) >= 20 and out["label"].nunique() == 2:
                    source_note = (
                        "synthetic_demo"
                        if csv_path.name == DEFAULT_DATASET_PATH.name
                        else f"local_csv:{csv_path.name}"
                    )
                    return out, source_note
        except Exception:
            continue

    demo_df = _build_demo_dataset()
    demo_df.to_csv(DEFAULT_DATASET_PATH, index=False)
    return demo_df[["description", "label"]], "synthetic_demo"


def train_and_evaluate() -> dict:
    """Preprocess data, train Logistic Regression and Multinomial NB, evaluate, and save best."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, dataset_source = load_or_create_dataset()
    df["description"] = df["description"].fillna("")
    df = df.dropna(subset=["label"]).copy()
    df["clean_text"] = df["description"].apply(preprocess_text)
    df = df[df["clean_text"].str.len() > 0].copy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    # Fit vectorizer strictly on training split to prevent data leakage
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
    }

    results = {}
    best_name = None
    best_model = None
    best_score = (-1.0, -1.0)

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,
        }

        if (f1, acc) > best_score:
            best_score = (f1, acc)
            best_name = name
            best_model = model

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")

    summary = {
        "dataset_source": dataset_source,
        "is_synthetic_demo": dataset_source == "synthetic_demo",
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train_raw)),
        "test_samples": int(len(X_test_raw)),
        "class_distribution": {
            "legitimate": int((df["label"] == 0).sum()),
            "fraudulent": int((df["label"] == 1).sum()),
        },
        "best_model": best_name,
        "models": results,
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    metrics = train_and_evaluate()
    print(f"Dataset source: {metrics['dataset_source']} ({metrics['total_samples']} samples)")
    print(f"Best model: {metrics['best_model']}")
    for model_name, m in metrics["models"].items():
        print(
            f"  {model_name}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, "
            f"Rec={m['recall']:.4f}, F1={m['f1_score']:.4f}, CM={m['confusion_matrix']}"
        )
