import re
from typing import Any


def _find_first_match(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def analyze_scam_risk(
    text: str,
    ml_prediction: int,
    ml_fraud_confidence: float,
) -> dict[str, Any]:
    """
    Evaluate rule-based scam indicators and combine them transparently with
    the ML classifier output into a 0-100 risk score (not a calibrated probability).
    """
    raw_text = (text or "").strip()
    lower = raw_text.lower()

    red_flags: list[dict[str, Any]] = []
    raw_rule_points = 0

    def add_flag(
        flag_id: str,
        title: str,
        weight: int,
        severity: str,
        reason: str,
        evidence: str | None = None,
    ) -> None:
        nonlocal raw_rule_points
        raw_rule_points += weight
        red_flags.append(
            {
                "id": flag_id,
                "title": title,
                "weight": weight,
                "severity": severity,
                "reason": reason,
                "evidence": evidence,
            }
        )

    # 1. Registration fees or payment requests
    fee_match = _find_first_match(
        [
            r"\b(registration|processing|onboarding|training|application|activation|portal)\s+fee\b",
            r"\bpay\s+(a\s+)?(\$?\d+|fee|upfront|for\s+training)\b",
            r"\b(credit\s*card|wire\s+transfer|gift\s*card|crypto\s+payment)\b",
        ],
        lower,
    )
    if fee_match:
        add_flag(
            "registration_fee",
            "Registration Fee or Payment Request",
            24,
            "High",
            "Legitimate employers never ask candidates to pay registration, training, or onboarding fees.",
            fee_match,
        )

    # 2. Requests for security deposits
    deposit_match = _find_first_match(
        [
            r"\bsecurity\s+deposit\b",
            r"\brefundable\s+(deposit|fee)\b",
            r"\bdeposit\s+(for|before)\s+(laptop|equipment|shipping|software|onboarding)\b",
            r"\bdeposit\s+(a\s+)?check\b",
        ],
        lower,
    )
    if deposit_match:
        add_flag(
            "security_deposit",
            "Security Deposit or Check-Cashing Request",
            22,
            "High",
            "Requests for equipment deposits or depositing checks and wiring funds are classic job scam tactics.",
            deposit_match,
        )

    # 3. Guaranteed jobs without interviews
    no_interview_match = _find_first_match(
        [
            r"\b(no|without(\s+any)?|skip(\s+the)?)\s+interview\b",
            r"\bguaranteed\s+(job|placement|offer|position|internship|income)\b",
            r"\binstant\s+(onboarding|hiring|offer|selection)\b",
            r"\bno\s+(resume|experience|background\s+check)\s+(needed|required)\b",
        ],
        lower,
    )
    if no_interview_match:
        add_flag(
            "no_interview",
            "Guaranteed Job / No Interview Required",
            18,
            "High",
            "Skipping standard interviews or guaranteeing placement is a strong indicator of fraudulent recruiting.",
            no_interview_match,
        )

    # 4. Unrealistically high salary promises
    salary_match = _find_first_match(
        [
            r"\$\s*([3-9]\d{2}|[1-9],?\d{3,})\s*(/|per|a)?\s*(day|daily|week|weekly)\b",
            r"\$\s*([89],?\d{3}|[1-9]\d,?\d{3})\s*(/|per|a)?\s*(month|monthly)\b",
            r"\$\s*([1-9]\d{2,})\s*(/|per|an)?\s*(hour|hr|hourly)\b",
            r"\bearn\s+\$?\d{3,}\s*(a|per)?\s*(day|week)\b",
            r"\bmake\s+\$?\d{3,}\s*(daily|weekly|per\s+day|per\s+week)\b",
            r"\b(1\s+hour\s+a\s+day|minimal\s+effort|huge\s+bonuses)\b",
        ],
        lower,
    )
    if salary_match:
        add_flag(
            "unrealistic_salary",
            "Unrealistically High Pay Promise",
            14,
            "Medium",
            "Extraordinarily high weekly or daily pay for minimal effort often signals a scam.",
            salary_match,
        )

    # 5. Urgent application pressure
    urgency_match = _find_first_match(
        [
            r"\b(urgent\s+hiring|act\s+now|limited\s+time\s+offer|offer\s+expires)\b",
            r"\b(only\s+\d+\s+spots?\s+left|spots\s+are\s+filling\s+fast)\b",
            r"\b(apply|reply|confirm)\s+(within\s+\d+\s+hours?|immediately|today)\b",
        ],
        lower,
    )
    if urgency_match:
        add_flag(
            "urgent_pressure",
            "Urgent Application Pressure",
            10,
            "Medium",
            "Artificial urgency pressures applicants to act quickly before verifying the employer.",
            urgency_match,
        )

    # 6. Requests for sensitive personal or banking information
    sensitive_match = _find_first_match(
        [
            r"\b(bank\s+account|routing\s+number|ssn|social\s+security|passport|driver'?s?\s+license)\b",
            r"\b(photo\s+of\s+(your\s+)?id|credit\s+card\s+details|pin\s+number)\b",
        ],
        lower,
    )
    if sensitive_match:
        add_flag(
            "sensitive_info",
            "Sensitive Personal or Banking Info Requested",
            24,
            "High",
            "Asking for SSN, bank routing numbers, or ID photos before a formal verified offer is unsafe.",
            sensitive_match,
        )

    # 7. Missing company name
    has_company = (
        bool(
            re.search(
                r"\b(company|employer|organization|inc\.|llc|corp\.|ltd\.|systems|analytics|labs|technologies|solutions|group)\b",
                lower,
            )
        )
        or bool(re.search(r"\b(?:at|join)\s+[A-Z][A-Za-z0-9&.-]{2,}", raw_text))
        or bool(re.search(r"\b[a-z0-9._%+-]+@(?!gmail\.com|yahoo\.com|hotmail\.com|outlook\.com)[a-z0-9.-]+\.[a-z]{2,}\b", lower))
    ) and not bool(re.search(r"\b(undisclosed\s+employer|confidential\s+company)\b", lower))
    if not has_company:
        add_flag(
            "missing_company",
            "Missing or Undisclosed Company Name",
            8,
            "Low",
            "The posting does not clearly identify a verifiable company name.",
        )

    # 8. Missing company website or official contact details
    has_website = bool(re.search(r"(https?://\S+|www\.\S+|\b[a-z0-9.-]+\.(com|org|io|net|edu|co)\b)", lower))
    uses_informal_contact = bool(
        _find_first_match([r"\b(telegram|whatsapp|personal\s+gmail|yahoo\.com|gmail\.com)\b"], lower)
    )
    if not has_website or uses_informal_contact:
        reason = (
            "Relies on informal messaging apps or free webmail instead of an official corporate domain."
            if uses_informal_contact
            else "No official company website or verifiable corporate domain was found."
        )
        add_flag(
            "missing_contact_website",
            "Missing Official Website or Informal Contact",
            10 if uses_informal_contact else 8,
            "Medium" if uses_informal_contact else "Low",
            reason,
            "Informal contact channel" if uses_informal_contact else None,
        )

    # 9. Vague job responsibilities
    vague_match = _find_first_match(
        [
            r"\b(simple\s+online\s+tasks|miscellaneous\s+administrative|follow\s+simple\s+instructions)\b",
            r"\b(assisting\s+management\s+as\s+needed|assigned\s+daily\s+via\s+chat|exciting\s+global\s+projects)\b",
        ],
        lower,
    )
    has_concrete_skills = bool(
        re.search(
            r"\b(python|sql|javascript|java|react|flask|excel|figma|aws|git|api|testing|dashboard|analysis|degree|experience)\b",
            lower,
        )
    )
    if vague_match or (len(raw_text.split()) < 35 and not has_concrete_skills):
        add_flag(
            "vague_responsibilities",
            "Vague Job Responsibilities",
            10,
            "Medium",
            "Responsibilities lack specific technical, operational, or day-to-day deliverables.",
            vague_match or "Very brief/generic description",
        )

    rule_score = min(100, raw_rule_points)
    ml_score = round(float(ml_fraud_confidence) * 100, 1)

    # Transparent weighted combination: 55% rule-based indicators + 45% ML classifier signal
    combined_score = round(min(100.0, 0.55 * rule_score + 0.45 * ml_score))

    # Ensure critical financial/identity flags cannot be masked into a low score
    high_severity_count = sum(1 for f in red_flags if f["severity"] == "High")
    if high_severity_count >= 1 and combined_score < 55:
        combined_score = max(combined_score, 55)

    if combined_score >= 65:
        risk_level = "High"
    elif combined_score >= 35:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    is_suspicious = combined_score >= 35 or ml_prediction == 1 or high_severity_count >= 1
    status = "Suspicious" if is_suspicious else "Legitimate"

    reasons = [
        f"ML Classifier Signal: {ml_score:.1f}/100 ({'Fraudulent' if ml_prediction == 1 else 'Legitimate'} class leaning; heuristic score, not a calibrated probability).",
        f"Rule-Based Indicator Score: {rule_score}/100 across {len(red_flags)} detected indicator(s).",
    ]
    for flag in red_flags:
        evidence_note = f" [Matched: '{flag['evidence']}']" if flag.get("evidence") else ""
        reasons.append(f"+{flag['weight']} pts — {flag['title']}: {flag['reason']}{evidence_note}")

    if not red_flags:
        reasons.append("No rule-based scam indicators were triggered in the submitted text.")

    recommendations = _build_recommendations(status, red_flags)

    return {
        "risk_score": int(combined_score),
        "rule_score": int(rule_score),
        "ml_score": ml_score,
        "status": status,
        "risk_level": risk_level,
        "red_flags": red_flags,
        "reasons": reasons,
        "recommendations": recommendations,
    }


def _build_recommendations(status: str, red_flags: list[dict[str, Any]]) -> list[str]:
    recs: list[str] = []
    flag_ids = {f["id"] for f in red_flags}

    if "registration_fee" in flag_ids or "security_deposit" in flag_ids:
        recs.append("Do not send any money, buy gift cards, or deposit checks for equipment or training.")
    if "sensitive_info" in flag_ids:
        recs.append("Never share your SSN, bank account/routing numbers, or ID photos before a verified, signed offer.")
    if "missing_contact_website" in flag_ids or "missing_company" in flag_ids:
        recs.append("Independently verify the company's official website, domain email, and LinkedIn presence.")
    if "no_interview" in flag_ids or "urgent_pressure" in flag_ids:
        recs.append("Insist on a live video or phone interview with a verifiable company representative.")

    if status == "Suspicious":
        recs.append("Report suspicious postings to your university career center or job board trust & safety team.")
    else:
        recs.append("Even when a posting looks legitimate, verify the recruiter's email domain matches the official company site.")
        recs.append("Confirm interview details through the company's official careers portal before sharing personal documents.")

    return recs
