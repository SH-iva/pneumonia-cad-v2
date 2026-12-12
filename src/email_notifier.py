"""Constrained, Opt-In Email Notification Service (Problem Statement #12)."""

from __future__ import annotations

import os
import re
import smtplib
from email.message import EmailMessage
from typing import Dict, Optional

from src.safety import MANDATORY_DISCLAIMER, check_text_safety

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def validate_email_address(address: str) -> bool:
    return bool(_EMAIL_RE.match(address.strip()))


def compose_safe_result_email(
    recipient_email: str,
    case_tag: str,
    screening_payload: Dict[str, object],
    safety_acknowledged: bool,
) -> EmailMessage:
    """
    Build a strictly constrained, research-framed email summary.
    Refuses to compose if recipient is invalid, safety disclaimer is unacknowledged,
    or any unsafe medical advice phrase is detected.
    """
    if not safety_acknowledged:
        raise ValueError("Explicit safety acknowledgment is required before sending result emails.")
    if not validate_email_address(recipient_email):
        raise ValueError(f"Invalid recipient email address: {recipient_email}")

    probs = screening_payload["probabilities"]
    safe_case = re.sub(r"[^A-Za-z0-9_\- ]", "", case_tag).strip()[:64] or "CXR-RESEARCH"

    body = (
        f"AUTOMATED CHEST X-RAY RESEARCH SUMMARY\n"
        f"======================================\n"
        f"Case Tag: {safe_case}\n"
        f"Model: {screening_payload['model_used']}\n"
        f"Screening Status: {screening_payload['screening_status']}\n"
        f"Top Predicted Class: {screening_payload['top_predicted_class']}\n\n"
        f"Calibrated Class Probabilities:\n"
        f"  - Normal:              {probs['Normal']:.1%}\n"
        f"  - Pneumonia-Bacterial: {probs['Pneumonia-Bacterial']:.1%}\n"
        f"  - Pneumonia-Viral:     {probs['Pneumonia-Viral']:.1%}\n\n"
        f"Combined Pneumonia Score: {screening_payload['pneumonia_combined_probability']:.1%} "
        f"(Recall-Focused Threshold: {screening_payload['screening_threshold']:.0%})\n\n"
        f"Guidance:\n{screening_payload['recommended_next_step']}\n\n"
        f"MANDATORY CLINICAL SAFETY DISCLAIMER:\n{MANDATORY_DISCLAIMER}\n"
    )

    is_safe, violations = check_text_safety(body)
    if not is_safe:
        raise RuntimeError(f"Email blocked by clinical safety guardrail: {violations}")

    msg = EmailMessage()
    msg["Subject"] = f"[Research Prototype — Not Diagnostic] CXR Screening Summary ({safe_case})"
    msg["From"] = os.environ.get("SMTP_FROM_EMAIL", "noreply-research@pneumonia-cad.local")
    msg["To"] = recipient_email.strip()
    msg.set_content(body)
    return msg


def send_result_email(
    recipient_email: str,
    case_tag: str,
    screening_payload: Dict[str, object],
    safety_acknowledged: bool,
    dry_run: Optional[bool] = None,
) -> Dict[str, object]:
    """
    Send the constrained research summary via SMTP (TLS) or return a dry-run preview
    when SMTP credentials are not configured or dry_run=True.
    """
    msg = compose_safe_result_email(
        recipient_email=recipient_email,
        case_tag=case_tag,
        screening_payload=screening_payload,
        safety_acknowledged=safety_acknowledged,
    )

    smtp_host = os.environ.get("SMTP_HOST", "")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "")
    smtp_pass = os.environ.get("SMTP_PASSWORD", "")

    use_dry_run = dry_run if dry_run is not None else (not bool(smtp_host and smtp_user and smtp_pass))
    if use_dry_run:
        return {
            "status": "dry_run_validated",
            "to": msg["To"],
            "subject": msg["Subject"],
            "preview": msg.get_content(),
        }

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)

    return {"status": "sent", "to": msg["To"], "subject": msg["Subject"]}
