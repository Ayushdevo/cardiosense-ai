"""Safety-first triage tiering combining model score, SQI, conformal set, and HR bounds."""

from __future__ import annotations

from typing import List

from cardiosense.clinical.schema import TriageDecision


def compute_triage_decision(
    *,
    result: str,
    probability_abnormal: float,
    sqi_score: float,
    conformal_set_size: int = 1,
    heart_rate_bpm: int | None = None,
    is_ood: bool = False,
) -> TriageDecision:
    """Assign a non-diagnostic review tier prioritizing safety and deferral."""
    reasons: List[str] = []

    if sqi_score < 0.40:
        reasons.append(f"Signal quality is poor/unusable (SQI={sqi_score:.2f}).")
        return TriageDecision(
            tier="reacquire_signal",
            label="Re-acquire Signal",
            action="Recording quality is insufficient for reliable automated screening. Re-record with reduced noise.",
            reasons=reasons,
        )

    if is_ood:
        reasons.append("Signal features fall outside expected reference distribution.")
    if conformal_set_size != 1:
        reasons.append(f"Conformal prediction set is ambiguous (size={conformal_set_size}).")
    if heart_rate_bpm is not None and (heart_rate_bpm < 45 or heart_rate_bpm > 130):
        reasons.append(f"Extreme estimated heart rate ({heart_rate_bpm} BPM) warrants human confirmation.")

    if result == "Abnormal" and probability_abnormal >= 0.85 and not is_ood:
        reasons.append(f"High model abnormality score ({probability_abnormal:.2f}).")
        return TriageDecision(
            tier="priority_review",
            label="Priority Human Review",
            action="Experimental model flagged high abnormality likelihood. Seek timely review by a qualified clinician.",
            reasons=reasons,
        )

    if result == "Abnormal" or conformal_set_size != 1 or is_ood or (heart_rate_bpm is not None and (heart_rate_bpm < 50 or heart_rate_bpm > 110)):
        if result == "Abnormal":
            reasons.append(f"Model predicted Abnormal ({probability_abnormal:.2f}).")
        return TriageDecision(
            tier="clinician_review",
            label="Human Review Recommended",
            action="Automated result contains abnormal or uncertain findings; confirm with a qualified clinician.",
            reasons=reasons,
        )

    reasons.append("Adequate signal quality with confident Normal model output.")
    return TriageDecision(
        tier="routine",
        label="Routine / No High-Risk Flag",
        action="No experimental abnormality flag triggered, but screening does not rule out cardiac conditions.",
        reasons=reasons,
    )
