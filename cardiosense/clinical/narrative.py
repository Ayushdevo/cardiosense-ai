"""Deterministic, grounded narrative report builder (zero-hallucination template)."""

from __future__ import annotations

from typing import Dict, List

from cardiosense.clinical.schema import SAFETY_DISCLAIMER, StructuredECGReport, TriageDecision


def generate_grounded_narrative(
    *,
    result: str,
    confidence_pct: float,
    heart_rate_bpm: int | None,
    sqi_grade: str,
    sqi_score: float,
    triage: TriageDecision,
    xai_summary: str = "",
    hrv_summary: Dict[str, object] | None = None,
    intervals: Dict[str, object] | None = None,
) -> str:
    """Assemble a concise narrative strictly from verified computed measurements."""
    hr_text = f"{heart_rate_bpm} BPM" if heart_rate_bpm is not None else "unavailable"
    parts = [
        f"Experimental screening output: {result} (model score {confidence_pct:.1f}%). ",
        f"Estimated heart rate: {hr_text}. ",
        f"Signal quality: {sqi_grade} (SQI {sqi_score:.2f}/1.00). ",
        f"Triage tier: {triage.label}.",
    ]
    if hrv_summary:
        rmssd = hrv_summary.get("rmssd_ms")
        sdnn = hrv_summary.get("sdnn_ms")
        if rmssd is not None and sdnn is not None:
            parts.append(f" HRV metrics: SDNN {sdnn} ms, RMSSD {rmssd} ms.")
    if intervals:
        qrs = intervals.get("qrs_duration_ms")
        qtc = intervals.get("qtc_bazett_ms")
        if qrs is not None:
            parts.append(f" Heuristic QRS duration: {qrs} ms.")
        if qtc is not None:
            parts.append(f" Heuristic QTc (Bazett): {qtc} ms.")
    if xai_summary:
        parts.append(f" {xai_summary}")
    return "".join(parts)


def build_follow_up_checklist(triage: TriageDecision, *, sqi_score: float) -> List[str]:
    items = [
        "Verify recording sampling rate and electrode lead placement.",
        "Do not use this experimental output as a standalone medical diagnosis.",
    ]
    if sqi_score < 0.65:
        items.append("Re-capture a cleaner tracing with minimal motion and powerline interference.")
    if triage.tier in {"priority_review", "clinician_review"}:
        items.append("Share a standard 12-lead ECG and symptom history with a qualified clinician.")
    else:
        items.append("Seek prompt medical care if experiencing chest pain, dizziness, or palpitations.")
    return items


def build_structured_report(
    *,
    result: str,
    probability_abnormal: float,
    confidence_pct: float,
    heart_rate_bpm: int | None,
    sqi_grade: str,
    sqi_score: float,
    triage: TriageDecision,
    xai_summary: str = "",
    hrv_summary: Dict[str, object] | None = None,
    intervals: Dict[str, object] | None = None,
) -> StructuredECGReport:
    narrative = generate_grounded_narrative(
        result=result,
        confidence_pct=confidence_pct,
        heart_rate_bpm=heart_rate_bpm,
        sqi_grade=sqi_grade,
        sqi_score=sqi_score,
        triage=triage,
        xai_summary=xai_summary,
        hrv_summary=hrv_summary,
        intervals=intervals,
    )
    checklist = build_follow_up_checklist(triage, sqi_score=sqi_score)
    return StructuredECGReport(
        result=result,
        probability_abnormal=round(float(probability_abnormal), 5),
        confidence_pct=round(float(confidence_pct), 2),
        heart_rate_bpm=heart_rate_bpm,
        triage=triage,
        narrative_summary=narrative,
        follow_up_checklist=checklist,
        disclaimer=SAFETY_DISCLAIMER,
    )
