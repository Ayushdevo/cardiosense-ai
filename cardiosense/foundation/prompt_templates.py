"""Structured ECG-to-text prompt builder for multimodal clinical LLM research."""

from __future__ import annotations

from typing import Dict


def format_ecg_clinical_prompt(
    analysis: Dict[str, object],
    *,
    audience: str = "clinician",
) -> str:
    """Convert structured CardioSense metrics into a grounded, non-diagnostic LLM prompt."""
    hr = analysis.get("heart_rate", "unavailable")
    sqi = analysis.get("signal_quality", {})
    sqi_score = sqi.get("composite_score", "unknown") if isinstance(sqi, dict) else "unknown"
    sqi_grade = sqi.get("grade", "unknown") if isinstance(sqi, dict) else "unknown"
    result = analysis.get("result", "Unknown")
    conf = analysis.get("confidence", "unknown")
    hrv = analysis.get("hrv", {})
    intervals = hrv.get("intervals", {}) if isinstance(hrv, dict) else {}
    qrs = intervals.get("qrs_duration_ms", "N/A") if isinstance(intervals, dict) else "N/A"
    qtc = intervals.get("qtc_bazett_ms", "N/A") if isinstance(intervals, dict) else "N/A"

    return (
        f"You are summarizing an experimental ECG analysis for a {audience}. "
        "State explicitly that this is educational only and not a medical diagnosis.\n"
        f"- Model screening output: {result} ({conf}% score)\n"
        f"- Estimated heart rate: {hr} BPM\n"
        f"- Signal quality: {sqi_grade} (SQI {sqi_score})\n"
        f"- Heuristic QRS duration: {qrs} ms | QTc (Bazett): {qtc} ms\n"
        "Explain key uncertainties and recommend appropriate human verification."
    )
