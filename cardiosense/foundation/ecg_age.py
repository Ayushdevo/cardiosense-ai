"""ECG-Age biological age gap biomarker utilities (research/educational demo)."""

from __future__ import annotations

from typing import Dict


def compute_ecg_age_gap(
    chronological_age_years: float,
    predicted_ecg_age_years: float,
    *,
    elevated_threshold_years: float = 5.0,
) -> Dict[str, object]:
    """Compute ECG-Age gap (predicted - chronological) and interpretive bucket."""
    if chronological_age_years < 0 or predicted_ecg_age_years < 0:
        raise ValueError("Ages must be non-negative")
    gap = round(float(predicted_ecg_age_years - chronological_age_years), 2)
    if gap >= elevated_threshold_years:
        bucket = "accelerated_cardiac_age_marker"
    elif gap <= -elevated_threshold_years:
        bucket = "younger_cardiac_age_marker"
    else:
        bucket = "concordant_with_chronological_age"
    return {
        "chronological_age_years": round(float(chronological_age_years), 1),
        "predicted_ecg_age_years": round(float(predicted_ecg_age_years), 1),
        "ecg_age_gap_years": gap,
        "interpretation": bucket,
        "disclaimer": "Experimental biomarker concept only; not clinically validated.",
    }
