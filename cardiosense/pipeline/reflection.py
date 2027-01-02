"""Self-check reflection verifier flagging cross-stage inconsistencies."""

from __future__ import annotations

from typing import Dict, List


def reflect_on_analysis(
    *,
    result: str,
    probability_abnormal: float,
    sqi_score: float,
    heart_rate_bpm: int | None,
    r_peak_count: int,
    conformal_set_size: int,
) -> List[Dict[str, str]]:
    """Run deterministic sanity/consistency checks across pipeline outputs."""
    flags: List[Dict[str, str]] = []
    if sqi_score < 0.50 and max(probability_abnormal, 1.0 - probability_abnormal) >= 0.85:
        flags.append(
            {
                "code": "OVERCONFIDENT_ON_NOISY_SIGNAL",
                "message": "Model emitted high confidence despite low signal quality score.",
            }
        )
    if heart_rate_bpm is not None and (heart_rate_bpm < 35 or heart_rate_bpm > 200):
        flags.append(
            {
                "code": "IMPLAUSIBLE_HEART_RATE",
                "message": f"Estimated heart rate ({heart_rate_bpm} BPM) is outside typical physiological range.",
            }
        )
    if r_peak_count < 2:
        flags.append(
            {
                "code": "INSUFFICIENT_BEATS",
                "message": "Fewer than 2 R-peaks detected; rhythm and HRV metrics are unreliable.",
            }
        )
    if result == "Normal" and conformal_set_size > 1:
        flags.append(
            {
                "code": "AMBIGUOUS_NORMAL_CALL",
                "message": "Point prediction is Normal, but conformal set includes multiple labels.",
            }
        )
    return flags
