"""Autonomic stress/recovery balance index derived from HRV metrics."""

from __future__ import annotations

from typing import Dict


def autonomic_balance_summary(
    *,
    rmssd_ms: float | None,
    sdnn_ms: float | None,
    lf_hf_ratio: float | None = None,
) -> Dict[str, object]:
    """Provide educational, non-diagnostic autonomic variability context."""
    if rmssd_ms is None or sdnn_ms is None:
        return {"available": False, "variability_tier": "insufficient_data", "notes": []}
    if rmssd_ms >= 45.0:
        tier = "higher_short_term_variability"
    elif rmssd_ms >= 20.0:
        tier = "moderate_short_term_variability"
    else:
        tier = "lower_short_term_variability"
    notes = [f"RMSSD={rmssd_ms:.1f} ms, SDNN={sdnn_ms:.1f} ms."]
    if lf_hf_ratio is not None:
        notes.append(f"LF/HF ratio={lf_hf_ratio:.2f} (sensitive to recording length & respiration).")
    notes.append("For educational HRV exploration only; not a diagnostic biomarker.")
    return {"available": True, "variability_tier": tier, "notes": notes}
