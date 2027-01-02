"""Clinical unit-conversion and reference-interval lookup helpers."""

from __future__ import annotations

from typing import Dict

ADULT_REFERENCE_RANGES: Dict[str, tuple[float, float, str]] = {
    "heart_rate_bpm": (60.0, 100.0, "BPM"),
    "pr_interval_ms": (120.0, 200.0, "ms"),
    "qrs_duration_ms": (60.0, 120.0, "ms"),
    "qtc_bazett_ms": (350.0, 450.0, "ms"),
}


def check_reference_range(metric: str, value: float) -> Dict[str, object]:
    """Compare an estimated ECG interval/rate against textbook adult educational bounds."""
    if metric not in ADULT_REFERENCE_RANGES:
        raise KeyError(f"Unknown metric {metric!r}")
    lo, hi, unit = ADULT_REFERENCE_RANGES[metric]
    if value < lo:
        status = "below_typical_adult_range"
    elif value > hi:
        status = "above_typical_adult_range"
    else:
        status = "within_typical_adult_range"
    return {"metric": metric, "value": value, "unit": unit, "range": [lo, hi], "status": status}
