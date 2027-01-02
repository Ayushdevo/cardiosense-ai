"""Longitudinal ECG trajectory comparison against a prior baseline recording."""

from __future__ import annotations

from typing import Dict, List


def compare_longitudinal_ecgs(
    prior: Dict[str, object],
    current: Dict[str, object],
) -> Dict[str, object]:
    """Compute signed metric deltas between prior and current ECG analyses."""
    deltas: Dict[str, float | None] = {}
    alerts: List[str] = []

    def _get_num(container: Dict[str, object], *path: str) -> float | None:
        cur: object = container
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                return None
            cur = cur[key]
        return float(cur) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None

    hr_prev = _get_num(prior, "heart_rate")
    hr_curr = _get_num(current, "heart_rate")
    if hr_prev is not None and hr_curr is not None:
        d_hr = round(hr_curr - hr_prev, 2)
        deltas["heart_rate_bpm_delta"] = d_hr
        if abs(d_hr) >= 25.0:
            alerts.append(f"Notable heart rate shift ({d_hr:+.1f} BPM) compared to prior recording.")
    else:
        deltas["heart_rate_bpm_delta"] = None

    p_prev = _get_num(prior, "uncertainty", "probability_abnormal")
    p_curr = _get_num(current, "uncertainty", "probability_abnormal")
    if p_prev is not None and p_curr is not None:
        d_p = round(p_curr - p_prev, 4)
        deltas["abnormal_probability_delta"] = d_p
        if d_p >= 0.25:
            alerts.append(f"Abnormality probability rose sharply ({d_p:+.3f}).")
    else:
        deltas["abnormal_probability_delta"] = None

    for key, label, thr in (
        ("qrs_duration_ms", "QRS duration", 20.0),
        ("qtc_bazett_ms", "QTc (Bazett)", 35.0),
    ):
        prev_v = _get_num(prior, "hrv", "intervals", key)
        curr_v = _get_num(current, "hrv", "intervals", key)
        if prev_v is not None and curr_v is not None:
            dv = round(curr_v - prev_v, 2)
            deltas[f"{key}_delta"] = dv
            if abs(dv) >= thr:
                alerts.append(f"{label} shifted by {dv:+.1f} ms vs prior baseline.")
        else:
            deltas[f"{key}_delta"] = None

    trend = "escalating_risk" if alerts and (deltas.get("abnormal_probability_delta") or 0.0) > 0.15 else (
        "changed_requires_review" if alerts else "stable_vs_prior"
    )
    return {
        "trend": trend,
        "deltas": deltas,
        "alerts": alerts,
        "disclaimer": "Educational longitudinal comparison only; not a diagnostic conclusion.",
    }
