"""Lightweight operational alerting rules for SQI drop, deferral spike, and latency."""

from __future__ import annotations

from typing import Dict, List


def evaluate_operational_alerts(
    snapshot: Dict[str, object],
    *,
    min_mean_sqi: float = 0.55,
    max_deferral_rate: float = 0.40,
    max_p95_latency_ms: float = 2000.0,
) -> List[Dict[str, str]]:
    """Return active alert dicts computed from a TelemetryBuffer snapshot."""
    if int(snapshot.get("count", 0)) < 5:  # type: ignore[arg-type]
        return []
    alerts: List[Dict[str, str]] = []
    mean_sqi = snapshot.get("mean_sqi")
    if isinstance(mean_sqi, (int, float)) and mean_sqi < min_mean_sqi:
        alerts.append({"code": "LOW_SQI", "severity": "warning", "message": f"Mean SQI dropped to {mean_sqi:.2f}"})
    defer_rate = snapshot.get("deferral_rate")
    if isinstance(defer_rate, (int, float)) and defer_rate > max_deferral_rate:
        alerts.append({"code": "HIGH_DEFERRAL", "severity": "warning", "message": f"Deferral rate rose to {defer_rate:.2%}"})
    p95 = snapshot.get("p95_latency_ms")
    if isinstance(p95, (int, float)) and p95 > max_p95_latency_ms:
        alerts.append({"code": "HIGH_LATENCY", "severity": "warning", "message": f"P95 latency reached {p95:.1f} ms"})
    return alerts
