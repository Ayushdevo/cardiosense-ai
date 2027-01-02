"""Thread-safe ring-buffer telemetry for tracking inference latency, SQI, and rates."""

from __future__ import annotations

import threading
from collections import deque
from typing import Deque, Dict

import numpy as np


class TelemetryBuffer:
    """Bounded in-memory telemetry collector for live operational dashboards."""

    def __init__(self, maxlen: int = 500) -> None:
        self._lock = threading.Lock()
        self._entries: Deque[Dict[str, object]] = deque(maxlen=max(10, int(maxlen)))

    def record(
        self,
        *,
        result: str,
        probability_abnormal: float,
        sqi_score: float,
        latency_ms: float,
        deferred: bool = False,
        heart_rate_bpm: int | None = None,
    ) -> None:
        entry = {
            "result": result,
            "probability_abnormal": float(probability_abnormal),
            "sqi_score": float(sqi_score),
            "latency_ms": float(latency_ms),
            "deferred": bool(deferred),
            "heart_rate_bpm": heart_rate_bpm,
        }
        with self._lock:
            self._entries.append(entry)

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            items = list(self._entries)
        if not items:
            return {
                "count": 0,
                "abnormal_rate": None,
                "deferral_rate": None,
                "mean_sqi": None,
                "p50_latency_ms": None,
                "p95_latency_ms": None,
            }
        latencies = np.array([float(x["latency_ms"]) for x in items], dtype=np.float64)  # type: ignore[arg-type]
        sqis = np.array([float(x["sqi_score"]) for x in items], dtype=np.float64)  # type: ignore[arg-type]
        abn = sum(1 for x in items if x["result"] == "Abnormal")
        deferred = sum(1 for x in items if x["deferred"])
        n = len(items)
        return {
            "count": n,
            "abnormal_rate": round(abn / n, 4),
            "deferral_rate": round(deferred / n, 4),
            "mean_sqi": round(float(np.mean(sqis)), 4),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        }
