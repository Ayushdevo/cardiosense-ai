"""Metric histogram and percentile summary helpers for live monitoring dashboards."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def metric_summary_stats(values: Sequence[float]) -> Dict[str, float | None]:
    """Compute count, mean, std, min, p50, p95, p99, max for a numeric series."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }
