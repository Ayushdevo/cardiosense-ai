"""Latency and throughput micro-benchmark harness for ECG inference functions."""

from __future__ import annotations

import time
from typing import Callable, Dict

import numpy as np


def benchmark_callable(
    fn: Callable[[], object],
    *,
    n_warmup: int = 2,
    n_runs: int = 10,
    name: str = "callable",
) -> Dict[str, object]:
    """Measure p50, p95, p99, mean latency (ms) and throughput (items/s)."""
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1")
    for _ in range(max(0, int(n_warmup))):
        fn()
    latencies_ms = []
    for _ in range(int(n_runs)):
        t0 = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "name": name,
        "runs": int(n_runs),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "throughput_per_sec": round(1000.0 / max(mean_ms, 1e-9), 2),
    }
