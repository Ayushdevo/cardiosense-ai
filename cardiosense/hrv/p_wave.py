"""Heuristic P-wave detection and PR-interval estimation before QRS onset."""

from __future__ import annotations

from typing import Dict

import numpy as np

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def estimate_pr_interval(
    signal: object,
    r_peaks: np.ndarray,
    sampling_rate_hz: float,
    *,
    min_prominence_ratio: float = 0.05,
) -> Dict[str, object]:
    """Heuristically search [-240 ms, -80 ms] pre-R for candidate P-wave peaks."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    pre_start = int(round(0.240 * fs))
    pre_end = int(round(0.080 * fs))
    pr_values = []
    detected = 0
    total = 0
    for pk in np.asarray(r_peaks, dtype=np.int64).reshape(-1):
        if pk - pre_start < 0 or pk >= x.size:
            continue
        total += 1
        seg = x[pk - pre_start : pk - pre_end]
        if seg.size == 0:
            continue
        base = float(np.median(seg))
        r_amp = max(abs(float(x[pk]) - base), 1e-6)
        p_rel = int(np.argmax(seg - base))
        prom = float(seg[p_rel] - base) / r_amp
        if prom >= min_prominence_ratio:
            detected += 1
            p_idx = (pk - pre_start) + p_rel
            pr_ms = (pk - p_idx) * (1000.0 / fs)
            pr_values.append(pr_ms)
    return {
        "beats_checked": total,
        "p_waves_detected": detected,
        "p_wave_ratio": round(detected / total, 3) if total else None,
        "median_pr_ms": round(float(np.median(pr_values)), 1) if pr_values else None,
    }
