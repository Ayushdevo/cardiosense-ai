"""Window-by-window ECG signal quality timeline and cleanest-segment selector."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from cardiosense.quality.assessor import assess_signal_quality
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def sqi_timeline(
    signal: object,
    sampling_rate_hz: float,
    *,
    window_sec: float = 2.0,
    step_sec: float = 1.0,
) -> List[Dict[str, object]]:
    """Compute SQI score across overlapping windows of an ECG recording."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    win = max(16, int(round(fs * window_sec)))
    step = max(1, int(round(fs * step_sec)))
    if x.size <= win:
        rep = assess_signal_quality(x, fs)
        return [{"start_sample": 0, "end_sample": int(x.size), "score": rep.composite_score, "grade": rep.grade}]
    timeline: List[Dict[str, object]] = []
    for start in range(0, x.size - win + 1, step):
        seg = x[start : start + win]
        rep = assess_signal_quality(seg, fs)
        timeline.append(
            {
                "start_sample": start,
                "end_sample": start + win,
                "score": rep.composite_score,
                "grade": rep.grade,
            }
        )
    return timeline


def select_best_window(
    signal: object,
    sampling_rate_hz: float,
    *,
    window_sec: float = 2.0,
    step_sec: float = 1.0,
) -> Dict[str, object]:
    """Return metadata for the highest-SQI window in the recording."""
    items = sqi_timeline(signal, sampling_rate_hz, window_sec=window_sec, step_sec=step_sec)
    return max(items, key=lambda entry: float(entry["score"]))
