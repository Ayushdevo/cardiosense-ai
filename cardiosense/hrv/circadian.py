"""Rolling-window HRV trend tracker for long-duration Holter/wearable recordings."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from cardiosense.hrv.time_domain import time_domain_hrv


def rolling_hrv_trend(
    rr_ms: np.ndarray,
    *,
    window_beats: int = 20,
    step_beats: int = 5,
) -> List[Dict[str, float | None]]:
    """Compute SDNN, RMSSD, and mean HR across overlapping beat windows."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    if window_beats < 3 or step_beats < 1:
        raise ValueError("window_beats >= 3 and step_beats >= 1 required")
    if rr.size < window_beats:
        td = time_domain_hrv(rr)
        return [{"start_beat": 0, "mean_hr_bpm": td["mean_hr_bpm"], "sdnn_ms": td["sdnn_ms"], "rmssd_ms": td["rmssd_ms"]}]
    out: List[Dict[str, float | None]] = []
    for start in range(0, rr.size - window_beats + 1, step_beats):
        td = time_domain_hrv(rr[start : start + window_beats])
        out.append(
            {
                "start_beat": float(start),
                "mean_hr_bpm": td["mean_hr_bpm"],
                "sdnn_ms": td["sdnn_ms"],
                "rmssd_ms": td["rmssd_ms"],
            }
        )
    return out
