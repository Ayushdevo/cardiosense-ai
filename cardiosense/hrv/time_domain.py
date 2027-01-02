"""RR interval extraction, ectopic artifact filtering, and time-domain HRV metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from cardiosense.signal.validation import ensure_sampling_rate


def compute_rr_intervals_ms(peaks: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    """Convert sorted R-peak sample indices into RR intervals in milliseconds."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    arr = np.asarray(peaks, dtype=np.int64).reshape(-1)
    if arr.size < 2:
        return np.empty(0, dtype=np.float64)
    arr = np.sort(arr)
    diffs = np.diff(arr)
    return diffs.astype(np.float64) * (1000.0 / fs)


def filter_ectopic_rr(
    rr_ms: np.ndarray,
    *,
    min_rr_ms: float = 300.0,
    max_rr_ms: float = 2000.0,
    max_rel_change: float = 0.25,
) -> Tuple[np.ndarray, int]:
    """Filter physiologically implausible and sudden ectopic RR intervals."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    if rr.size == 0:
        return rr, 0
    valid = (rr >= min_rr_ms) & (rr <= max_rr_ms) & np.isfinite(rr)
    filtered = rr[valid]
    removed = int(rr.size - filtered.size)
    if filtered.size < 3:
        return filtered, removed
    med = float(np.median(filtered))
    keep = np.abs(filtered - med) <= (max_rel_change * med)
    clean = filtered[keep]
    removed += int(filtered.size - clean.size)
    return clean, removed


def time_domain_hrv(rr_ms: np.ndarray) -> Dict[str, float | None]:
    """Compute standard time-domain Heart Rate Variability (HRV) metrics."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    rr = rr[np.isfinite(rr) & (rr > 0.0)]
    if rr.size == 0:
        return {
            "n_intervals": 0,
            "mean_rr_ms": None,
            "sdnn_ms": None,
            "rmssd_ms": None,
            "sdsd_ms": None,
            "pnn50_pct": None,
            "pnn20_pct": None,
            "cvnn": None,
            "mean_hr_bpm": None,
            "min_hr_bpm": None,
            "max_hr_bpm": None,
            "triangular_index": None,
        }
    mean_rr = float(np.mean(rr))
    sdnn = float(np.std(rr, ddof=1)) if rr.size > 1 else 0.0
    cvnn = (sdnn / mean_rr) if mean_rr > 0 else 0.0
    hr_vals = 60000.0 / rr
    if rr.size > 1:
        diff_rr = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(diff_rr ** 2)))
        sdsd = float(np.std(diff_rr, ddof=1)) if diff_rr.size > 1 else 0.0
        pnn50 = float(np.mean(np.abs(diff_rr) > 50.0) * 100.0)
        pnn20 = float(np.mean(np.abs(diff_rr) > 20.0) * 100.0)
    else:
        rmssd = sdsd = pnn50 = pnn20 = 0.0

    # HRV triangular index using standard 7.8125 ms (1/128 s) histogram bins.
    bin_width = 1000.0 / 128.0
    span = max(float(np.ptp(rr)), bin_width)
    n_bins = max(1, int(np.ceil(span / bin_width)))
    counts, _ = np.histogram(rr, bins=n_bins)
    tri_idx = float(rr.size / max(int(np.max(counts)), 1))

    return {
        "n_intervals": int(rr.size),
        "mean_rr_ms": round(mean_rr, 2),
        "sdnn_ms": round(sdnn, 2),
        "rmssd_ms": round(rmssd, 2),
        "sdsd_ms": round(sdsd, 2),
        "pnn50_pct": round(pnn50, 2),
        "pnn20_pct": round(pnn20, 2),
        "cvnn": round(cvnn, 4),
        "mean_hr_bpm": round(float(60000.0 / mean_rr), 2),
        "min_hr_bpm": round(float(np.min(hr_vals)), 2),
        "max_hr_bpm": round(float(np.max(hr_vals)), 2),
        "triangular_index": round(tri_idx, 3),
    }
