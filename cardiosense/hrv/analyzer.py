"""Unified beat detection, HRV, and morphology analysis facade."""

from __future__ import annotations

from typing import Dict

import numpy as np

from cardiosense.hrv.freq_domain import frequency_domain_hrv
from cardiosense.hrv.morphology import (
    beat_morphology_consistency,
    estimate_intervals,
    extract_beat_windows,
)
from cardiosense.hrv.nonlinear import nonlinear_hrv
from cardiosense.hrv.qrs import detect_r_peaks
from cardiosense.hrv.time_domain import (
    compute_rr_intervals_ms,
    filter_ectopic_rr,
    time_domain_hrv,
)
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def analyze_hrv_and_morphology(
    signal: object,
    sampling_rate_hz: float,
    *,
    peaks: np.ndarray | None = None,
) -> Dict[str, object]:
    """Run full beat detection, HRV (time/freq/nonlinear), and morphology analysis."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=max(24, int(round(fs * 0.25))))
    if peaks is None:
        r_peaks, _ = detect_r_peaks(x, fs)
    else:
        r_peaks = np.asarray(peaks, dtype=np.int64).reshape(-1)
    raw_rr = compute_rr_intervals_ms(r_peaks, fs)
    clean_rr, removed_ectopic = filter_ectopic_rr(raw_rr)
    td = time_domain_hrv(clean_rr if clean_rr.size >= 2 else raw_rr)
    fd = frequency_domain_hrv(clean_rr if clean_rr.size >= 8 else raw_rr)
    nl = nonlinear_hrv(clean_rr if clean_rr.size >= 3 else raw_rr)
    beats = extract_beat_windows(x, r_peaks, fs)
    morph = beat_morphology_consistency(beats)
    intervals = estimate_intervals(x, r_peaks, fs, mean_rr_ms=td.get("mean_rr_ms"))  # type: ignore[arg-type]
    return {
        "r_peak_count": int(r_peaks.size),
        "r_peaks": r_peaks.tolist(),
        "ectopic_or_artifact_rr_removed": removed_ectopic,
        "time_domain": td,
        "frequency_domain": fd,
        "nonlinear": nl,
        "morphology": morph,
        "intervals": intervals,
    }
