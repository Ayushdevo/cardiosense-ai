import numpy as np

from cardiosense.hrv.time_domain import (
    compute_rr_intervals_ms,
    filter_ectopic_rr,
    time_domain_hrv,
)


def test_rr_extraction_and_ectopic_filter():
    peaks = np.array([100, 460, 820, 950, 1180, 1540])
    rr = compute_rr_intervals_ms(peaks, 360.0)
    assert rr.size == 5
    clean, removed = filter_ectopic_rr(np.array([800.0, 810.0, 795.0, 180.0, 805.0, 1500.0]))
    assert removed >= 2
    assert len(clean) == 4


def test_time_domain_hrv_metrics():
    rr = np.array([800.0, 860.0, 790.0, 850.0, 810.0, 880.0, 800.0])
    metrics = time_domain_hrv(rr)
    assert metrics["n_intervals"] == 7
    assert 70.0 <= metrics["mean_hr_bpm"] <= 75.0
    assert metrics["sdnn_ms"] > 20.0
    assert metrics["rmssd_ms"] > 30.0
    assert metrics["pnn50_pct"] > 50.0
    empty = time_domain_hrv(np.array([]))
    assert empty["mean_rr_ms"] is None
