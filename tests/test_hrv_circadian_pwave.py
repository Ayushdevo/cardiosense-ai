import numpy as np

from cardiosense.hrv.circadian import rolling_hrv_trend
from cardiosense.hrv.p_wave import estimate_pr_interval


def test_rolling_hrv_and_p_wave_estimation():
    rr = np.full(30, 800.0) + np.sin(np.arange(30)) * 20.0
    trend = rolling_hrv_trend(rr, window_beats=10, step_beats=5)
    assert len(trend) >= 4 and trend[0]["mean_hr_bpm"] is not None

    fs = 360.0
    t = np.arange(1440) / fs
    sig = np.zeros_like(t)
    peaks = []
    for c in (0.6, 1.4, 2.2, 3.0):
        sig += np.exp(-((t - c) / 0.012) ** 2)
        sig += 0.25 * np.exp(-((t - (c - 0.16)) / 0.025) ** 2)
        peaks.append(int(round(c * fs)))
    pr = estimate_pr_interval(sig, np.array(peaks), fs)
    assert pr["p_waves_detected"] >= 3
    assert 120.0 <= pr["median_pr_ms"] <= 200.0
