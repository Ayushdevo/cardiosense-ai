import numpy as np

from cardiosense.hrv.analyzer import analyze_hrv_and_morphology
from cardiosense.hrv.morphology import (
    beat_morphology_consistency,
    estimate_intervals,
    extract_beat_windows,
)


def _ecg_series(fs=360.0, seconds=12.0):
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = np.zeros(n)
    centers = np.arange(0.5, seconds - 0.6, 0.8)
    for c in centers:
        x += np.exp(-((t - c) / 0.012) ** 2)
        x -= 0.15 * np.exp(-((t - (c - 0.025)) / 0.008) ** 2)
        x -= 0.25 * np.exp(-((t - (c + 0.030)) / 0.010) ** 2)
        x += 0.30 * np.exp(-((t - (c + 0.25)) / 0.045) ** 2)
    return x, (centers * fs).astype(int)


def test_morphology_and_intervals():
    fs = 360.0
    sig, peaks = _ecg_series(fs)
    beats = extract_beat_windows(sig, peaks, fs)
    assert beats.shape[0] >= 8
    cons = beat_morphology_consistency(beats)
    assert cons["mean_corr"] is not None and cons["mean_corr"] > 0.99
    intervals = estimate_intervals(sig, peaks, fs, mean_rr_ms=800.0)
    assert intervals["qrs_duration_ms"] is not None
    assert intervals["qtc_bazett_ms"] is not None
    assert intervals["qtc_fridericia_ms"] is not None


def test_analyze_hrv_facade():
    fs = 360.0
    sig, _ = _ecg_series(fs)
    summary = analyze_hrv_and_morphology(sig, fs)
    assert summary["r_peak_count"] >= 10
    assert "time_domain" in summary
    assert "frequency_domain" in summary
    assert "nonlinear" in summary
    assert "morphology" in summary
    assert "intervals" in summary
