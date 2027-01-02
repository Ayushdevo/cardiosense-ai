import numpy as np

from cardiosense.quality import (
    assess_signal_quality,
    baseline_drift_ratio,
    emg_noise_ratio,
    estimate_snr_db,
    flatline_fraction,
    jump_discontinuity_count,
    kurtosis_sqi,
    likely_lead_inverted,
    saturation_fraction,
    skewness_sqi,
)


def _synthetic_ecg(fs=360.0, seconds=6.0):
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.01 * np.sin(2 * np.pi * 1.0 * t)
    for i in range(n):
        phase = (i % int(fs)) / fs
        x[i] += np.exp(-((phase - 0.22) / 0.015) ** 2) + 0.15 * np.exp(-((phase - 0.45) / 0.04) ** 2)
    return x


def test_clean_ecg_gets_high_quality():
    fs = 360.0
    sig = _synthetic_ecg(fs)
    assert estimate_snr_db(sig, fs) > 5.0
    assert kurtosis_sqi(sig) > 3.0
    assert skewness_sqi(sig) > 0.0
    assert flatline_fraction(sig) < 0.2
    assert saturation_fraction(sig) < 0.15
    assert not likely_lead_inverted(sig)
    report = assess_signal_quality(sig, fs)
    assert report.composite_score >= 0.7
    assert report.grade in {"excellent", "acceptable"}
    assert "grade" in report.to_dict()


def test_noisy_and_flat_signals_penalized():
    fs = 360.0
    flat = np.zeros(720)
    rep_flat = assess_signal_quality(flat, fs)
    assert rep_flat.grade in {"poor", "unusable"}
    assert rep_flat.warnings

    rng = np.random.default_rng(0)
    t = np.arange(1440) / fs
    noisy = _synthetic_ecg(fs, 4.0) + 1.5 * np.sin(2 * np.pi * 0.1 * t) + 1.2 * np.sin(2 * np.pi * 90 * t)
    assert baseline_drift_ratio(noisy, fs) > 0.1
    assert emg_noise_ratio(noisy, fs) > 0.1
    assert likely_lead_inverted(-_synthetic_ecg(fs))
    spiky = _synthetic_ecg(fs, 4.0).copy()
    spiky[200::100] += 20.0
    assert jump_discontinuity_count(spiky, sigma_threshold=5.0) >= 1
    _ = rng.normal(size=10)
