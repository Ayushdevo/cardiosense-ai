import numpy as np
import pytest

from cardiosense.signal.filters import (
    butter_bandpass,
    butter_highpass,
    butter_lowpass,
    notch_filter,
    remove_baseline_median,
    smooth_savgol,
)


def _sine(freq, fs=360.0, duration=4.0):
    t = np.arange(int(fs * duration)) / fs
    return t, np.sin(2 * np.pi * freq * t)


def test_bandpass_preserves_qrs_and_attenuates_drift_and_noise():
    fs = 360.0
    t, qrs = _sine(10.0, fs)
    drift = 0.8 * np.sin(2 * np.pi * 0.1 * t)
    noise = 0.5 * np.sin(2 * np.pi * 90.0 * t)
    filtered = butter_bandpass(qrs + drift + noise, fs, low_hz=0.5, high_hz=40.0)
    assert filtered.shape == qrs.shape
    corr = np.corrcoef(filtered[180:-180], qrs[180:-180])[0, 1]
    assert corr > 0.95


def test_notch_filter_removes_50hz_hum():
    fs = 360.0
    t, clean = _sine(2.0, fs)
    hum = 0.6 * np.sin(2 * np.pi * 50.0 * t)
    notched = notch_filter(clean + hum, fs, freq_hz=50.0, quality_factor=25.0)
    raw_err = np.std((clean + hum)[180:-180] - clean[180:-180])
    out_err = np.std(notched[180:-180] - clean[180:-180])
    assert out_err < raw_err * 0.15


def test_highpass_and_lowpass_validation():
    fs = 250.0
    _, sig = _sine(5.0, fs)
    assert butter_highpass(sig, fs, cutoff_hz=0.5).shape == sig.shape
    assert butter_lowpass(sig, fs, cutoff_hz=30.0).shape == sig.shape
    with pytest.raises(ValueError):
        butter_bandpass(sig, fs, low_hz=50.0, high_hz=40.0)
    with pytest.raises(ValueError):
        notch_filter(sig, fs, freq_hz=200.0)


def test_median_baseline_and_savgol():
    fs = 250.0
    t, beat = _sine(1.5, fs)
    baseline = 2.0 + 0.5 * np.sin(2 * np.pi * 0.05 * t)
    removed = remove_baseline_median(beat + baseline, fs, window_ms=200.0)
    assert abs(np.mean(removed)) < 0.5
    smoothed = smooth_savgol(beat, window_length=10, polyorder=3)
    assert smoothed.shape == beat.shape
