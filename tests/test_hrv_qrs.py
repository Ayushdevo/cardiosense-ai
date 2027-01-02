import numpy as np

from cardiosense.hrv.qrs import detect_r_peaks, pan_tompkins_energy, refine_r_peaks


def _make_ecg(fs=360.0, hr_bpm=75.0, seconds=10.0):
    n = int(fs * seconds)
    sig = np.zeros(n)
    period = 60.0 / hr_bpm
    t = np.arange(n) / fs
    centers = np.arange(0.4, seconds - 0.3, period)
    for c in centers:
        sig += np.exp(-((t - c) / 0.012) ** 2) - 0.2 * np.exp(-((t - (c + 0.025)) / 0.010) ** 2)
        sig += 0.25 * np.exp(-((t - (c + 0.22)) / 0.045) ** 2)
    return sig, (centers * fs).astype(int)


def test_detect_r_peaks_recovers_heart_rate():
    fs = 360.0
    sig, expected = _make_ecg(fs=fs, hr_bpm=75.0, seconds=10.0)
    energy = pan_tompkins_energy(sig, fs)
    assert energy.shape == sig.shape
    peaks, _ = detect_r_peaks(sig, fs)
    assert abs(len(peaks) - len(expected)) <= 1
    mean_rr_s = float(np.mean(np.diff(peaks))) / fs
    bpm = 60.0 / mean_rr_s
    assert 72.0 <= bpm <= 78.0
    refined = refine_r_peaks(sig, peaks, fs)
    assert refined.shape == peaks.shape
