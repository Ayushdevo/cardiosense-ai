import numpy as np

from cardiosense.signal.spectral import band_power, compute_psd, ecg_band_power_profile


def test_compute_psd_and_band_power_concentrates_energy():
    fs = 360.0
    t = np.arange(1440) / fs
    qrs_like = np.sin(2 * np.pi * 10.0 * t)
    freqs, psd = compute_psd(qrs_like, fs)
    assert freqs.shape == psd.shape
    p_qrs = band_power(freqs, psd, 5.0, 15.0)
    p_noise = band_power(freqs, psd, 40.0, 100.0)
    assert p_qrs > p_noise * 100.0


def test_ecg_band_power_profile_keys_and_values():
    fs = 360.0
    t = np.arange(1080) / fs
    sig = np.sin(2 * np.pi * 10.0 * t)
    profile = ecg_band_power_profile(sig, fs)
    assert set(profile.keys()) == {
        "baseline",
        "p_t_wave",
        "qrs_core",
        "diagnostic_high",
        "muscle_noise",
    }
    assert profile["qrs_core"] > 0.8
