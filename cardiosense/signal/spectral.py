"""Power spectral density and ECG frequency-band power estimation."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.signal import welch

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate

ECG_BANDS_HZ: Dict[str, Tuple[float, float]] = {
    "baseline": (0.0, 0.5),
    "p_t_wave": (0.5, 5.0),
    "qrs_core": (5.0, 15.0),
    "diagnostic_high": (15.0, 40.0),
    "muscle_noise": (40.0, 100.0),
}


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def compute_psd(
    signal: object,
    sampling_rate_hz: float,
    *,
    nperseg: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate Welch power spectral density (frequencies_hz, psd)."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=8)
    seg = min(x.size, 256 if nperseg is None else int(nperseg))
    freqs, psd = welch(x, fs=fs, nperseg=max(8, seg))
    return np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64)


def band_power(
    freqs: np.ndarray,
    psd: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    """Integrate PSD inside [low_hz, high_hz]."""
    if high_hz <= low_hz:
        return 0.0
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if np.count_nonzero(mask) < 2:
        return 0.0
    return max(0.0, _trapz(psd[mask], freqs[mask]))


def ecg_band_power_profile(signal: object, sampling_rate_hz: float) -> Dict[str, float]:
    """Return relative power across standard ECG spectral bands."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    nyquist = 0.5 * fs
    freqs, psd = compute_psd(signal, fs)
    total = max(band_power(freqs, psd, 0.0, nyquist), 1e-12)
    profile: Dict[str, float] = {}
    for name, (low, high) in ECG_BANDS_HZ.items():
        capped_high = min(high, nyquist)
        profile[name] = round(band_power(freqs, psd, low, capped_high) / total, 6)
    return profile
