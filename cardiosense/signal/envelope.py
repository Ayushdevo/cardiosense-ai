"""ECG signal envelope, Hilbert instantaneous frequency, and zero-crossing rate helpers."""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def zero_crossing_rate(signal: object) -> float:
    """Compute fraction of adjacent sample pairs that cross the mean level."""
    x = ensure_1d_signal(signal, min_length=2)
    centered = x - float(np.mean(x))
    signs = np.signbit(centered)
    return float(np.mean(signs[:-1] != signs[1:]))


def analytic_envelope(signal: object) -> np.ndarray:
    """Compute Hilbert transform amplitude envelope of a 1D ECG waveform."""
    x = ensure_1d_signal(signal, min_length=8)
    return np.abs(hilbert(x))


def peak_to_rms_crest_factor(signal: object) -> float:
    """Compute crest factor (peak |x| / RMS); sharp QRS complexes elevate this metric."""
    x = ensure_1d_signal(signal, min_length=4)
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms == 0.0:
        return 0.0
    return float(np.max(np.abs(x)) / rms)


def instantaneous_frequency_hz(signal: object, sampling_rate_hz: float) -> np.ndarray:
    """Estimate instantaneous frequency profile from unwrapped Hilbert phase."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=8)
    phase = np.unwrap(np.angle(hilbert(x)))
    return np.diff(phase) * (fs / (2.0 * np.pi))
