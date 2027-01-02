"""Zero-phase digital filtering utilities for ECG denoising and conditioning."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, medfilt, savgol_filter

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def _safe_padlen(n_samples: int, order: int) -> int:
    """Clamp padlen so short recordings do not raise inside filtfilt."""
    return min(3 * (order + 1), max(0, n_samples - 1))


def butter_bandpass(
    signal: object,
    sampling_rate_hz: float,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 3,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to an ECG recording."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=max(8, order * 3 + 1))
    nyquist = 0.5 * fs
    if not (0.0 < low_hz < high_hz < nyquist):
        raise ValueError(
            f"Cutoff frequencies must satisfy 0 < low_hz ({low_hz}) < high_hz ({high_hz}) < Nyquist ({nyquist})"
        )
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    b, a = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band")
    return filtfilt(b, a, x, padlen=_safe_padlen(x.size, max(len(a), len(b))))


def butter_highpass(
    signal: object,
    sampling_rate_hz: float,
    cutoff_hz: float = 0.5,
    order: int = 3,
) -> np.ndarray:
    """Apply a zero-phase high-pass filter to attenuate baseline wander."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=max(8, order * 3 + 1))
    nyquist = 0.5 * fs
    if not (0.0 < cutoff_hz < nyquist):
        raise ValueError(f"cutoff_hz must satisfy 0 < {cutoff_hz} < Nyquist ({nyquist})")
    b, a = butter(order, cutoff_hz / nyquist, btype="high")
    return filtfilt(b, a, x, padlen=_safe_padlen(x.size, max(len(a), len(b))))


def butter_lowpass(
    signal: object,
    sampling_rate_hz: float,
    cutoff_hz: float = 40.0,
    order: int = 3,
) -> np.ndarray:
    """Apply a zero-phase low-pass filter to reduce EMG/high-frequency noise."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=max(8, order * 3 + 1))
    nyquist = 0.5 * fs
    if not (0.0 < cutoff_hz < nyquist):
        raise ValueError(f"cutoff_hz must satisfy 0 < {cutoff_hz} < Nyquist ({nyquist})")
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    return filtfilt(b, a, x, padlen=_safe_padlen(x.size, max(len(a), len(b))))


def notch_filter(
    signal: object,
    sampling_rate_hz: float,
    freq_hz: float = 50.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Remove narrowband powerline interference (typically 50 Hz or 60 Hz)."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=8)
    nyquist = 0.5 * fs
    if not (0.0 < freq_hz < nyquist):
        raise ValueError(f"freq_hz must satisfy 0 < {freq_hz} < Nyquist ({nyquist})")
    if quality_factor <= 0.0:
        raise ValueError("quality_factor must be positive")
    b, a = iirnotch(freq_hz, quality_factor, fs)
    return filtfilt(b, a, x, padlen=_safe_padlen(x.size, max(len(a), len(b))))


def remove_baseline_median(
    signal: object,
    sampling_rate_hz: float,
    window_ms: float = 200.0,
) -> np.ndarray:
    """Estimate and subtract baseline wander using a median filter."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=3)
    if window_ms <= 0.0:
        raise ValueError("window_ms must be positive")
    kernel = int(round(fs * window_ms / 1000.0))
    kernel = max(3, kernel)
    if kernel % 2 == 0:
        kernel += 1
    if kernel >= x.size:
        kernel = x.size if x.size % 2 == 1 else x.size - 1
    if kernel < 3:
        return x - np.median(x)
    baseline = medfilt(x, kernel_size=kernel)
    return x - baseline


def smooth_savgol(
    signal: object,
    window_length: int = 11,
    polyorder: int = 3,
) -> np.ndarray:
    """Smooth ECG waveform while preserving QRS peaks via Savitzky-Golay filter."""
    x = ensure_1d_signal(signal, min_length=3)
    win = int(window_length)
    if win % 2 == 0:
        win += 1
    if win > x.size:
        win = x.size if x.size % 2 == 1 else x.size - 1
    order = min(int(polyorder), max(1, win - 1))
    if win < 3:
        return x.copy()
    return savgol_filter(x, window_length=win, polyorder=order)
