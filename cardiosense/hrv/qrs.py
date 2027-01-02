"""Pan-Tompkins-inspired QRS complex detection and R-peak refinement."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import find_peaks

from cardiosense.signal.filters import butter_bandpass
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def pan_tompkins_energy(signal: object, sampling_rate_hz: float) -> np.ndarray:
    """Compute moving-window-integrated QRS energy envelope."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=max(24, int(round(fs * 0.25))))
    high_hz = min(15.0, 0.45 * fs)
    low_hz = min(5.0, high_hz * 0.35)
    bp = butter_bandpass(x, fs, low_hz=low_hz, high_hz=high_hz, order=2)
    deriv = np.diff(bp, prepend=bp[0])
    squared = deriv ** 2
    win = max(3, int(round(0.150 * fs)))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    return np.convolve(squared, kernel, mode="same")


def refine_r_peaks(
    signal: object,
    candidates: np.ndarray,
    sampling_rate_hz: float,
    *,
    search_ms: float = 80.0,
) -> np.ndarray:
    """Snap candidate peak indices to the local extremum of the raw/filtered ECG."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=4)
    radius = max(1, int(round(fs * search_ms / 1000.0)))
    baseline = float(np.median(x))
    refined = []
    for idx in candidates:
        lo = max(0, int(idx) - radius)
        hi = min(x.size, int(idx) + radius + 1)
        seg = np.abs(x[lo:hi] - baseline)
        refined.append(lo + int(np.argmax(seg)))
    return np.unique(np.asarray(refined, dtype=np.int64))


def detect_r_peaks(
    signal: object,
    sampling_rate_hz: float,
    *,
    refractory_ms: float = 200.0,
    min_energy_quantile: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect R-peak sample indices and return (peaks, energy_envelope)."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=max(24, int(round(fs * 0.25))))
    energy = pan_tompkins_energy(x, fs)
    distance = max(1, int(round(fs * refractory_ms / 1000.0)))
    peak_max = float(np.max(energy))
    if peak_max <= 0.0:
        return np.empty(0, dtype=np.int64), energy
    threshold = max(
        float(np.quantile(energy, min_energy_quantile)) * 0.5,
        0.15 * peak_max,
    )
    candidates, _ = find_peaks(energy, distance=distance, height=threshold)
    if candidates.size == 0:
        return np.empty(0, dtype=np.int64), energy
    refined = refine_r_peaks(x, candidates, fs)
    # Enforce minimum refractory distance after refinement.
    kept = []
    for pk in refined:
        if not kept or pk - kept[-1] >= distance:
            kept.append(int(pk))
        elif abs(x[pk]) > abs(x[kept[-1]]):
            kept[-1] = int(pk)
    return np.asarray(kept, dtype=np.int64), energy
