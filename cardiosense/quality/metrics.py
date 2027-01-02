"""Signal Quality Index (SQI) metrics and artifact detection for ECG waveforms."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
from scipy.stats import kurtosis, skew

from cardiosense.signal.spectral import band_power, compute_psd
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def estimate_snr_db(signal: object, sampling_rate_hz: float) -> float:
    """Estimate signal-to-noise ratio comparing diagnostic ECG band (0.5-40 Hz) to noise bands."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    nperseg = min(x.size, max(256, int(round(fs * 4.0))))
    freqs, psd = compute_psd(x, fs, nperseg=nperseg)
    in_band = band_power(freqs, psd, 0.5, min(40.0, 0.49 * fs))
    low_noise = band_power(freqs, psd, 0.0, 0.5)
    high_noise = band_power(freqs, psd, min(40.0, 0.49 * fs), 0.5 * fs)
    noise = max(low_noise + high_noise, 1e-12)
    ratio = max(in_band, 1e-12) / noise
    return float(10.0 * np.log10(ratio))


def kurtosis_sqi(signal: object) -> float:
    """Return excess kurtosis (Fisher); clean ECG QRS complexes yield high positive values."""
    x = ensure_1d_signal(signal, min_length=8)
    if float(np.std(x)) == 0.0:
        return 0.0
    return float(kurtosis(x, fisher=True))


def skewness_sqi(signal: object) -> float:
    """Return sample skewness; asymmetric upright/inverted QRS drives non-zero skewness."""
    x = ensure_1d_signal(signal, min_length=8)
    if float(np.std(x)) == 0.0:
        return 0.0
    return float(skew(x))


def flatline_fraction(signal: object, *, tol: float = 1e-6) -> float:
    """Fraction of consecutive sample differences whose magnitude is <= tol."""
    x = ensure_1d_signal(signal, min_length=4)
    diffs = np.abs(np.diff(x))
    return float(np.mean(diffs <= tol))


def saturation_fraction(signal: object, *, margin_ratio: float = 1e-4) -> float:
    """Fraction of samples stuck at the signal minimum or maximum rail."""
    x = ensure_1d_signal(signal, min_length=4)
    ptp = float(np.ptp(x))
    if ptp == 0.0:
        return 1.0
    lo, hi = float(np.min(x)), float(np.max(x))
    eps = ptp * margin_ratio
    saturated = (x <= lo + eps) | (x >= hi - eps)
    return float(np.mean(saturated))


def jump_discontinuity_count(signal: object, *, sigma_threshold: float = 8.0) -> int:
    """Count abrupt step artifacts likely caused by electrode motion or lead-off events."""
    x = ensure_1d_signal(signal, min_length=8)
    diffs = np.abs(np.diff(x))
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    scale = 1.4826 * mad
    if scale == 0.0:
        return 0
    return int(np.count_nonzero(diffs > med + sigma_threshold * scale))


def baseline_drift_ratio(signal: object, sampling_rate_hz: float) -> float:
    """Ratio of power below 0.5 Hz to total signal power."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    nperseg = min(x.size, max(256, int(round(fs * 4.0))))
    freqs, psd = compute_psd(x, fs, nperseg=nperseg)
    total = max(band_power(freqs, psd, 0.0, 0.5 * fs), 1e-12)
    low = band_power(freqs, psd, 0.0, 0.5)
    return float(min(1.0, low / total))


def emg_noise_ratio(signal: object, sampling_rate_hz: float) -> float:
    """Ratio of high-frequency (>40 Hz) muscle/EMG noise power to total signal power."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    nyq = 0.5 * fs
    if nyq <= 40.0:
        return 0.0
    freqs, psd = compute_psd(signal, fs)
    total = max(band_power(freqs, psd, 0.0, nyq), 1e-12)
    high = band_power(freqs, psd, 40.0, nyq)
    return float(min(1.0, high / total))


def likely_lead_inverted(signal: object) -> bool:
    """Heuristic check indicating whether dominant QRS deflections point strongly negative."""
    x = ensure_1d_signal(signal, min_length=16)
    centered = x - float(np.median(x))
    pos = float(np.percentile(centered, 99.0))
    neg = abs(float(np.percentile(centered, 1.0)))
    return bool(neg > 1.5 * max(pos, 1e-9))


@dataclass(frozen=True)
class SignalQualityReport:
    """Structured signal quality summary suitable for gating downstream AI inference."""

    composite_score: float
    grade: str
    snr_db: float
    kurtosis: float
    skewness: float
    flatline_fraction: float
    saturation_fraction: float
    jump_count: int
    baseline_drift_ratio: float
    emg_noise_ratio: float
    likely_inverted: bool
    warnings: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
