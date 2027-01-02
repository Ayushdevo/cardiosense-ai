"""Normalization and scaling strategies for single-lead and batched ECG signals."""

from __future__ import annotations

import numpy as np

from cardiosense.signal.validation import ensure_1d_signal


def remove_dc(signal: object) -> np.ndarray:
    """Subtract signal mean to eliminate DC offset."""
    x = ensure_1d_signal(signal, min_length=1)
    return x - float(np.mean(x))


def zscore_normalize(signal: object, *, eps: float = 1e-12) -> np.ndarray:
    """Overflow-safe zero-mean unit-variance normalization."""
    x = ensure_1d_signal(signal, min_length=2, allow_constant=False)
    scale = float(np.max(np.abs(x)))
    scaled = x / scale
    centered = scaled - scaled[0]
    centered -= float(np.mean(centered))
    std = float(np.sqrt(np.mean(centered ** 2)))
    if std <= eps:
        raise ValueError("ECG signal variation is too small to z-score normalize")
    return centered / std


def robust_mad_normalize(signal: object, *, eps: float = 1e-12) -> np.ndarray:
    """Normalize using median and Median Absolute Deviation (MAD) for outlier resistance."""
    x = ensure_1d_signal(signal, min_length=2, allow_constant=False)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale <= eps:
        return zscore_normalize(x, eps=eps)
    return (x - med) / scale


def minmax_normalize(
    signal: object,
    *,
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Scale signal linearly into feature_range = (low, high)."""
    low, high = feature_range
    if high <= low:
        raise ValueError("feature_range high must exceed low")
    x = ensure_1d_signal(signal, min_length=2, allow_constant=False)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    return low + (x - xmin) * (high - low) / (xmax - xmin)


def clip_outliers_sigma(signal: object, *, n_sigma: float = 5.0) -> np.ndarray:
    """Winsorize extreme amplitude spikes beyond +/- n_sigma robust standard deviations."""
    if n_sigma <= 0.0:
        raise ValueError("n_sigma must be positive")
    x = ensure_1d_signal(signal, min_length=2)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sigma = 1.4826 * mad
    if sigma == 0.0:
        sigma = float(np.std(x))
    if sigma == 0.0:
        return x.copy()
    return np.clip(x, med - n_sigma * sigma, med + n_sigma * sigma)
