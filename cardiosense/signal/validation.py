"""Strict validation helpers shared across CardioSense signal modules."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np


def ensure_sampling_rate(sampling_rate_hz: float) -> float:
    """Validate and return a positive, finite sampling rate in Hz."""
    if (
        isinstance(sampling_rate_hz, (bool, np.bool_))
        or not isinstance(sampling_rate_hz, Real)
    ):
        raise ValueError("sampling_rate_hz must be a real positive number")
    rate = float(sampling_rate_hz)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("sampling_rate_hz must be positive and finite")
    return rate


def ensure_1d_signal(
    values: object,
    *,
    min_length: int = 1,
    allow_constant: bool = True,
    name: str = "signal",
) -> np.ndarray:
    """Convert input to a finite 1D float64 NumPy array."""
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must not contain masked values")
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must contain real numeric values")
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D sequence of real numbers")
    if isinstance(values, (list, tuple)):
        if any(
            isinstance(item, (bool, np.bool_))
            for item in np.asarray(values, dtype=object).flat
        ):
            raise ValueError(f"{name} must not contain boolean values")
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain numeric values")
    arr = raw.astype(np.float64, copy=True)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if arr.size < min_length:
        raise ValueError(f"{name} must have at least {min_length} samples, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numeric values")
    if not allow_constant and float(np.ptp(arr)) == 0.0:
        raise ValueError(f"{name} must contain variation (constant signal rejected)")
    return arr


def ensure_2d_multilead(
    values: object,
    *,
    min_samples: int = 1,
    name: str = "multilead_signal",
) -> np.ndarray:
    """Convert input to a finite 2D float64 array shaped (n_leads, n_samples)."""
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must not contain masked values")
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must contain real numeric values")
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain numeric values")
    arr = raw.astype(np.float64, copy=True)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (n_leads, n_samples), got shape {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least 1 lead")
    if arr.shape[1] < min_samples:
        raise ValueError(f"{name} must contain at least {min_samples} samples per lead")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numeric values")
    return arr
