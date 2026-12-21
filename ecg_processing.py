"""Numerical ECG preprocessing that can be checked without loading TensorFlow."""
from numbers import Integral

import numpy as np


def binary_probability(prediction):
    if np.ma.is_masked(prediction):
        raise ValueError("The model must return one unmasked binary probability")
    values = np.asarray(prediction)
    numeric = np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)
    if values.shape != (1, 1) or not numeric:
        raise ValueError("The model must return one binary probability")
    probability = float(values[0, 0])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The model probability must be finite and between 0 and 1")
    return probability


def _normalize(signal):
    # Scale before computing statistics to avoid overflow for large finite samples.
    scale = np.max(np.abs(signal))
    if scale == 0:
        raise ValueError("ECG signal must contain variation; a constant signal cannot be analyzed")
    scaled = signal / scale
    # Center relative to a sample first so a rounded mean near ±1 does
    # not erase the variation of an almost constant but nonconstant signal.
    centered = scaled - scaled[0]
    centered -= np.mean(centered)
    spread = np.sqrt(np.mean(centered ** 2))
    if spread == 0:
        raise ValueError("ECG signal must contain variation; a constant signal cannot be analyzed")
    return centered / spread


def prepare_signal(values, expected_length):
    if isinstance(expected_length, bool) or not isinstance(expected_length, Integral) or expected_length < 1:
        raise ValueError("The model must declare a positive input length")
    try:
        if np.ma.is_masked(values):
            raise ValueError("ECG samples must not be masked")
        if np.iscomplexobj(values):
            raise ValueError("ECG samples must be real")
        raw = np.asarray(values)
        if raw.dtype.kind not in "iuf" or (isinstance(values, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_)) for value in np.asarray(values, dtype=object).flat)):
            raise ValueError("ECG samples must be real numeric values")
        signal = raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ECG samples must be numeric and finite") from exc
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("ECG samples must be numeric and finite, without missing values")
    if len(signal) < expected_length:
        raise ValueError(f"Not enough numerical data points. Found {len(signal)}, need at least {expected_length}.")
    # Only the first expected_length samples reach the CNN. Later samples must
    # not alter their normalization, though the entire recording is still used
    # for the waveform and peak estimation.
    segment = _normalize(signal[:expected_length]).reshape(1, expected_length, 1)
    return segment, _normalize(signal)
