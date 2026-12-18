"""Numerical ECG preprocessing that can be checked without loading TensorFlow."""
from numbers import Integral

import numpy as np


def binary_probability(prediction):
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
    # Remove the common offset before calculating the mean and variance.
    # For nearly constant representable samples, the mean of scaled values
    # can otherwise round to an endpoint and yield a nonzero normalized mean.
    offsets = scaled - scaled[0]
    centered = offsets - np.mean(offsets)
    spread = np.std(centered)
    if spread == 0:
        raise ValueError("ECG signal must contain variation; a constant signal cannot be analyzed")
    return centered / spread


def prepare_signal(values, expected_length):
    if isinstance(expected_length, bool) or not isinstance(expected_length, Integral) or expected_length < 1:
        raise ValueError("The model must declare a positive input length")
    try:
        if np.iscomplexobj(values):
            raise ValueError("ECG samples must be real")
        signal = np.asarray(values, dtype=float)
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
