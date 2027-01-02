"""Anti-aliased resampling and sliding-window segmentation for ECG signals."""

from __future__ import annotations

from fractions import Fraction
from typing import Tuple

import numpy as np
from scipy.signal import resample_poly

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def resample_ecg(
    signal: object,
    source_rate_hz: float,
    target_rate_hz: float,
    *,
    max_denominator: int = 1000,
) -> np.ndarray:
    """Resample an ECG recording using polyphase anti-aliasing filtering."""
    src_fs = ensure_sampling_rate(source_rate_hz)
    dst_fs = ensure_sampling_rate(target_rate_hz)
    x = ensure_1d_signal(signal, min_length=4)
    if abs(src_fs - dst_fs) < 1e-9:
        return x.copy()
    ratio = Fraction(dst_fs / src_fs).limit_denominator(max_denominator)
    return np.asarray(resample_poly(x, ratio.numerator, ratio.denominator), dtype=np.float64)


def segment_signal(
    signal: object,
    window_size: int,
    step_size: int | None = None,
    *,
    drop_last: bool = True,
) -> np.ndarray:
    """Split a 1D ECG signal into overlapping fixed-length windows (n_windows, window_size)."""
    x = ensure_1d_signal(signal, min_length=1)
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    step = window_size if step_size is None else step_size
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step_size must be a positive integer")
    if x.size < window_size:
        if drop_last:
            return np.empty((0, window_size), dtype=np.float64)
        padded = np.zeros(window_size, dtype=np.float64)
        padded[: x.size] = x
        return padded.reshape(1, window_size)

    windows = []
    start = 0
    while start + window_size <= x.size:
        windows.append(x[start : start + window_size])
        start += step
    if not drop_last and start < x.size:
        padded = np.zeros(window_size, dtype=np.float64)
        tail = x[start:]
        padded[: tail.size] = tail
        windows.append(padded)
    return np.vstack(windows).astype(np.float64, copy=False)


def align_center_crop_or_pad(signal: object, target_length: int) -> Tuple[np.ndarray, int]:
    """Center-crop or zero-pad a 1D signal to target_length, returning (array, pad_count)."""
    x = ensure_1d_signal(signal, min_length=1)
    if target_length < 1:
        raise ValueError("target_length must be positive")
    if x.size == target_length:
        return x.copy(), 0
    if x.size > target_length:
        offset = (x.size - target_length) // 2
        return x[offset : offset + target_length].copy(), 0
    pad_total = target_length - x.size
    left = pad_total // 2
    right = pad_total - left
    return np.pad(x, (left, right), mode="constant", constant_values=0.0), pad_total
